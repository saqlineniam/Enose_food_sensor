"""
Generate 5x32 .npy files + label CSVs for each scene.

For each scene (e.g. 3F_S1):
  - Find its raw CSV (e.g. 3F_S1-TR-020226093854.csv)
  - Apply purge-2 drift correction per location:
      Baseline  = 10th percentile of last k  rows at Flag=6 (purge 2)
      Feature   = 90th percentile of last k' rows at Flag=3, minus baseline
      k / k'    = second half of the respective flag window
  - Sort rows by location order
  - Extract S1-S32 as a (5, 32) numpy array
  - Save as 3F_S1.npy in train/ or test/ folder

Also generates:
  - train_labels.csv  (Scene, Food_Class, Cell)
  - test_labels.csv   (Scene, Food_Class, Cell)

Grid: 6 cols x 4 rows, cell size 136x122 px, cells indexed 0-23 left-to-right top-to-bottom
Food class mapping: Orange=0, Cabbage=1, Ham=2, Bread=3, Milk=4
"""

import pandas as pd
import numpy as np
import glob
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

# ============================================================================
# CONFIGURATION - UPDATE THESE PATHS
# ============================================================================

RAW_FOLDER       = "/home/saklain/Desktop/Enose/data/raw"
ANNOTATIONS_XML  = "/home/saklain/Desktop/Enose/data/annotations.xml"
TRAIN_TXT        = "/home/saklain/Desktop/Enose/data/train.txt"
TEST_TXT         = "/home/saklain/Desktop/Enose/data/test.txt"
TRAIN_NPY_FOLDER = "/home/saklain/Desktop/Enose/data/npy_purge2/train"
TEST_NPY_FOLDER  = "/home/saklain/Desktop/Enose/data/npy_purge2/test"
TRAIN_LABEL_CSV  = "/home/saklain/Desktop/Enose/data/npy_purge2/train_labels.csv"
TEST_LABEL_CSV   = "/home/saklain/Desktop/Enose/data/npy_purge2/test_labels.csv"

# Sensor columns
SENSOR_COLS  = [f"S{i}" for i in range(1, 33)]  # all 32 sensors

# Grid config (professor's specification)
CELL_W    = 136
CELL_H    = 122
GRID_COLS = 6
GRID_ROWS = 4

# Food class mapping
FOOD_CLASS = {"Orange": 0, "Cabbage": 1, "Ham": 2, "Bread": 3, "Milk": 4}

# ============================================================================
# NPY GENERATION FUNCTIONS
# ============================================================================

def find_csv_for_scene(scene_name, raw_folder):
    """
    Find the raw CSV file for a given scene name.
    e.g. '3F_S1' -> '3F_S1-TR-020226093854.csv'
    """
    pattern = os.path.join(raw_folder, f"{scene_name}-*.csv")
    matches = glob.glob(pattern)

    if len(matches) == 0:
        return None
    if len(matches) > 1:
        print(f"  ⚠️  Multiple files found for {scene_name}, using first one")

    return matches[0]


def csv_to_matrix(csv_path):
    """
    Apply purge-2 drift correction and return a (5, 32) numpy array.
    Rows are sorted by location order, columns are S1 -> S32.

    For each location (Class):
      1. Baseline  = 10th percentile of last k  rows at Flag=6 (purge 2)
      2. Feature   = 90th percentile of last k' rows at Flag=3, minus baseline
         clipped >= 1e-5
      k  = max(1, len(f6) // 2)
      k' = max(1, len(f3) // 2)
    """
    df = pd.read_csv(csv_path, skiprows=2)
    df.columns = df.columns.str.strip()

    # Get sorted unique locations (whatever they are in the file)
    locations = sorted(df["Class"].dropna().unique())

    if len(locations) != 5:
        raise ValueError(f"Expected 5 locations, found {len(locations)}: {locations}")

    records = []

    for cls in locations:
        f6 = df[(df["Class"] == cls) & (df["Flag"] == 6)]
        f3 = df[(df["Class"] == cls) & (df["Flag"] == 3)]

        if f6.empty or f3.empty:
            raise ValueError(f"Missing Flag=6 or Flag=3 data for location {cls}")

        k       = max(1, len(f6) // 2)
        k_prime = max(1, len(f3) // 2)

        # Purge-2 baseline: 10th percentile of last k rows at Flag=6
        baseline = f6.tail(k)[SENSOR_COLS].quantile(0.10)

        # Feature: 90th percentile of last k' rows at Flag=3, baseline-corrected
        feature = (f3.tail(k_prime)[SENSOR_COLS].quantile(0.90) - baseline).clip(lower=1e-5)

        row = {"Class": cls}
        row.update(feature.to_dict())
        records.append(row)

    feat_df = pd.DataFrame(records)

    # Extract (5, 32) matrix in location order
    matrix = feat_df[SENSOR_COLS].values.astype(np.float32)

    return matrix


def process_scenes(scene_list, raw_folder, output_folder):
    """
    Process a list of scenes and save (5, 32) .npy files.
    """
    os.makedirs(output_folder, exist_ok=True)

    success = 0
    failed  = 0

    for scene_name in scene_list:
        csv_path = find_csv_for_scene(scene_name, raw_folder)

        if csv_path is None:
            print(f"  ❌ No CSV found for {scene_name}")
            failed += 1
            continue

        try:
            matrix = csv_to_matrix(csv_path)

            out_path = os.path.join(output_folder, f"{scene_name}.npy")
            np.save(out_path, matrix)

            print(f"  ✅ {scene_name}.npy  shape={matrix.shape}")
            success += 1

        except Exception as e:
            print(f"  ❌ {scene_name}: {e}")
            failed += 1

    return success, failed


# ============================================================================
# LABEL CSV GENERATION
# ============================================================================

def generate_label_csv(annotations_xml, train_scenes, test_scenes, train_out, test_out):
    """
    Parse annotations XML and generate train/test label CSVs.

    Output columns: Scene, Food_Class, Cell
    Grid: 6 cols x 4 rows, cell size 136x122
    Cell index: row * 6 + col, 0-indexed from top-left
    """
    tree = ET.parse(annotations_xml)
    root = tree.getroot()

    train_rows = []
    test_rows  = []

    for image in root.findall("image"):
        name = image.get("name", "")
        match = re.search(r"T_(\d+F_S\d+)", name)
        if not match:
            continue
        scene_id = match.group(1)

        for box in image.findall("box"):
            label = box.get("label")
            if label not in FOOD_CLASS:
                continue

            xtl, ytl = float(box.get("xtl")), float(box.get("ytl"))
            xbr, ybr = float(box.get("xbr")), float(box.get("ybr"))

            # Center of bounding box
            cx = (xtl + xbr) / 2
            cy = (ytl + ybr) / 2

            # Map to grid cell
            col  = min(int(cx // CELL_W), GRID_COLS - 1)
            row  = min(int(cy // CELL_H), GRID_ROWS - 1)
            cell = row * GRID_COLS + col

            entry = {"Scene": scene_id, "Food_Class": FOOD_CLASS[label], "Cell": cell}

            if scene_id in train_scenes:
                train_rows.append(entry)
            elif scene_id in test_scenes:
                test_rows.append(entry)

    train_df = pd.DataFrame(train_rows).sort_values(["Scene", "Food_Class"]).reset_index(drop=True)
    test_df  = pd.DataFrame(test_rows).sort_values(["Scene", "Food_Class"]).reset_index(drop=True)

    train_df.to_csv(train_out, index=False)
    test_df.to_csv(test_out,  index=False)

    print(f"  ✅ train_labels.csv: {len(train_df)} rows, {train_df['Scene'].nunique()} scenes")
    print(f"  ✅ test_labels.csv:  {len(test_df)} rows,  {test_df['Scene'].nunique()} scenes")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("GENERATING .NPY FILES — PURGE-2 DRIFT CORRECTION")
    print("=" * 60)

    # Load scene lists
    with open(TRAIN_TXT) as f:
        train_scenes = [line.strip() for line in f if line.strip()]
    with open(TEST_TXT) as f:
        test_scenes = [line.strip() for line in f if line.strip()]

    print(f"Train scenes: {len(train_scenes)}")
    print(f"Test scenes:  {len(test_scenes)}")

    # Process train
    print(f"\nProcessing TRAIN scenes -> {TRAIN_NPY_FOLDER}")
    print("-" * 60)
    train_ok, train_fail = process_scenes(train_scenes, RAW_FOLDER, TRAIN_NPY_FOLDER)

    # Process test
    print(f"\nProcessing TEST scenes -> {TEST_NPY_FOLDER}")
    print("-" * 60)
    test_ok, test_fail = process_scenes(test_scenes, RAW_FOLDER, TEST_NPY_FOLDER)

    # Generate label CSVs
    print(f"\nGenerating label CSVs...")
    print("-" * 60)
    os.makedirs(os.path.dirname(TRAIN_LABEL_CSV), exist_ok=True)
    generate_label_csv(
        ANNOTATIONS_XML,
        set(train_scenes),
        set(test_scenes),
        TRAIN_LABEL_CSV,
        TEST_LABEL_CSV
    )

    # Summary
    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"Train: {train_ok} saved, {train_fail} failed")
    print(f"Test:  {test_ok} saved,  {test_fail} failed")
    print(f"\nOutput:")
    print(f"  {TRAIN_NPY_FOLDER}/")
    print(f"  {TEST_NPY_FOLDER}/")
    print(f"  {TRAIN_LABEL_CSV}")
    print(f"  {TEST_LABEL_CSV}")

    # Quick sanity check on one npy file
    sample = glob.glob(os.path.join(TRAIN_NPY_FOLDER, "*.npy"))
    if sample:
        arr = np.load(sample[0])
        print(f"\nSanity check on {os.path.basename(sample[0])}:")
        print(f"  Shape: {arr.shape}  (should be (5, 32))")
        print(f"  Min: {arr.min():.4f},  Max: {arr.max():.4f}")


if __name__ == "__main__":
    main()