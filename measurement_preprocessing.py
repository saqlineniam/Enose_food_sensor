import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import glob
import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

# Folder locations
INPUT_FOLDER = ROOT_DIR / "data" / "raw"
OUTPUT_FOLDER = ROOT_DIR / "data" / "measurement_preprocessed"

# Target flag for the inhaling stage
TARGET_FLAG = 3

# The names of the sensor columns
SENSOR_COLS = [f"S{i}" for i in range(1, 33)]

# --- Drift Correction Parameters ---
# The window size (10 sample)
DRIFT_WINDOW_SIZE = 10
# The quantile to use for the baseline (10th)
DRIFT_QUANTILE = 0.10


def apply_drift_correction(df, sensor_cols):

    print(f"    Applying drift correction...")
    print(f"      - Window size: {DRIFT_WINDOW_SIZE} samples")
    print(f"      - Quantile: {DRIFT_QUANTILE} (10th percentile)")
    
    # Copy of the original
    corrected_df = df.copy()
    
    # Store baseline values for visualization
    baseline_values = pd.DataFrame(index=df.index)
    
    for col in sensor_cols:
        # Calculate the rolling baseline (10th percentile)
        # min_periods=1 ensures we have a baseline even for the first few points
        baseline = df[col].rolling(
            window=DRIFT_WINDOW_SIZE, 
            min_periods=1
        ).quantile(DRIFT_QUANTILE)
        
        # Subtract the baseline from the original signal
        corrected_df[col] = df[col] - baseline
    
    print(f"    ✓ Drift correction applied to {len(sensor_cols)} sensors")
    
    return corrected_df, baseline_values


def preprocess_data():
    """
    Reads each raw CSV file, applies a rolling quantile drift correction
    to ALL data, then filters for Flag 3, calculates 
    the max sensor response for each location (Class), and saves the 
    result to a new, separate CSV file.
    """
    # Create the output directories if they don't already exist
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(VISUALIZATION_FOLDER, exist_ok=True)
    
    print("=" * 70)
    print("SENSOR DATA PREPROCESSING WITH DRIFT CORRECTION")
    print("=" * 70)
    print(f"Input folder:          {INPUT_FOLDER}")
    print(f"Output folder:         {OUTPUT_FOLDER}")
    print(f"Visualization folder:  {VISUALIZATION_FOLDER}")
    print("-" * 70)

    # Find all CSV files in the input directory
    files = glob.glob(os.path.join(INPUT_FOLDER, "*.csv"))

    if not files:
        print("No raw CSV files found in the input directory!")
        return

    print(f"Found {len(files)} files. Starting preprocessing...\n")
    
    successful_files = 0

    # Loop to process each file individually
    for file_idx, filepath in enumerate(files, 1):
        filename = os.path.basename(filepath)

        print(f"[{file_idx}/{len(files)}] Processing '{filename}'...")

        try:
            # --- Step 1: Read the FULL CSV file ---
            # Skip the first two metadata rows (date, time, etc.)
            df = pd.read_csv(filepath, header=2)

            # Clean leading/trailing spaces from column names
            df.columns = [c.strip() for c in df.columns]

            available_sensors = [col for col in SENSOR_COLS if col in df.columns]

            print(f"  📊 Full dataset: {len(df)} rows, {len(available_sensors)} sensors")

            # --- Step 2: Apply Drift Correction to ALL Data ---
            corrected_df, baseline_values = apply_drift_correction(df, available_sensors)

            # --- Step 3: Filter for Inhaling Stage (Flag 3) ---
            df_flag3 = corrected_df[corrected_df['Flag'] == TARGET_FLAG].copy()
                
            print(f"  🎯 Flag {TARGET_FLAG} data: {len(df_flag3)} rows")

            # --- Step 4: Group by Location and Get Max Values ---
            # After drift correction, find the peak response for each location
            max_values_df = df_flag3.groupby('Class')[available_sensors].max().reset_index()

            print(f"  📍 Locations found: {len(max_values_df)} (expecting L1-L5)")

            # --- Step 5: Save to a New, Separate CSV File ---
            new_filename = f"{filename}"
            save_path = os.path.join(OUTPUT_FOLDER, new_filename)

            # Save the processed DataFrame
            max_values_df.to_csv(save_path, index=False)

            print(f"  ✅ SUCCESS: Saved {len(max_values_df)} rows to '{new_filename}'")
            print()
            successful_files += 1

        except Exception as e:
            print(f"  ❌ ERROR processing '{filename}': {e}\n")
            import traceback
            traceback.print_exc()

    # --- Final Summary ---
    print("=" * 70)
    print("PREPROCESSING COMPLETE")
    print("=" * 70)
    print(f"✅ Successfully processed: {successful_files}/{len(files)} files")
    print(f"📂 Preprocessed data:     {OUTPUT_FOLDER}")
    print()
    print("Each preprocessed CSV contains:")
    print("  - 5 rows (one for each location: L1, L2, L3, L4, L5)")
    print("  - Max sensor values after drift correction")
    print("  - Data from Flag 3 (inhaling stage) only")
    print()


if __name__ == "__main__":
    preprocess_data()