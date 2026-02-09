import pandas as pd
import numpy as np
import os
from pykrige.ok import OrdinaryKriging
from pathlib import Path
import re

# Path to root directory
ROOT_DIR = Path(__file__).resolve().parent.parent

# Folder Locations - MUST BE Path OBJECTS FOR .glob() TO WORK
PREPROCESSED_FOLDER = Path("/home/saklain/Desktop/Enose/data/measurement_preprocessed")
POSITIONS_FILE = Path("/home/saklain/Desktop/Enose/data/positions.csv") #It has the sampling location coordinates
OUTPUT_KRIGING_DIR = ROOT_DIR / "data" / "measurement_kriging"

# Grid Resolution
GRID_RES = 100


def extract_scene_info(filename):
    """
    Extract scene information from filename.
    
    Examples:
        '3F_S1-01.csv' -> {'foods': '3F', 'scene_num': 'S1', 'sensor_id': 'S1'}
        '5F_S7-02.csv' -> {'foods': '5F', 'scene_num': 'S7', 'sensor_id': 'S7'}

    """
    # Remove '.csv' suffix
    name = filename.replace('.csv', '')
    
    # Match pattern like "3F_S1-01" or "5F_S7-02"
    match = re.match(r'(\d+F)_S(\d+)', name)
    if not match:
        print(f"  ⚠️  Warning: Could not parse filename '{filename}'")
        return None
    
    foods = match.group(1)  # e.g., '3F', '5F'
    scene_num = 'S' + match.group(2)  # e.g., 'S1', 'S7'
    
    return {
        'foods': foods,
        'scene_num': scene_num,
        'full_id': f"{foods}_{scene_num}"
    }


def run_kriging_on_preprocessed_data():
    """
    Process each preprocessed CSV file:
    1. Load the 5 rows (L1-L5) for each sensor
    2. Apply Kriging using the 5 location values
    3. Save 2D prediction as .npy files
    
    Output naming: {foods}_{scene_num}_{sensor}.npy
    Example: 3F_S1_S1.npy, 5F_S7_S32.npy
    """
    # Create output directory
    os.makedirs(OUTPUT_KRIGING_DIR, exist_ok=True)
    
    # Load position data
    pos_df = pd.read_csv(POSITIONS_FILE)
    
    print("=" * 70)
    print("KRIGING ANALYSIS ON PREPROCESSED DATA")
    print("=" * 70)
    print(f"Input folder:         {PREPROCESSED_FOLDER}")
    print(f"Kriging output:       {OUTPUT_KRIGING_DIR}")
    print(f"Grid resolution:      {GRID_RES}x{GRID_RES}")
    print("-" * 70)
    
    # Find all CSV files
    preprocessed_files = sorted(PREPROCESSED_FOLDER.glob("*.csv"))
    
    if not preprocessed_files:
        print("❌ No CSV files found!")
        print(f"   Looking in: {PREPROCESSED_FOLDER}")
        return
    
    print(f"Found {len(preprocessed_files)} CSV files.\n")
    
    total_npy_created = 0
    
    # Process each preprocessed file
    for file_idx, csv_path in enumerate(preprocessed_files, 1):
        filename = csv_path.name
        print(f"[{file_idx}/{len(preprocessed_files)}] Processing: {filename}")
        
        # Extract scene information
        scene_info = extract_scene_info(filename)
        if not scene_info:
            print(f"  ⚠️  Skipping due to parsing error.\n")
            continue
        
        print(f"  📊 Scene: {scene_info['full_id']}")
        
        # Load preprocessed data
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"  ❌ Error reading CSV: {e}\n")
            continue
        
        # Merge with position data
        merged_df = pd.merge(df, pos_df, on="Class", how="inner")
        
        if len(merged_df) != 5:
            print(f"  ⚠️  Expected 5 locations, found {len(merged_df)}. Skipping.\n")
            continue
        
        print(f"  ✓ Locations: {sorted(merged_df['Class'].tolist())}")
        
        # Extract coordinates
        x = merged_df["X_cm"].values
        y = merged_df["Y_cm"].values
        
        # Create grid for kriging
        # Use reasonable bounds based on typical tray dimensions
        x_min, x_max = x.min() - 50, x.max() + 50
        y_min, y_max = y.min() - 50, y.max() + 50
        
        grid_x = np.linspace(x_min, x_max, GRID_RES)
        grid_y = np.linspace(y_min, y_max, GRID_RES)
        
        # Get sensor columns
        sensor_cols = [c for c in merged_df.columns if c.startswith("S") and c[1:].isdigit()]
        print(f"  🔬 Processing {len(sensor_cols)} sensors...")
        
        sensors_processed = 0
        
        # Process each sensor
        for sensor in sensor_cols:
            # Output filename: {foods}_{scene_num}_{sensor}.npy
            npy_filename = f"{scene_info['full_id']}_{sensor}.npy"
            npy_path = OUTPUT_KRIGING_DIR / npy_filename
            
            # Skip if already exists
            if npy_path.exists():
                sensors_processed += 1
                continue
            
            # Get sensor values for the 5 locations
            values = merged_df[sensor].values
            
            # Check if there's variation in the data
            if len(np.unique(values)) <= 1:
                continue
            
            try:
                # Apply Ordinary Kriging
                ok = OrdinaryKriging(
                    x, y, values,
                    variogram_model="linear",
                    exact_values=True,
                    verbose=False,
                    enable_plotting=False
                )
                
                # Execute kriging on the grid
                z_pred, z_var = ok.execute("grid", grid_x, grid_y)
                
                # Convert MaskedArray to regular numpy array if needed
                if hasattr(z_pred, 'filled'):
                    z_pred = z_pred.filled(np.nan)  # Replace masked values with NaN
                if hasattr(z_var, 'filled'):
                    z_var = z_var.filled(np.nan)
                
                # Save prediction as .npy
                np.save(npy_path, z_pred)
                total_npy_created += 1
                sensors_processed += 1
                
            except Exception as e:
                print(f"    ❌ {sensor}: Kriging error - {e}")
                continue
        
        print(f"  ✅ Completed: {sensors_processed}/{len(sensor_cols)} sensors\n")
    
    # Final summary
    print("=" * 70)
    print("KRIGING ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"✅ Total .npy files created:    {total_npy_created}")
    print(f"📂 Kriging arrays saved to:     {OUTPUT_KRIGING_DIR}")
    print()
    print("Output format: {foods}_{scene_num}_{sensor}.npy")


if __name__ == "__main__":
    run_kriging_on_preprocessed_data()