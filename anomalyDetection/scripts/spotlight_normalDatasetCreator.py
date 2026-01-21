import argparse
import io
import sys
from pathlib import Path
import zipfile
import numpy as np
import gc

import pandas as pd
from preprocess import Preprocessor
from spotlight_anomalyDatasetCreator import AnomalyDatasetCreator

# ==============================
# NORMAL DATASET CREATOR CLASS
# ==============================
class normalDatasetCreator:
    """
    Class to create normal datasets by combining platform and radio CSVs from zip files.
    """
    pass  # Placeholder for potential future methods or attributes

    def __init__(self):
        self.TIMESTAMP_COL = 'timestamp'

    def read_platform_csv(self, fobj: io.BytesIO) -> pd.DataFrame:
        df = pd.read_csv(fobj, low_memory=False)
        # Drop unnamed index column if present
        for col in list(df.columns):
            if str(col).startswith("Unnamed") or str(col).strip() == "":
                df = df.drop(columns=[col])
        # Ensure timestamp exists and is datetime
        if "timestamp" not in df.columns:
            raise ValueError("platform.csv missing 'timestamp' column")
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        # Disambiguate anomaly column
        if "anomaly" in df.columns:
            df = df.rename(columns={"anomaly": "anomaly_platform"})
        return df


    def read_radio_csv(self, fobj: io.BytesIO) -> pd.DataFrame:
        df = pd.read_csv(fobj, low_memory=False)
        if "timestamp" not in df.columns:
            raise ValueError("radio.csv missing 'timestamp' column")
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        # Disambiguate anomaly column
        if "anomaly" in df.columns:
            df = df.rename(columns={"anomaly": "anomaly_radio"})
        return df


    def merge_platform_radio(self, platform_df: pd.DataFrame, radio_df: pd.DataFrame) -> pd.DataFrame:
        # Sort both DataFrames by timestamp
        platform_df = platform_df.sort_values('timestamp')
        radio_df = radio_df.sort_values('timestamp')
        
        # Use asof merge to attach nearest platform data to radio timestamps within 200ms
        merged = pd.merge_asof(
            radio_df,
            platform_df,
            on='timestamp',
            tolerance=pd.Timedelta('200ms'),
            direction='nearest'
        )
        
        # Forward-fill platform columns to handle missing values (repeat previous)
        platform_cols = [col for col in merged.columns if col.endswith('_platform') or 'platform' in col.lower() and not col.startswith('anomaly_radio')]
        merged[platform_cols] = merged[platform_cols].ffill()
        
        return merged


    def process_zip(self, zip_path: Path) -> pd.DataFrame:
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Detect expected member names (platform.csv and radio.csv)
            members = {Path(p).name: p for p in zf.namelist()}
            if "platform.csv" not in members or "radio.csv" not in members:
                raise FileNotFoundError(
                    f"Zip {zip_path.name} missing platform.csv or radio.csv"
                )
            with zf.open(members["platform.csv"]) as pf:
                platform_df = self.read_platform_csv(pf)
            with zf.open(members["radio.csv"]) as rf:
                radio_df = self.read_radio_csv(rf)
        merged = self.merge_platform_radio(platform_df, radio_df)
        return merged


    def combine_all(self, zips_dir: Path, output_csv: Path) -> None:
        zip_files = sorted(zips_dir.glob("*.zip"))
        if not zip_files:
            print(f"No zip files found in {zips_dir}")
            sys.exit(1)

        parts = []
        for zp in zip_files:
            print(f"Processing {zp.name}...")
            merged = self.process_zip(zp)
            parts.append(merged)

        all_df = pd.concat(parts, ignore_index=True)
        # Convert numeric columns to float32 to save memory
        numeric_cols = all_df.select_dtypes(include=[np.number]).columns
        all_df[numeric_cols] = all_df[numeric_cols].astype('float32')
        # Set timestamp as index and sort
        all_df = all_df.set_index('timestamp').sort_index()
        # Forward fill any remaining NaNs in platform columns
        platform_cols = [col for col in all_df.columns if col.endswith('_platform') or 'platform' in col.lower() and not col.startswith('anomaly_radio')]
        all_df[platform_cols] = all_df[platform_cols].ffill()
        # Resample to 150ms intervals to ensure uniform sampling
        all_df = all_df.resample('150ms').first()
        # Reset index
        all_df = all_df.reset_index()
        # Sort columns to ensure consistent order
        feature_cols = sorted([col for col in all_df.columns if col != 'timestamp'])
        all_df = all_df[['timestamp'] + feature_cols]
        # Write output
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        all_df.to_csv(output_csv, index=False)
        print(f"Wrote {output_csv} with {len(all_df):,} rows and {len(all_df.columns):,} columns")


def main():
    parser = argparse.ArgumentParser(description="Combine platform and radio CSVs from 5UE zip files")
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "Baseline" / "5UE",
        help="Directory containing zip files (default: Baseline/5UE)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "Baseline" / "5UE" / "combined_platform_radio.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()

    creator = normalDatasetCreator()
    anomaly_dataset_creator = AnomalyDatasetCreator(
        BASE_INPUT_DIR="",
        BASE_OUTPUT_DIR="",
        MAX_TIME_GAP_SECONDS=5,
        WINDOW_SIZE=64,
        STRIDE=1,
        TIMESTAMP_COL="timestamp",
        TOLERANCE_MS=200
    )

    creator.combine_all(args.dir, args.out)
    gc.collect()
    preprocessor = Preprocessor()
    preprocessor.preprocess_csv(args.out, args.out, method='ffill')
    gc.collect()
    
    # Load CSV with float32 for numeric columns to save memory
    header_df = pd.read_csv(args.out, nrows=0)
    dtypes = {col: 'float32' if col != 'timestamp' else str for col in header_df.columns}
    df = pd.read_csv(args.out, dtype=dtypes)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    gc.collect()
    
    # Sort columns to ensure consistent order (timestamp first, then sorted features)
    feature_cols = sorted([col for col in df.columns if col != 'timestamp'])
    df = df[['timestamp'] + feature_cols]
    
    # Save the feature column order for later use
    with open(args.out.parent / "feature_columns.txt", 'w') as f:
        f.write('\n'.join(feature_cols))
    
    segments = anomaly_dataset_creator.split_by_time_gaps(df)
    windows = []
    for seg in segments:
        if len(seg) >= anomaly_dataset_creator.WINDOW_SIZE:
            ws = anomaly_dataset_creator.create_sliding_windows(seg)
            ws = ws.astype(np.float32)
            windows.append(ws)
    if windows:
        dataset = np.concatenate(windows, axis=0)
        print(f"Created {dataset.shape[0]:,} windows of shape {dataset.shape[1:]} each")
        print(f"Final dataset shape: {dataset.shape}")
        anomaly_dataset_creator.save_windows(
            dataset,
            args.out.parent / f"windows_{anomaly_dataset_creator.WINDOW_SIZE}.npy"
        )
    else:
        print("No windows created")



if __name__ == "__main__":
    main()
