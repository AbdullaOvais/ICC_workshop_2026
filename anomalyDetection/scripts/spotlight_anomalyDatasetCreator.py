import os
import pandas as pd
import numpy as np

from preprocess import Preprocessor

# ==============================
# DATASET CREATOR CLASS
# ==============================
class AnomalyDatasetCreator:
    """
    Class to create anomaly detection datasets from platform and radio CSV files.
    Merges data, handles time gaps, and creates sliding windows.
    """
    def __init__(self, BASE_INPUT_DIR, BASE_OUTPUT_DIR, MAX_TIME_GAP_SECONDS, WINDOW_SIZE, STRIDE, TIMESTAMP_COL, TOLERANCE_MS):
        self.BASE_INPUT_DIR = BASE_INPUT_DIR
        self.BASE_OUTPUT_DIR = BASE_OUTPUT_DIR  
        self.preprocessor = Preprocessor()
        self.TOLERANCE_MS = TOLERANCE_MS
        self.MAX_TIME_GAP_SECONDS = MAX_TIME_GAP_SECONDS
        self.WINDOW_SIZE = WINDOW_SIZE
        self.STRIDE = STRIDE
        self.TIMESTAMP_COL = TIMESTAMP_COL


    def load_csv(self, file_path, prefix=None):
        """Load CSV and ensure timestamp column"""
        df = pd.read_csv(file_path)
        df[self.TIMESTAMP_COL] = pd.to_datetime(df[self.TIMESTAMP_COL])
        if prefix:
            # rename anomaly column if exists to avoid conflicts
            if "anomaly" in df.columns:
                df = df.rename(columns={"anomaly": f"anomaly_{prefix}"})
        return df


    def merge_platform_radio(self, platform_path, radio_path):
        """Merge platform and radio using approximate timestamps"""
        platform_df = self.load_csv(platform_path, prefix="platform")
        radio_df = self.load_csv(radio_path, prefix="radio")

        # Sort by timestamp
        platform_df = platform_df.sort_values(self.TIMESTAMP_COL)
        radio_df = radio_df.sort_values(self.TIMESTAMP_COL)

        # Approximate merge using merge_asof
        merged = pd.merge_asof(
            radio_df,
            platform_df,
            on=self.TIMESTAMP_COL,
            tolerance=pd.Timedelta(milliseconds=self.TOLERANCE_MS),
            direction="nearest"
        )

        # Forward-fill platform columns to fill small gaps
        platform_cols = [c for c in merged.columns if c.endswith("_platform") or "platform" in c.lower()]
        merged[platform_cols] = merged[platform_cols].ffill()

        # Sort by timestamp
        merged = merged.sort_values(self.TIMESTAMP_COL).reset_index(drop=True)
        
        # Sort columns to ensure consistent order
        feature_cols = sorted([col for col in merged.columns if col != self.TIMESTAMP_COL])
        merged = merged[[self.TIMESTAMP_COL] + feature_cols]
        
        return merged


    def split_by_time_gaps(self, df):
        """Split dataframe into continuous segments based on timestamp gaps"""
        time_diffs = df[self.TIMESTAMP_COL].diff().dt.total_seconds()
        segments = []
        start_idx = 0
        for i in range(1, len(df)):
            if time_diffs.iloc[i] > self.MAX_TIME_GAP_SECONDS:
                segments.append(df.iloc[start_idx:i])
                start_idx = i
        segments.append(df.iloc[start_idx:])
        return segments


    def create_sliding_windows(self, df):
        """Create sliding windows of size WINDOW_SIZE from dataframe"""
        data = df.drop(columns=[self.TIMESTAMP_COL]).values
        windows = []
        for start in range(0, len(data) - self.WINDOW_SIZE + 1, self.STRIDE):
            windows.append(data[start:start + self.WINDOW_SIZE])
        return np.array(windows)


    def process_single_experiment(self, platform_path, radio_path):
        """Full pipeline for one experiment/run"""
        combined = self.merge_platform_radio(platform_path, radio_path)

        # Save combined CSV for inspection
        combined_dir = os.path.dirname(platform_path).replace(self.BASE_INPUT_DIR, self.BASE_OUTPUT_DIR)
        os.makedirs(combined_dir, exist_ok=True)
        
        # Save feature columns for later reference
        feature_cols = [col for col in combined.columns if col != self.TIMESTAMP_COL]
        with open(os.path.join(combined_dir, "feature_columns.txt"), 'w') as f:
            f.write('\n'.join(feature_cols))
        
        combined.to_csv(os.path.join(combined_dir, "combined.csv"), index=False)

        combined = self.preprocessor.preprocess_csv(combined, method='ffill')

        segments = self.split_by_time_gaps(combined)
        all_windows = []

        for seg in segments:
            if len(seg) >= self.WINDOW_SIZE:
                windows = self.create_sliding_windows(seg)
                all_windows.append(windows)

        if not all_windows:
            return np.empty((0, self.WINDOW_SIZE, combined.shape[1] - 1))
        return np.concatenate(all_windows, axis=0)


    def save_windows(self, windows, output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        np.save(output_path, windows)


    # ==============================
    # FOLDER PROCESSING FUNCTIONS
    # ==============================

    def process_standard_folder(self, folder_name):
        input_folder = os.path.join(self.BASE_INPUT_DIR, folder_name)
        output_folder = os.path.join(self.BASE_OUTPUT_DIR, folder_name)

        platform_path = os.path.join(input_folder, "platform.csv")
        radio_path = os.path.join(input_folder, "radio.csv")

        windows = self.process_single_experiment(platform_path, radio_path)
        self.save_windows(windows, os.path.join(output_folder, f"windows_{self.WINDOW_SIZE}.npy"))
        print(f"{folder_name}: {windows.shape}")


    def process_mac_folder(self):
        input_folder = os.path.join(self.BASE_INPUT_DIR, "MAC", "MAC2")
        output_folder = os.path.join(self.BASE_OUTPUT_DIR, "MAC")

        platform_path = os.path.join(input_folder, "platform.csv")
        radio_path = os.path.join(input_folder, "radio.csv")

        windows = self.process_single_experiment(platform_path, radio_path)
        self.save_windows(windows, os.path.join(output_folder, f"windows_{self.WINDOW_SIZE}.npy"))
        print(f"MAC: {windows.shape}")


    def process_mixed_category(self, category_name):
        base_input = os.path.join(self.BASE_INPUT_DIR, "MIXED", category_name)
        base_output = os.path.join(self.BASE_OUTPUT_DIR, "MIXED", category_name)

        all_windows = []

        for mixed_run in sorted(os.listdir(base_input)):
            run_path = os.path.join(base_input, mixed_run)
            if not os.path.isdir(run_path):
                continue

            platform_path = os.path.join(run_path, "platform.csv")
            radio_path = os.path.join(run_path, "radio.csv")

            windows = self.process_single_experiment(platform_path, radio_path)
            if windows.shape[0] > 0:
                all_windows.append(windows)

        if all_windows:
            final_windows = np.concatenate(all_windows, axis=0)
        else:
            final_windows = np.empty((0, self.WINDOW_SIZE, 0))

        self.save_windows(final_windows, os.path.join(base_output, f"windows_{self.WINDOW_SIZE}.npy"))
        print(f"{category_name}: {final_windows.shape}")


# ==============================
# MAIN
# ==============================

def main():
    creator = AnomalyDatasetCreator(
        BASE_INPUT_DIR="../Anomaly",
        BASE_OUTPUT_DIR="../Anomaly",
        MAX_TIME_GAP_SECONDS=5,
        WINDOW_SIZE=64,
        STRIDE=1,
        TIMESTAMP_COL="timestamp",
        TOLERANCE_MS=200
    )

    for folder in ["NETWORK", "PDCP", "RADIO"]:
        creator.process_standard_folder(folder)

    creator.process_mac_folder()
    creator.process_mixed_category("MIXED")
    creator.process_mixed_category("MIXED_SHORT")

    print("✅ All processing completed successfully.")


if __name__ == "__main__":
    main()
