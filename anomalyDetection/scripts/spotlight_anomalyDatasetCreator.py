import os
import pandas as pd
import numpy as np

# ==============================
# CONFIGURATION
# ==============================
BASE_INPUT_DIR = "Anomaly"
BASE_OUTPUT_DIR = "processed"  # write outputs to processed/

WINDOW_SIZE = 100
STRIDE = 1
MAX_TIME_GAP_SECONDS = 5  # break windowing if gap > 5 seconds
TOLERANCE_MS = 200  # approximate merge tolerance

TIMESTAMP_COL = "timestamp"


# ==============================
# UTILITY FUNCTIONS
# ==============================

def load_csv(file_path, prefix=None):
    """Load CSV and ensure timestamp column"""
    df = pd.read_csv(file_path)
    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL])
    if prefix:
        # rename anomaly column if exists to avoid conflicts
        if "anomaly" in df.columns:
            df = df.rename(columns={"anomaly": f"anomaly_{prefix}"})
    return df


def merge_platform_radio(platform_path, radio_path):
    """Merge platform and radio using approximate timestamps"""
    platform_df = load_csv(platform_path, prefix="platform")
    radio_df = load_csv(radio_path, prefix="radio")

    # Sort by timestamp
    platform_df = platform_df.sort_values(TIMESTAMP_COL)
    radio_df = radio_df.sort_values(TIMESTAMP_COL)

    # Approximate merge using merge_asof
    merged = pd.merge_asof(
        radio_df,
        platform_df,
        on=TIMESTAMP_COL,
        tolerance=pd.Timedelta(milliseconds=TOLERANCE_MS),
        direction="nearest"
    )

    # Forward-fill platform columns to fill small gaps
    platform_cols = [c for c in merged.columns if c.endswith("_platform") or "platform" in c.lower()]
    merged[platform_cols] = merged[platform_cols].ffill()

    # Sort by timestamp
    merged = merged.sort_values(TIMESTAMP_COL).reset_index(drop=True)
    return merged


def split_by_time_gaps(df):
    """Split dataframe into continuous segments based on timestamp gaps"""
    time_diffs = df[TIMESTAMP_COL].diff().dt.total_seconds()
    segments = []
    start_idx = 0
    for i in range(1, len(df)):
        if time_diffs.iloc[i] > MAX_TIME_GAP_SECONDS:
            segments.append(df.iloc[start_idx:i])
            start_idx = i
    segments.append(df.iloc[start_idx:])
    return segments


def create_sliding_windows(df):
    """Create sliding windows of size WINDOW_SIZE from dataframe"""
    data = df.drop(columns=[TIMESTAMP_COL]).values
    windows = []
    for start in range(0, len(data) - WINDOW_SIZE + 1, STRIDE):
        windows.append(data[start:start + WINDOW_SIZE])
    return np.array(windows)


def process_single_experiment(platform_path, radio_path):
    """Full pipeline for one experiment/run"""
    combined = merge_platform_radio(platform_path, radio_path)

    # Save combined CSV for inspection
    combined_dir = os.path.dirname(platform_path).replace(BASE_INPUT_DIR, BASE_OUTPUT_DIR)
    os.makedirs(combined_dir, exist_ok=True)
    combined.to_csv(os.path.join(combined_dir, "combined.csv"), index=False)

    segments = split_by_time_gaps(combined)
    all_windows = []

    for seg in segments:
        if len(seg) >= WINDOW_SIZE:
            windows = create_sliding_windows(seg)
            all_windows.append(windows)

    if not all_windows:
        return np.empty((0, WINDOW_SIZE, combined.shape[1] - 1))

    return np.concatenate(all_windows, axis=0)


def save_windows(windows, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, windows)


# ==============================
# FOLDER PROCESSING FUNCTIONS
# ==============================

def process_standard_folder(folder_name):
    input_folder = os.path.join(BASE_INPUT_DIR, folder_name)
    output_folder = os.path.join(BASE_OUTPUT_DIR, folder_name)

    platform_path = os.path.join(input_folder, "platform.csv")
    radio_path = os.path.join(input_folder, "radio.csv")

    windows = process_single_experiment(platform_path, radio_path)
    save_windows(windows, os.path.join(output_folder, "windows_100.npy"))
    print(f"{folder_name}: {windows.shape}")


def process_mac_folder():
    input_folder = os.path.join(BASE_INPUT_DIR, "MAC", "MAC2")
    output_folder = os.path.join(BASE_OUTPUT_DIR, "MAC")

    platform_path = os.path.join(input_folder, "platform.csv")
    radio_path = os.path.join(input_folder, "radio.csv")

    windows = process_single_experiment(platform_path, radio_path)
    save_windows(windows, os.path.join(output_folder, "windows_100.npy"))
    print(f"MAC: {windows.shape}")


def process_mixed_category(category_name):
    base_input = os.path.join(BASE_INPUT_DIR, "MIXED", category_name)
    base_output = os.path.join(BASE_OUTPUT_DIR, "MIXED", category_name)

    all_windows = []

    for mixed_run in sorted(os.listdir(base_input)):
        run_path = os.path.join(base_input, mixed_run)
        if not os.path.isdir(run_path):
            continue

        platform_path = os.path.join(run_path, "platform.csv")
        radio_path = os.path.join(run_path, "radio.csv")

        windows = process_single_experiment(platform_path, radio_path)
        if windows.shape[0] > 0:
            all_windows.append(windows)

    if all_windows:
        final_windows = np.concatenate(all_windows, axis=0)
    else:
        final_windows = np.empty((0, WINDOW_SIZE, 0))

    save_windows(final_windows, os.path.join(base_output, "windows_100.npy"))
    print(f"{category_name}: {final_windows.shape}")


# ==============================
# MAIN
# ==============================

def main():
    for folder in ["NETWORK", "PDCP", "RADIO"]:
        process_standard_folder(folder)

    process_mac_folder()
    process_mixed_category("MIXED")
    process_mixed_category("MIXED_SHORT")

    print("✅ All processing completed successfully.")


if __name__ == "__main__":
    main()
