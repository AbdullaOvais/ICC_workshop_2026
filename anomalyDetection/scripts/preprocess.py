import argparse
import sys
from pathlib import Path
import pandas as pd

class Preprocessor:
    """
    Class to preprocess combined CSV files by imputing missing values.
    """
    def __init__(self):
        self.TIMESTAMP_COL = 'timestamp'
        self.input_csv = None
        self.output_csv = None
        self.method = 'ffill'
        
    def preprocess_csv(self, input_csv, output_csv: str = None, method: str = 'ffill'):
        """
        Preprocess the combined CSV by imputing missing values (NaNs).

        Args:
            input_csv: Path to the input CSV file or DataFrame.
            output_csv: Path to save the preprocessed CSV.
            method: Imputation method. Options: 'ffill' (forward fill), 'bfill' (backward fill), 'mean', 'median', 'interpolate'.
        """
        if isinstance(input_csv, pd.DataFrame):
            df = input_csv.copy()
            print(f"Preprocessing DataFrame with shape: {df.shape}")
        else:
            print(f"Loading {input_csv}...")
            df = pd.read_csv(input_csv, low_memory=False)
            print(f"Original shape: {df.shape}")

        # Ensure timestamp is datetime
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            df = df.set_index('timestamp').sort_index()

        # Identify numerical columns (exclude timestamp if indexed)
        numerical_cols = df.select_dtypes(include=['number']).columns.tolist()

        print(f"Imputing missing values using method: {method}")
        if method == 'ffill':
            df[numerical_cols] = df[numerical_cols].ffill()
        elif method == 'bfill':
            df[numerical_cols] = df[numerical_cols].bfill()
        elif method == 'mean':
            df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].mean())
        elif method == 'median':
            df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())
        elif method == 'interpolate':
            df[numerical_cols] = df[numerical_cols].interpolate(method='linear')
        else:
            raise ValueError(f"Unknown method: {method}")

        # For any remaining NaNs (e.g., at the start for ffill), use mean
        df = df.fillna(df.mean(numeric_only=True))

        # Normalize numerical columns to [0,1]
        print("Normalizing numerical columns to [0,1]")
        for col in numerical_cols:
            min_val = df[col].min()
            max_val = df[col].max()
            if max_val > min_val:
                df[col] = (df[col] - min_val) / (max_val - min_val)
            else:
                df[col] = 0.0  # Constant columns

        # Reset index if timestamp was set
        df = df.reset_index()

        if(output_csv==None):
            return df

        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        print(f"Saved preprocessed CSV to {output_csv} with shape: {df.shape}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess combined CSV by imputing missing values")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "Baseline" / "5UE" / "combined_platform_radio.csv",
        help="Input CSV path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "Baseline" / "5UE" / "preprocessed_combined.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--method",
        choices=['ffill', 'bfill', 'mean', 'median', 'interpolate'],
        default='ffill',
        help="Imputation method (default: ffill)",
    )
    args = parser.parse_args()
    preprocessor = Preprocessor()
    preprocessor.preprocess_csv(args.input, args.output, args.method)


if __name__ == "__main__":
    main()