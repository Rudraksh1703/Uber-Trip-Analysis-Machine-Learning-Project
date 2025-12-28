# Fixed data loading script
import pandas as pd
import numpy as np

def load_uber_data_fixed(data_dir='d:/IN PROJECT 2/dataset'):
    """
    Load Uber data with error handling for encoding issues
    """
    files = [
        'uber-raw-data-apr14.csv',
        'uber-raw-data-may14.csv',
        'uber-raw-data-jun14.csv',
        'uber-raw-data-jul14.csv',
        'uber-raw-data-aug14.csv',
        'uber-raw-data-sep14.csv'
    ]

    dfs = []
    for file in files:
        file_path = f"{data_dir}/{file}"
        try:
            print(f"Loading {file}...")

            # Try different encoding options
            try:
                df = pd.read_csv(file_path, encoding='utf-8')
            except UnicodeDecodeError:
                try:
                    df = pd.read_csv(file_path, encoding='latin1')
                except UnicodeDecodeError:
                    # If still fails, try with error_bad_lines=False (older pandas)
                    # or on_bad_lines='skip' (newer pandas)
                    try:
                        df = pd.read_csv(file_path, encoding='utf-8', on_bad_lines='skip')
                    except TypeError:
                        # Older pandas version
                        df = pd.read_csv(file_path, encoding='utf-8', error_bad_lines=False)

            # Take a smaller sample for faster processing during development
            sample_size = min(100000, len(df))  # Use up to 100k rows
            if len(df) > sample_size:
                df = df.sample(n=sample_size, random_state=42)

            dfs.append(df)
            print(f"Loaded {file}: {len(df)} rows")

        except Exception as e:
            print(f"Error loading {file}: {e}")
            continue

    if not dfs:
        raise FileNotFoundError("No data files could be loaded!")

    # Concatenate all dataframes
    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal combined data shape: {combined_df.shape}")

    # Convert Date/Time to datetime
    combined_df['Date/Time'] = pd.to_datetime(combined_df['Date/Time'], format='%m/%d/%Y %H:%M:%S')

    # Set Date/Time as index
    combined_df.set_index('Date/Time', inplace=True)

    # Resample to hourly frequency, counting trips
    hourly_df = combined_df.resample('h').size().reset_index(name='Count')

    print(f"Hourly data shape: {hourly_df.shape}")
    print(f"Date range: {hourly_df['Date/Time'].min()} to {hourly_df['Date/Time'].max()}")

    return hourly_df

if __name__ == "__main__":
    print("Testing fixed data loading...")
    try:
        hourly_df = load_uber_data_fixed()
        print("Data loading successful!")
        print(f"Sample of hourly data:\n{hourly_df.head()}")
    except Exception as e:
        print(f"Error: {e}")
