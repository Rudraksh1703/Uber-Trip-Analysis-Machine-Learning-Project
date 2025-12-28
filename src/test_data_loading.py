# Test script to verify data loading and basic functionality
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

def test_data_loading():
    """Test loading a single data file first"""
    try:
        # Load one file first
        df = pd.read_csv('d:/IN PROJECT 2/dataset/uber-raw-data-apr14.csv')
        print(f"Successfully loaded April data: {len(df)} rows")
        print(f"Columns: {df.columns.tolist()}")

        # Check first few rows
        print("\nFirst few rows:")
        print(df.head())

        # Convert Date/Time to datetime
        df['Date/Time'] = pd.to_datetime(df['Date/Time'])
        print(f"\nDate range: {df['Date/Time'].min()} to {df['Date/Time'].max()}")

        # Set Date/Time as index
        df.set_index('Date/Time', inplace=True)

        # Resample to hourly frequency
        hourly_df = df.resample('h').size().reset_index(name='Count')
        print(f"Hourly data shape: {hourly_df.shape}")
        print(f"Hourly data preview:\n{hourly_df.head()}")

        return True

    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    print("Testing data loading...")
    success = test_data_loading()
    if success:
        print("Data loading test passed!")
    else:
        print("Data loading test failed!")
