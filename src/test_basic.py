# Simple test to verify data loading and basic functionality
import pandas as pd
import numpy as np

def test_basic_loading():
    """Test basic data loading functionality"""
    try:
        # Test loading one file first
        df = pd.read_csv('d:/IN PROJECT 2/dataset/uber-raw-data-apr14.csv',
                        encoding='utf-8', on_bad_lines='skip', nrows=10000)
        print(f"✅ Successfully loaded {len(df)} rows from April data")

        # Basic preprocessing
        df['Date/Time'] = pd.to_datetime(df['Date/Time'], format='%m/%d/%Y %H:%M:%S')
        df.set_index('Date/Time', inplace=True)

        # Resample to hourly
        hourly_df = df.resample('h').size().reset_index(name='Count')
        print(f"✅ Created hourly data: {len(hourly_df)} observations")

        print(f"Date range: {hourly_df['Date/Time'].min()} to {hourly_df['Date/Time'].max()}")

        # Test time-based split
        cutoff = pd.to_datetime('2014-04-15 00:00:00')
        train_df = hourly_df[hourly_df['Date/Time'] < cutoff]
        test_df = hourly_df[hourly_df['Date/Time'] >= cutoff]

        print(f"✅ Train set: {len(train_df)} hours")
        print(f"✅ Test set: {len(test_df)} hours")

        # Test feature creation
        window_size = 24
        X_train, y_train = [], []
        for i in range(window_size, len(train_df)):
            X_train.append(train_df.iloc[i-window_size:i]['Count'].values)
            y_train.append(train_df.iloc[i]['Count'])

        X_train = np.array(X_train)
        y_train = np.array(y_train)

        print(f"✅ Features created: {X_train.shape}")

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🧪 TESTING BASIC DATA LOADING FUNCTIONALITY")
    print("=" * 50)

    success = test_basic_loading()

    if success:
        print("\n✅ Basic functionality test PASSED!")
        print("🚀 Ready to run full training pipeline")
    else:
        print("\n❌ Basic functionality test FAILED!")
        print("🔧 Need to fix data loading issues first")
