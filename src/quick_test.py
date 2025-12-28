# Simplified Uber Trip Demand Forecasting - Fast Test Version
# This version processes only a subset of data for quick testing

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error
from xgboost import XGBRegressor
import joblib

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_subset_data(data_dir='d:/IN PROJECT 2/dataset', sample_size=50000):
    """
    Load subset of Uber trip data for faster testing
    """
    files = [
        'uber-raw-data-apr14.csv',
        'uber-raw-data-may14.csv',
        'uber-raw-data-jun14.csv'
    ]  # Only use first 3 months for faster testing

    dfs = []
    for file in files:
        file_path = f"{data_dir}/{file}"
        try:
            # Load only a sample of the data for faster processing
            df = pd.read_csv(file_path)
            if len(df) > sample_size:
                df = df.sample(n=sample_size, random_state=42)
            dfs.append(df)
            print(f"Loaded {file}: {len(df)} rows (sampled)")
        except FileNotFoundError:
            print(f"Warning: {file} not found")

    if not dfs:
        raise FileNotFoundError("No data files found!")

    # Concatenate all dataframes
    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal data shape: {combined_df.shape}")

    # Convert Date/Time to datetime
    combined_df['Date/Time'] = pd.to_datetime(combined_df['Date/Time'])

    # Set Date/Time as index
    combined_df.set_index('Date/Time', inplace=True)

    # Resample to hourly frequency, counting trips
    hourly_df = combined_df.resample('h').size().reset_index(name='Count')

    print(f"Hourly data shape: {hourly_df.shape}")
    print(f"Date range: {hourly_df['Date/Time'].min()} to {hourly_df['Date/Time'].max()}")

    return hourly_df

def quick_pipeline():
    """
    Quick pipeline for testing with subset of data
    """
    print("Starting Quick Uber Trip Demand Forecasting Pipeline...\n")

    # 1. Load subset of data
    print("STEP 1: Loading subset of data...")
    try:
        hourly_df = load_subset_data()
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 2. Quick EDA
    print("\nSTEP 2: Quick EDA...")
    plt.figure(figsize=(12, 6))
    plt.plot(hourly_df['Date/Time'], hourly_df['Count'])
    plt.title('Hourly Uber Trip Count - Subset (Apr-Jun 2014)', fontsize=14)
    plt.xlabel('Date/Time')
    plt.ylabel('Number of Trips')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('quick_time_series.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 3. Train-test split (use smaller cutoff for subset)
    print("\nSTEP 3: Train-test split...")
    cutoff_date = '2014-06-15 00:00:00'
    cutoff = pd.to_datetime(cutoff_date)

    train_df = hourly_df[hourly_df['Date/Time'] < cutoff].copy()
    test_df = hourly_df[hourly_df['Date/Time'] >= cutoff].copy()

    print(f"Training data: {len(train_df)} hours")
    print(f"Test data: {len(test_df)} hours")

    # 4. Feature engineering (smaller window for speed)
    print("\nSTEP 4: Feature engineering...")
    window_size = 12  # Smaller window for faster processing

    X_train, y_train = [], []
    for i in range(window_size, len(train_df)):
        X_train.append(train_df.iloc[i-window_size:i]['Count'].values)
        y_train.append(train_df.iloc[i]['Count'])

    X_test, y_test = [], []
    for i in range(window_size, len(test_df)):
        X_test.append(test_df.iloc[i-window_size:i]['Count'].values)
        y_test.append(test_df.iloc[i]['Count'])

    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_test = np.array(X_test)
    y_test = np.array(y_test)

    print(f"Training features shape: {X_train.shape}")
    print(f"Test features shape: {X_test.shape}")

    # 5. Quick model training (smaller parameter grids)
    print("\nSTEP 5: Quick model training...")

    # XGBoost with smaller grid
    print("Training XGBoost...")
    xgb_model = XGBRegressor(n_estimators=50, max_depth=3, random_state=42)
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)
    xgb_mape = mean_absolute_percentage_error(y_test, xgb_pred)
    print(f"XGBoost MAPE: {xgb_mape:.4f}")

    # Random Forest with smaller grid
    print("Training Random Forest...")
    rf_model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_mape = mean_absolute_percentage_error(y_test, rf_pred)
    print(f"Random Forest MAPE: {rf_mape:.4f}")

    # Gradient Boosting with smaller grid
    print("Training Gradient Boosting...")
    gb_model = GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=42)
    gb_model.fit(X_train, y_train)
    gb_pred = gb_model.predict(X_test)
    gb_mape = mean_absolute_percentage_error(y_test, gb_pred)
    print(f"Gradient Boosting MAPE: {gb_mape:.4f}")

    # 6. Simple ensemble (average predictions)
    print("\nSTEP 6: Creating simple ensemble...")
    ensemble_pred = (xgb_pred + rf_pred + gb_pred) / 3
    ensemble_mape = mean_absolute_percentage_error(y_test, ensemble_pred)
    print(f"Ensemble MAPE: {ensemble_mape:.4f}")

    # 7. Quick visualization
    print("\nSTEP 7: Quick visualization...")
    plt.figure(figsize=(12, 6))

    plt.plot(test_df['Date/Time'].iloc[window_size:].reset_index(drop=True),
             y_test, label='Actual', linewidth=2, alpha=0.8)
    plt.plot(test_df['Date/Time'].iloc[window_size:].reset_index(drop=True),
             xgb_pred, label='XGBoost', alpha=0.7)
    plt.plot(test_df['Date/Time'].iloc[window_size:].reset_index(drop=True),
             rf_pred, label='Random Forest', alpha=0.7)
    plt.plot(test_df['Date/Time'].iloc[window_size:].reset_index(drop=True),
             gb_pred, label='Gradient Boosting', alpha=0.7)
    plt.plot(test_df['Date/Time'].iloc[window_size:].reset_index(drop=True),
             ensemble_pred, label='Ensemble', linewidth=2, alpha=0.9)

    plt.title('Model Predictions vs Actual (Quick Test)', fontsize=14)
    plt.xlabel('Date/Time')
    plt.ylabel('Number of Trips')
    plt.legend()
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('quick_model_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 8. Save models
    print("\nSTEP 8: Saving models...")
    joblib.dump(xgb_model, 'quick_xgboost_model.pkl')
    joblib.dump(rf_model, 'quick_rf_model.pkl')
    joblib.dump(gb_model, 'quick_gb_model.pkl')

    # 9. Summary
    print("\n" + "="*60)
    print("QUICK TEST RESULTS SUMMARY")
    print("="*60)
    print(f"XGBoost MAPE: {xgb_mape:.4f}")
    print(f"Random Forest MAPE: {rf_mape:.4f}")
    print(f"Gradient Boosting MAPE: {gb_mape:.4f}")
    print(f"Ensemble MAPE: {ensemble_mape:.4f}")
    print("="*60)

    print("\nQuick pipeline completed successfully!")
    return {
        'xgb_mape': xgb_mape,
        'rf_mape': rf_mape,
        'gb_mape': gb_mape,
        'ensemble_mape': ensemble_mape
    }

if __name__ == "__main__":
    results = quick_pipeline()
