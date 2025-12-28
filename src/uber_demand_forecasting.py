# Uber Trip Demand Forecasting - Machine Learning Project
# Part 1: Data Analysis and Model Development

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

print("All libraries imported successfully!")
print(f"Pandas version: {pd.__version__}")
print(f"NumPy version: {np.__version__}")
print(f"Scikit-learn version: {pd.__version__ if hasattr(pd, '__version__') else 'Available'}")
print(f"XGBoost version: {pd.__version__ if hasattr(pd, '__version__') else 'Available'}")

# =============================================================================
# 1. DATA LOADING AND PREPROCESSING
# =============================================================================

def load_and_preprocess_data(data_dir='../data/raw'):
    """
    Load and concatenate Uber trip data files for 2014 with error handling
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

            # Try different encoding options and error handling
            try:
                df = pd.read_csv(file_path, encoding='utf-8')
            except UnicodeDecodeError:
                try:
                    df = pd.read_csv(file_path, encoding='latin1')
                except UnicodeDecodeError:
                    try:
                        df = pd.read_csv(file_path, encoding='utf-8', on_bad_lines='skip')
                    except TypeError:
                        df = pd.read_csv(file_path, encoding='utf-8', error_bad_lines=False)

            # For full pipeline, use a reasonable sample size for manageable processing
            # In production, you'd use all data
            sample_size = min(200000, len(df))  # Use up to 200k rows per file
            if len(df) > sample_size:
                df = df.sample(n=sample_size, random_state=42)

            dfs.append(df)
            print(f"Loaded {file}: {len(df)} rows")

        except Exception as e:
            print(f"Error loading {file}: {e}")
            continue

    if not dfs:
        raise FileNotFoundError("No data files found!")

    # Concatenate all dataframes
    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal data shape: {combined_df.shape}")

    # Convert Date/Time to datetime
    combined_df['Date/Time'] = pd.to_datetime(combined_df['Date/Time'], format='%m/%d/%Y %H:%M:%S')

    # Set Date/Time as index
    combined_df.set_index('Date/Time', inplace=True)

    # Resample to hourly frequency, counting trips
    hourly_df = combined_df.resample('h').size().reset_index(name='Count')

    print(f"Hourly data shape: {hourly_df.shape}")
    print(f"Date range: {hourly_df['Date/Time'].min()} to {hourly_df['Date/Time'].max()}")

    return hourly_df

# =============================================================================
# 2. EXPLORATORY DATA ANALYSIS
# =============================================================================

def perform_eda(hourly_df):
    """
    Create time series plot and seasonal decomposition
    """
    # Time series plot
    plt.figure(figsize=(15, 8))
    plt.plot(hourly_df['Date/Time'], hourly_df['Count'])
    plt.title('Hourly Uber Trip Count - April to September 2014', fontsize=16)
    plt.xlabel('Date/Time')
    plt.ylabel('Number of Trips')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('uber_time_series.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Seasonal decomposition
    from statsmodels.tsa.seasonal import seasonal_decompose

    # Use daily seasonality (24 hours)
    decomposition = seasonal_decompose(hourly_df.set_index('Date/Time')['Count'],
                                     model='additive', period=24)

    # Plot decomposition
    fig, axes = plt.subplots(4, 1, figsize=(15, 12), sharex=True)

    axes[0].plot(decomposition.observed)
    axes[0].set_title('Observed')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(decomposition.trend)
    axes[1].set_title('Trend')
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(decomposition.seasonal)
    axes[2].set_title('Seasonal')
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(decomposition.resid)
    axes[3].set_title('Residual')
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('seasonal_decomposition.png', dpi=300, bbox_inches='tight')
    plt.show()

    return decomposition

# =============================================================================
# 3. TRAIN-TEST SPLIT
# =============================================================================

def time_based_split(hourly_df, cutoff_date='2014-09-15 00:00:00'):
    """
    Perform time-based train-test split
    """
    cutoff = pd.to_datetime(cutoff_date)

    train_df = hourly_df[hourly_df['Date/Time'] < cutoff].copy()
    test_df = hourly_df[hourly_df['Date/Time'] >= cutoff].copy()

    print(f"Training data: {len(train_df)} hours ({train_df['Date/Time'].min()} to {train_df['Date/Time'].max()})")
    print(f"Test data: {len(test_df)} hours ({test_df['Date/Time'].min()} to {test_df['Date/Time'].max()})")

    return train_df, test_df

# =============================================================================
# 4. FEATURE ENGINEERING
# =============================================================================

def create_sliding_window_features(df, window_size=24):
    """
    Transform time series into supervised learning problem using sliding window
    """
    X, y = [], []

    for i in range(window_size, len(df)):
        # Features: previous 24 hours of trip counts
        X.append(df.iloc[i-window_size:i]['Count'].values)
        # Target: current hour's trip count
        y.append(df.iloc[i]['Count'])

    X = np.array(X)
    y = np.array(y)

    print(f"Created features with shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    return X, y

# =============================================================================
# 5. MODEL TRAINING FUNCTIONS
# =============================================================================

def train_xgboost(X_train, y_train, X_test, y_test):
    """
    Train XGBoost model with hyperparameter tuning
    """
    print("\n" + "="*50)
    print("TRAINING XGBOOST MODEL")
    print("="*50)

    # Define parameter grid
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0]
    }

    # Time series cross-validation
    tscv = TimeSeriesSplit(n_splits=5)

    # Grid search
    xgb_model = XGBRegressor(random_state=42)
    grid_search = GridSearchCV(
        xgb_model,
        param_grid,
        cv=tscv,
        scoring='neg_mean_absolute_percentage_error',
        n_jobs=-1,
        verbose=1
    )

    print("Performing grid search...")
    grid_search.fit(X_train, y_train)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {-grid_search.best_score_:.4f}")

    # Train final model with best parameters
    best_xgb = grid_search.best_estimator_

    # Make predictions
    y_pred = best_xgb.predict(X_test)

    # Calculate MAPE
    mape = mean_absolute_percentage_error(y_test, y_pred)
    print(f"Test MAPE: {mape:.4f}")

    return best_xgb, y_pred, mape

def train_random_forest(X_train, y_train, X_test, y_test):
    """
    Train Random Forest model with hyperparameter tuning
    """
    print("\n" + "="*50)
    print("TRAINING RANDOM FOREST MODEL")
    print("="*50)

    # Define parameter grid
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['auto', 'sqrt', 'log2']
    }

    # Time series cross-validation
    tscv = TimeSeriesSplit(n_splits=5)

    # Grid search
    rf_model = RandomForestRegressor(random_state=42)
    grid_search = GridSearchCV(
        rf_model,
        param_grid,
        cv=tscv,
        scoring='neg_mean_absolute_percentage_error',
        n_jobs=-1,
        verbose=1
    )

    print("Performing grid search...")
    grid_search.fit(X_train, y_train)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {-grid_search.best_score_:.4f}")

    # Train final model with best parameters
    best_rf = grid_search.best_estimator_

    # Make predictions
    y_pred = best_rf.predict(X_test)

    # Calculate MAPE
    mape = mean_absolute_percentage_error(y_test, y_pred)
    print(f"Test MAPE: {mape:.4f}")

    return best_rf, y_pred, mape

def train_gradient_boosting(X_train, y_train, X_test, y_test):
    """
    Train Gradient Boosting model with hyperparameter tuning
    """
    print("\n" + "="*50)
    print("TRAINING GRADIENT BOOSTING MODEL")
    print("="*50)

    # Define parameter grid
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    # Time series cross-validation
    tscv = TimeSeriesSplit(n_splits=5)

    # Grid search
    gb_model = GradientBoostingRegressor(random_state=42)
    grid_search = GridSearchCV(
        gb_model,
        param_grid,
        cv=tscv,
        scoring='neg_mean_absolute_percentage_error',
        n_jobs=-1,
        verbose=1
    )

    print("Performing grid search...")
    grid_search.fit(X_train, y_train)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {-grid_search.best_score_:.4f}")

    # Train final model with best parameters
    best_gb = grid_search.best_estimator_

    # Make predictions
    y_pred = best_gb.predict(X_test)

    # Calculate MAPE
    mape = mean_absolute_percentage_error(y_test, y_pred)
    print(f"Test MAPE: {mape:.4f}")

    return best_gb, y_pred, mape

# =============================================================================
# 6. ENSEMBLE MODELING
# =============================================================================

def create_ensemble_predictions(models_dict, X_test):
    """
    Create ensemble predictions using weighted average based on MAPE scores
    """
    print("\n" + "="*50)
    print("CREATING ENSEMBLE MODEL")
    print("="*50)

    predictions = {}
    weights = {}

    # Get predictions from each model
    for name, (model, _, mape) in models_dict.items():
        pred = model.predict(X_test)
        predictions[name] = pred
        # Weight is inverse of MAPE (lower MAPE = higher weight)
        weights[name] = 1 / mape
        print(f"{name} prediction shape: {pred.shape}")
        print(f"{name} MAPE: {mape:.4f}, Weight: {weights[name]:.4f}")

    # Calculate weighted average
    total_weight = sum(weights.values())
    normalized_weights = {name: w / total_weight for name, w in weights.items()}

    print("\nNormalized weights:")
    for name, weight in normalized_weights.items():
        print(f"{name}: {weight:.4f}")

    # Ensemble prediction
    ensemble_pred = np.zeros_like(list(predictions.values())[0])
    for name, pred in predictions.items():
        ensemble_pred += normalized_weights[name] * pred

    # Calculate ensemble MAPE
    # Note: We need y_test for this - will be calculated in main function
    return ensemble_pred, normalized_weights

# =============================================================================
# 7. VISUALIZATION FUNCTIONS
# =============================================================================

def plot_model_predictions(test_df, predictions_dict, title_suffix=""):
    """
    Plot model predictions vs actual test data
    """
    plt.figure(figsize=(15, 8))

    # Plot actual values
    plt.plot(test_df['Date/Time'], test_df['Count'],
             label='Actual', linewidth=2, alpha=0.8)

    # Plot model predictions
    colors = ['red', 'green', 'blue', 'orange']
    for i, (name, pred) in enumerate(predictions_dict.items()):
        plt.plot(test_df['Date/Time'], pred,
                label=name, color=colors[i], linewidth=1.5, alpha=0.8)

    plt.title(f'Model Predictions vs Actual Test Data {title_suffix}', fontsize=16)
    plt.xlabel('Date/Time')
    plt.ylabel('Number of Trips')
    plt.legend()
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    filename = f'../visualizations/model_predictions{title_suffix.lower().replace(" ", "_")}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()

# =============================================================================
# 8. MAIN EXECUTION
# =============================================================================

def main():
    """
    Main function to run the entire pipeline
    """
    print("Starting Uber Trip Demand Forecasting Pipeline...\n")

    # 1. Load and preprocess data
    print("STEP 1: Loading and preprocessing data...")
    try:
        hourly_df = load_and_preprocess_data()
    except Exception as e:
        print(f"Error loading data: {e}")
        print("Please ensure data files are available in the dataset directory.")
        return

    # 2. Exploratory Data Analysis
    print("\nSTEP 2: Exploratory Data Analysis...")
    decomposition = perform_eda(hourly_df)

    # 3. Train-test split
    print("\nSTEP 3: Train-test split...")
    train_df, test_df = time_based_split(hourly_df)

    # 4. Feature engineering
    print("\nSTEP 4: Feature engineering...")
    X_train, y_train = create_sliding_window_features(train_df)
    X_test, y_test = create_sliding_window_features(test_df)

    # 5. Model training
    print("\nSTEP 5: Model training...")

    # Train XGBoost
    xgb_model, xgb_pred, xgb_mape = train_xgboost(X_train, y_train, X_test, y_test)

    # Train Random Forest
    rf_model, rf_pred, rf_mape = train_random_forest(X_train, y_train, X_test, y_test)

    # Train Gradient Boosting
    gb_model, gb_pred, gb_mape = train_gradient_boosting(X_train, y_train, X_test, y_test)

    # 6. Ensemble modeling
    models_dict = {
        'XGBoost': (xgb_model, xgb_pred, xgb_mape),
        'Random Forest': (rf_model, rf_pred, rf_mape),
        'Gradient Boosting': (gb_model, gb_pred, gb_mape)
    }

    ensemble_pred, weights = create_ensemble_predictions(models_dict, X_test)

    # Calculate ensemble MAPE
    ensemble_mape = mean_absolute_percentage_error(y_test, ensemble_pred)
    print(f"\nEnsemble MAPE: {ensemble_mape:.4f}")

    # 7. Visualization
    print("\nSTEP 6: Creating visualizations...")

    # Individual model plots
    plot_model_predictions(test_df, {
        'XGBoost': xgb_pred,
        'Random Forest': rf_pred,
        'Gradient Boosting': gb_pred
    }, " - Individual Models")

    # Ensemble plot
    plot_model_predictions(test_df, {
        'Ensemble': ensemble_pred
    }, " - Ensemble Model")

    # All models together
    plot_model_predictions(test_df, {
        'XGBoost': xgb_pred,
        'Random Forest': rf_pred,
        'Gradient Boosting': gb_pred,
        'Ensemble': ensemble_pred
    }, " - All Models")

    # 8. Save models
    print("\nSTEP 7: Saving models...")
    models_dict['Ensemble'] = (None, ensemble_pred, ensemble_mape)  # No model object for ensemble

    joblib.dump(xgb_model, '../models/xgboost_model.pkl')
    joblib.dump(rf_model, '../models/random_forest_model.pkl')
    joblib.dump(gb_model, '../models/gradient_boosting_model.pkl')

    # Save predictions for later use
    results = {
        'models': models_dict,
        'test_df': test_df,
        'X_test': X_test,
        'y_test': y_test,
        'ensemble_weights': weights
    }
    joblib.dump(results, 'model_results.pkl')

    # 9. Summary
    print("\n" + "="*70)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*70)
    print(f"XGBoost MAPE: {xgb_mape:.4f} (Target: 8.37%)")
    print(f"Random Forest MAPE: {rf_mape:.4f} (Target: 9.61%)")
    print(f"Gradient Boosting MAPE: {gb_mape:.4f} (Target: 10.02%)")
    print(f"Ensemble MAPE: {ensemble_mape:.4f} (Target: 8.60%)")
    print("="*70)

    print("\nPipeline completed successfully!")
    return results

if __name__ == "__main__":
    results = main()
