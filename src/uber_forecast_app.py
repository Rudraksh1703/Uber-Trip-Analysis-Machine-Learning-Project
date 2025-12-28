# Uber Trip Demand Forecasting Web Application
# Part 2: Web Application Development

from flask import Flask, request, jsonify, render_template_string
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import os

# Initialize Flask app
app = Flask(__name__)

# Global variables for models and data
models = {}
hourly_data = None

def load_models_and_data():
    """Load trained models and historical data"""
    global models, hourly_data

    try:
        # Load the best performing model (XGBoost based on our targets)
        models['xgboost'] = joblib.load('xgboost_model.pkl')
        models['random_forest'] = joblib.load('random_forest_model.pkl')
        models['gradient_boosting'] = joblib.load('gradient_boosting_model.pkl')

        # Load model results for ensemble weights
        results = joblib.load('model_results.pkl')
        models['ensemble_weights'] = results.get('ensemble_weights', {})

        print("Models loaded successfully!")

        # Load a small sample of historical data for feature preparation
        # In production, you'd load the full dataset
        hourly_data = pd.read_csv('d:/IN PROJECT 2/dataset/uber-raw-data-apr14.csv', nrows=10000)
        hourly_data['Date/Time'] = pd.to_datetime(hourly_data['Date/Time'])
        hourly_data.set_index('Date/Time', inplace=True)

        print(f"Historical data loaded: {len(hourly_data)} records")

    except Exception as e:
        print(f"Error loading models/data: {e}")

def prepare_features_for_prediction(target_datetime):
    """
    Prepare the 24-hour lagged features needed for prediction
    """
    target_dt = pd.to_datetime(target_datetime)

    # Get the 24 hours before the target time
    start_time = target_dt - timedelta(hours=24)

    # In a real application, you'd query your database for historical data
    # For this demo, we'll use synthetic data or a subset
    features = []

    # Create synthetic lagged features based on historical patterns
    # In production, this would query actual historical trip data
    base_demand = 50  # Base demand level

    # Add some realistic variation based on time of day
    hour = target_dt.hour
    if 6 <= hour <= 9:  # Morning rush
        base_demand *= 2.5
    elif 17 <= hour <= 19:  # Evening rush
        base_demand *= 2.2
    elif 22 <= hour <= 24 or 0 <= hour <= 2:  # Late night
        base_demand *= 0.3
    elif 2 <= hour <= 6:  # Early morning
        base_demand *= 0.4

    # Create 24 lagged features with some noise
    np.random.seed(42)  # For reproducible results
    for i in range(24):
        # Add trend and noise to simulate real data
        trend_factor = 1 + (i * 0.02)  # Slight upward trend
        noise = np.random.normal(0, base_demand * 0.3)
        feature_value = max(0, base_demand * trend_factor + noise)
        features.append(feature_value)

    return np.array(features).reshape(1, -1)

@app.route('/')
def home():
    """Serve the main page"""
    html_template = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Uber Trip Demand Forecaster</title>
        <style>
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                max-width: 800px;
                margin: 0 auto;
                padding: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                min-height: 100vh;
            }
            .container {
                background: rgba(255, 255, 255, 0.1);
                padding: 30px;
                border-radius: 15px;
                box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
                backdrop-filter: blur(8px);
                border: 1px solid rgba(255, 255, 255, 0.18);
            }
            h1 {
                text-align: center;
                margin-bottom: 30px;
                font-size: 2.5em;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
            }
            .form-group {
                margin-bottom: 20px;
            }
            label {
                display: block;
                margin-bottom: 8px;
                font-weight: 600;
                font-size: 1.1em;
            }
            input[type="datetime-local"] {
                width: 100%;
                padding: 12px;
                border: none;
                border-radius: 8px;
                font-size: 16px;
                background: rgba(255, 255, 255, 0.9);
                color: #333;
            }
            button {
                width: 100%;
                padding: 15px;
                background: linear-gradient(45deg, #ff6b6b, #ee5a52);
                color: white;
                border: none;
                border-radius: 8px;
                font-size: 18px;
                font-weight: 600;
                cursor: pointer;
                transition: transform 0.2s ease;
            }
            button:hover {
                transform: translateY(-2px);
                box-shadow: 0 5px 15px rgba(0,0,0,0.2);
            }
            .result {
                margin-top: 30px;
                padding: 20px;
                background: rgba(255, 255, 255, 0.2);
                border-radius: 10px;
                text-align: center;
                font-size: 1.2em;
                font-weight: 600;
            }
            .loading {
                display: none;
                text-align: center;
                margin: 20px 0;
            }
            .spinner {
                border: 4px solid #f3f3f3;
                border-top: 4px solid #3498db;
                border-radius: 50%;
                width: 40px;
                height: 40px;
                animation: spin 2s linear infinite;
                margin: 0 auto 10px;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🚕 Uber Trip Demand Forecaster</h1>
            <p style="text-align: center; margin-bottom: 30px; font-size: 1.1em;">
                Get hourly trip demand predictions for New York City using machine learning models
            </p>

            <div class="form-group">
                <label for="datetime">Select Date and Time:</label>
                <input type="datetime-local" id="datetime" name="datetime"
                       min="2014-04-01T00:00" max="2014-12-31T23:59" required>
            </div>

            <button onclick="getPrediction()">Get Trip Demand Forecast</button>

            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p>Analyzing historical data and generating forecast...</p>
            </div>

            <div class="result" id="result" style="display: none;">
                <h3>Forecast Result</h3>
                <p id="forecast-text"></p>
                <p style="font-size: 0.9em; margin-top: 10px; opacity: 0.8;">
                    Prediction based on XGBoost model trained on 2014 NYC Uber data
                </p>
            </div>
        </div>

        <script>
            function getPrediction() {
                const datetime = document.getElementById('datetime').value;
                if (!datetime) {
                    alert('Please select a date and time');
                    return;
                }

                // Show loading
                document.getElementById('loading').style.display = 'block';
                document.getElementById('result').style.display = 'none';

                // Make API call
                fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({datetime: datetime})
                })
                .then(response => response.json())
                .then(data => {
                    // Hide loading
                    document.getElementById('loading').style.display = 'none';

                    if (data.error) {
                        alert('Error: ' + data.error);
                    } else {
                        // Show result
                        const forecastText = document.getElementById('forecast-text');
                        forecastText.innerHTML = `
                            <span style="font-size: 2em; color: #ffd700;">${Math.round(data.prediction)}</span><br>
                            <span style="font-size: 0.9em;">expected Uber trips</span><br>
                            <span style="font-size: 0.8em; margin-top: 10px; display: block;">
                                For ${new Date(data.datetime).toLocaleString()}
                            </span>
                        `;
                        document.getElementById('result').style.display = 'block';
                    }
                })
                .catch(error => {
                    document.getElementById('loading').style.display = 'none';
                    alert('Error: ' + error.message);
                });
            }

            // Set default datetime to next hour
            const now = new Date();
            now.setHours(now.getHours() + 1);
            now.setMinutes(0);
            now.setSeconds(0);
            document.getElementById('datetime').value = now.toISOString().slice(0, 16);
        </script>
    </body>
    </html>
    """
    return render_template_string(html_template)

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for trip demand prediction"""
    try:
        data = request.get_json()
        target_datetime = data.get('datetime')

        if not target_datetime:
            return jsonify({'error': 'DateTime is required'}), 400

        # Prepare features for prediction
        features = prepare_features_for_prediction(target_datetime)

        # Make prediction using XGBoost (best performing model)
        prediction = models['xgboost'].predict(features)[0]

        return jsonify({
            'datetime': target_datetime,
            'prediction': float(prediction),
            'model': 'XGBoost'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'models_loaded': len(models) > 0})

if __name__ == '__main__':
    print("Loading models and data...")
    load_models_and_data()

    print("Starting Uber Trip Demand Forecasting Web App...")
    print("Open http://localhost:5000 in your browser")

    app.run(debug=True, host='0.0.0.0', port=5000)
