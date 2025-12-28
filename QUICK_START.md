# 🚀 Quick Start Guide - Uber Trip Demand Forecasting

## 1. Environment Setup

```bash
# Navigate to project directory
cd uber_trip_forecasting

# Install dependencies
pip install -r docs/requirements.txt
```

## 2. Train Models (First Time)

```bash
# Run the complete training pipeline
python src/uber_demand_forecasting.py
# or
python src/project_verification.py
```

## 3. Generate Visualizations

```bash
# Create all 15+ comprehensive visualizations
python src/comprehensive_visualization_analysis.py
```

## 4. Start Web Application

```bash
# Launch the forecasting web app
python src/uber_forecast_app_fixed.py
```

## 5. Access the Application

- **Web Interface**: http://localhost:5000
- **Features**:
  - Select any date/time (2014-2050)
  - Get instant trip demand predictions
  - View model confidence and methodology

## 📁 Key Files

- **`src/uber_demand_forecasting.py`** - Main training script
- **`src/uber_forecast_app_fixed.py`** - Web application
- **`models/`** - Trained ML models (.pkl files)
- **`visualizations/`** - Generated plots and charts
- **`docs/`** - Reports and documentation

## 🎯 What You Get

✅ **3.8M+ trip records** processed
✅ **93.26% R² accuracy** with XGBoost
✅ **Future predictions** through 2050
✅ **Interactive web app** for real-time forecasting
✅ **15+ comprehensive visualizations**
✅ **Complete documentation** and reports

## 🔧 Troubleshooting

**Models not loading?**
- Ensure models are trained first
- Check paths in `src/uber_forecast_app_fixed.py`

**Data not loading?**
- Verify CSV files exist in `data/raw/`
- Check file permissions and encoding

**Visualizations not generating?**
- Ensure matplotlib and seaborn are installed
- Check file paths in visualization scripts

## 📞 Need Help?

1. Check `docs/training_record.txt` for training details
2. Review `visualizations/` for analysis insights
3. Run `python src/project_verification.py` for diagnostics

---

**Ready to predict Uber demand anywhere, anytime! 🚕✨**
