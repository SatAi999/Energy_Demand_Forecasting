# Quick Start Guide

## Installation & Setup

### Step 1: Verify Python Installation
```bash
python --version
# Should be Python 3.8 or higher
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Verify Data File
Ensure `Database.csv` is in the project root directory.

---

## Training the Model

### Run Complete Training Pipeline
```bash
python train.py
```

**What happens during training:**
1. ✅ Data preprocessing (outlier removal, missing values)
2. ✅ Feature engineering (50+ features created)
3. ✅ Model training (LightGBM + XGBoost)
4. ✅ Model evaluation (RMSE, MAE, MAPE, R²)
5. ✅ SHAP explainability analysis
6. ✅ Short-term forecasting (1h & 3h)
7. ✅ Save models and plots

**Expected Training Time:** 3-5 minutes

**Output Directory Structure:**
```
outputs/
├── models/
│   ├── best_model.pkl
│   ├── feature_engineer.pkl
│   └── preprocessor.pkl
├── plots/
│   ├── actual_vs_predicted.png
│   ├── residual_analysis.png
│   ├── shap_summary.png
│   ├── shap_bar.png
│   └── forecast_comparison.png
├── predictions.csv
├── forecast_1hour.csv
├── forecast_3hour.csv
├── model_comparison.csv
└── top_features.csv
```

---

## Launching the Dashboard

### Start Streamlit Application
```bash
streamlit run dashboard.py
```

**Dashboard Features:**
- 🏠 **Overview**: Dataset stats and model metrics
- 📈 **Model Performance**: Visualizations and analysis
- 🔮 **Forecasting**: 1-hour and 3-hour predictions
- 🔍 **Feature Importance**: SHAP analysis
- 📊 **Data Explorer**: Interactive EDA

**Access URL:** http://localhost:8501

---

## Understanding the Results

### Model Performance Metrics

**RMSE (Root Mean Square Error)**
- Lower is better
- Penalizes large errors more heavily
- Target: < 500 kW

**MAE (Mean Absolute Error)**
- Average absolute difference
- More interpretable than RMSE
- Target: < 350 kW

**MAPE (Mean Absolute Percentage Error)**
- Percentage error metric
- Easy to communicate
- Target: < 2.5%

**R² Score**
- Proportion of variance explained
- Range: 0 to 1 (1 is perfect)
- Target: > 0.98

### Interpreting SHAP Results

**What SHAP Shows:**
- Which features matter most for predictions
- How each feature impacts the model output
- Why certain predictions were made

**Expected Finding:**
Lag features (recent demand values) will dominate because:
- Energy demand is highly autocorrelated
- Recent history is the best predictor of near-term future
- System inertia prevents sudden changes

---

## Common Tasks

### View Model Comparison
```bash
# After training, check:
cat outputs/model_comparison.csv
```

### Check Top Features
```bash
# View SHAP feature importance:
cat outputs/top_features.csv
```

### Examine Forecasts
```python
import pandas as pd

# Load 1-hour forecast
forecast_1h = pd.read_csv('outputs/forecast_1hour.csv')
print(forecast_1h)

# Load 3-hour forecast
forecast_3h = pd.read_csv('outputs/forecast_3hour.csv')
print(forecast_3h)
```

### Load Trained Model
```python
import joblib

# Load best model
model = joblib.load('outputs/models/best_model.pkl')

# Load feature engineer
engineer = joblib.load('outputs/models/feature_engineer.pkl')

# Make predictions
# predictions = model.predict(X_new)
```

---

## Troubleshooting

### Issue: Module not found
```bash
# Solution: Install dependencies
pip install -r requirements.txt --upgrade
```

### Issue: Dashboard shows error
```bash
# Solution: Run training first
python train.py

# Then start dashboard
streamlit run dashboard.py
```

### Issue: Out of memory
```python
# Solution: Reduce SHAP sample size
# Edit src/explainability.py, line ~60
self.shap_values = self.explainer.shap_values(data.sample(1000))
```

### Issue: Training takes too long
```python
# Solution: Reduce n_estimators in model_training.py
# Change from 500 to 200 for faster training
'n_estimators': 200
```

---

## Next Steps

1. **Review Outputs**
   - Check `outputs/plots/` for visualizations
   - Review `outputs/model_comparison.csv` for metrics

2. **Explore Dashboard**
   - Navigate through all 5 pages
   - Interact with filters and sliders

3. **Customize Features**
   - Add new features in `src/feature_engineering.py`
   - Retrain and compare results

4. **Deploy Model**
   - Use saved models for production
   - Create API endpoint for real-time predictions

---

## Best Practices

✅ **Always run training before dashboard**
✅ **Check outputs directory for generated files**
✅ **Review SHAP plots to understand model behavior**
✅ **Use time-series split (never shuffle)**
✅ **Monitor forecast accuracy over different horizons**

---

## Getting Help

**Check Documentation:**
- `README.md` - Full project overview
- `ARCHITECTURE.md` - System design details
- Code docstrings - Inline documentation

**Verify Installation:**
```bash
python -c "import lightgbm, xgboost, shap, streamlit; print('All packages installed!')"
```

---

**Ready to start? Run:**
```bash
python train.py && streamlit run dashboard.py
```
