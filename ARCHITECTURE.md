# AI-Based Renewable Energy Demand Forecasting System

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         RAW DATA INPUT                           │
│                      (Database.csv)                              │
│              5-minute interval energy demand data                │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                   1. DATA PREPROCESSING                          │
│  • Parse timestamps                                              │
│  • Sort chronologically                                          │
│  • Handle missing values (forward-fill + rolling mean)          │
│  • Remove outliers (IQR method, 3x IQR boundaries)              │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                  2. FEATURE ENGINEERING                          │
│                                                                  │
│  LAG FEATURES (7 lags):                                         │
│  • demand_lag_1, 3, 6, 12, 24, 48, 288                         │
│                                                                  │
│  ROLLING STATISTICS (3 windows: 6, 12, 36):                    │
│  • Rolling mean, std, max, min                                  │
│                                                                  │
│  TIME-BASED FEATURES:                                           │
│  • Hour, minute, day_of_week, month, quarter                   │
│  • Binary: is_weekend, is_night, is_peak_hour                  │
│  • Cyclical: hour_sin/cos, month_sin/cos                       │
│                                                                  │
│  INTERACTION FEATURES:                                          │
│  • Temperature × hour                                           │
│  • Wind speed × hour                                            │
│  • Humidity × temperature                                       │
│  • PV/Wind production ratio                                     │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                3. TRAIN-TEST SPLIT                               │
│  • 80% Training, 20% Testing                                    │
│  • Time-series split (chronological, no shuffle)                │
│  • TimeSeriesSplit for cross-validation (5 folds)               │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    4. MODEL TRAINING                             │
│                                                                  │
│  PRIMARY MODEL: LightGBM                                        │
│  ├─ num_leaves=31                                               │
│  ├─ learning_rate=0.05                                          │
│  ├─ n_estimators=500                                            │
│  ├─ max_depth=8                                                 │
│  └─ Early stopping: 50 rounds                                   │
│                                                                  │
│  SECONDARY MODEL: XGBoost                                       │
│  ├─ max_depth=8                                                 │
│  ├─ learning_rate=0.05                                          │
│  ├─ n_estimators=500                                            │
│  └─ Early stopping: 50 rounds                                   │
│                                                                  │
│  → Best model selected based on RMSE                            │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                     5. EVALUATION                                │
│                                                                  │
│  METRICS:                                                        │
│  • RMSE (Root Mean Square Error)                                │
│  • MAE (Mean Absolute Error)                                    │
│  • MAPE (Mean Absolute Percentage Error)                        │
│  • R² Score (Coefficient of Determination)                      │
│                                                                  │
│  VISUALIZATIONS:                                                │
│  • Actual vs Predicted (time series + scatter)                  │
│  • Residual analysis (distribution + Q-Q plot)                  │
│  • Error by hour of day                                         │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│              6. MODEL EXPLAINABILITY (SHAP)                      │
│                                                                  │
│  SHAP ANALYSIS:                                                 │
│  • TreeExplainer for LightGBM/XGBoost                          │
│  • Global feature importance (summary plot)                     │
│  • Top 20 features with mean |SHAP values|                     │
│  • Lag feature dominance analysis                               │
│  • Dependence plots for key features                            │
│                                                                  │
│  KEY INSIGHT:                                                   │
│  → Lag features contribute 60-80% of predictions                │
│  → Recent demand is the strongest predictor                     │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                7. SHORT-TERM FORECASTING                         │
│                                                                  │
│  RECURSIVE PREDICTION STRATEGY:                                 │
│  ┌───────────────────────────────────────────┐                 │
│  │ 1. Start with last known data (288 lags) │                 │
│  │ 2. Create features for next timestep      │                 │
│  │ 3. Predict demand                          │                 │
│  │ 4. Add prediction to lag history           │                 │
│  │ 5. Repeat for horizon                      │                 │
│  └───────────────────────────────────────────┘                 │
│                                                                  │
│  OUTPUTS:                                                        │
│  • 1-Hour Forecast (12 × 5-minute intervals)                   │
│  • 3-Hour Forecast (36 × 5-minute intervals)                   │
│  • Visualization with historical context                        │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    8. STREAMLIT DASHBOARD                        │
│                                                                  │
│  PAGES:                                                          │
│  ├─ Overview: Dataset stats, model comparison                   │
│  ├─ Model Performance: Metrics, plots, residuals                │
│  ├─ Forecasting: 1h/3h predictions with viz                     │
│  ├─ Feature Importance: SHAP analysis                           │
│  └─ Data Explorer: EDA, correlations, patterns                  │
│                                                                  │
│  INTERACTIVE FEATURES:                                          │
│  • Sample size selection                                        │
│  • Forecast horizon switching                                   │
│  • Real-time metric updates                                     │
│  • Downloadable forecasts                                       │
└─────────────────────────────────────────────────────────────────┘
```

## Data Flow

```
Database.csv (315,650 rows)
    │
    ├─→ Preprocessing (handle missing, remove outliers)
    │       │
    │       └─→ ~315,000 clean rows
    │
    ├─→ Feature Engineering (create 50+ features)
    │       │
    │       └─→ Drop NaN rows from lagging (~314,600 rows)
    │
    ├─→ Train-Test Split (80/20)
    │       │
    │       ├─→ Training: ~251,680 rows
    │       └─→ Testing: ~62,920 rows
    │
    ├─→ Model Training
    │       │
    │       ├─→ LightGBM (primary)
    │       └─→ XGBoost (comparison)
    │
    ├─→ Evaluation
    │       │
    │       └─→ Metrics + Plots
    │
    ├─→ SHAP Explainability
    │       │
    │       └─→ Feature importance analysis
    │
    └─→ Forecasting
            │
            ├─→ 1-hour forecast (12 predictions)
            └─→ 3-hour forecast (36 predictions)
```

## Feature Hierarchy

```
Total Features: ~50

1. LAG FEATURES (7) [HIGHEST IMPORTANCE]
   └─ demand_lag_1, 3, 6, 12, 24, 48, 288

2. ROLLING FEATURES (12)
   ├─ Window 6:  mean, std, max, min
   ├─ Window 12: mean, std, max, min
   └─ Window 36: mean, std, max, min

3. TIME FEATURES (16)
   ├─ Linear: hour, minute, day_of_week, day_of_month,
   │          month, quarter, day_of_year
   ├─ Binary: is_weekend, is_night, is_peak_hour
   └─ Cyclical: hour_sin, hour_cos, month_sin, month_cos

4. WEATHER FEATURES (6)
   └─ Temperature, Humidity, Wind_speed, DHI, DNI, GHI

5. PRODUCTION FEATURES (2)
   └─ PV_production, Wind_production

6. INTERACTION FEATURES (5)
   ├─ temp_hour_interaction
   ├─ wind_hour_interaction
   ├─ humidity_temp_interaction
   ├─ total_renewable_production
   └─ pv_wind_ratio

7. SEASON/DAY FEATURES (2)
   └─ Season, Day_of_the_week
```

## Model Selection Logic

```
┌─────────────────┐       ┌─────────────────┐
│   LightGBM      │       │    XGBoost      │
│   Training      │       │    Training     │
└────────┬────────┘       └────────┬────────┘
         │                         │
         ├─────────────────────────┤
         │                         │
         ▼                         ▼
    ┌────────────────────────────────┐
    │   Evaluate on Test Set         │
    │   • Calculate RMSE, MAE, MAPE  │
    │   • Calculate R² Score         │
    └────────┬───────────────────────┘
             │
             ▼
    ┌────────────────────┐
    │  Compare RMSE      │
    │  Select Best Model │
    └────────┬───────────┘
             │
             ▼
    ┌────────────────────────────┐
    │  Save Best Model           │
    │  • Model pickle            │
    │  • Feature engineer        │
    │  • Preprocessor            │
    └────────────────────────────┘
```

## Performance Expectations

```
Expected Model Performance:
┌──────────────┬──────────────┬─────────────┐
│   Metric     │   Target     │  Excellence │
├──────────────┼──────────────┼─────────────┤
│   RMSE       │   < 500      │   < 300     │
│   MAE        │   < 350      │   < 200     │
│   MAPE       │   < 2.5%     │   < 1.5%    │
│   R²         │   > 0.98     │   > 0.99    │
└──────────────┴──────────────┴─────────────┘

Forecast Accuracy (Expected):
• 1-hour forecast: MAPE < 1.5%
• 3-hour forecast: MAPE < 2.5%
```

## Deployment Pipeline

```
1. Training Phase (train.py)
   ├─ Load data
   ├─ Preprocess
   ├─ Engineer features
   ├─ Train models
   ├─ Evaluate
   ├─ SHAP analysis
   └─ Save artifacts
       ├─ outputs/models/*.pkl
       ├─ outputs/plots/*.png
       └─ outputs/*.csv

2. Dashboard Phase (dashboard.py)
   ├─ Load artifacts
   ├─ Create interactive UI
   └─ Enable real-time exploration

3. Production Deployment (Optional)
   ├─ Load saved model
   ├─ Create API endpoint
   ├─ Serve predictions
   └─ Monitor performance
```

## Why This Architecture?

1. **Modularity**: Each component is independent and testable
2. **Scalability**: Easy to add new features or models
3. **Explainability**: SHAP provides transparency
4. **Production-Ready**: Clean separation of training and inference
5. **Maintainability**: Well-documented and structured code

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| LightGBM over Deep Learning | Faster, more accurate for tabular time-series |
| Time-series split (no shuffle) | Prevents data leakage from future |
| Extensive lag features | Captures strong autocorrelation |
| SHAP over LIME | Better for tree-based models |
| Streamlit over Flask | Rapid prototyping, interactive widgets |
| Recursive forecasting | Mimics real-world deployment scenario |

---

**Built for maximum accuracy, interpretability, and production readiness.**
