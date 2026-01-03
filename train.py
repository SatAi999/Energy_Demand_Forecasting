"""
Main Training Pipeline
Orchestrates the complete training workflow from data loading to model deployment
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime
import joblib
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.model_training import ModelTrainer
from src.evaluation import ModelEvaluator
from src.explainability import ModelExplainer
from src.forecasting import DemandForecaster


def create_train_test_split(data: pd.DataFrame, test_size: float = 0.2):
    """
    Create time-series train-test split (no shuffling)
    
    Args:
        data: Engineered dataset
        test_size: Proportion of data for testing
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    split_index = int(len(data) * (1 - test_size))
    
    # Features to exclude
    exclude_cols = ['Time', 'Electric_demand', 'Unnamed: 0']
    feature_cols = [col for col in data.columns if col not in exclude_cols]
    
    # Split data
    train_data = data.iloc[:split_index]
    test_data = data.iloc[split_index:]
    
    X_train = train_data[feature_cols]
    X_test = test_data[feature_cols]
    y_train = train_data['Electric_demand']
    y_test = test_data['Electric_demand']
    
    print(f"\nTrain-Test Split:")
    print(f"  Training set: {len(X_train)} samples ({(1-test_size)*100:.0f}%)")
    print(f"  Test set:     {len(X_test)} samples ({test_size*100:.0f}%)")
    print(f"  Features:     {len(feature_cols)}")
    
    return X_train, X_test, y_train, y_test, test_data


def main():
    """
    Main training pipeline
    """
    print("\n" + "="*80)
    print(" "*15 + "RENEWABLE ENERGY DEMAND FORECASTING SYSTEM")
    print(" "*25 + "AI-Based Training Pipeline")
    print("="*80)
    
    start_time = datetime.now()
    
    # =====================================================================
    # STEP 1: DATA PREPROCESSING
    # =====================================================================
    print("\n[STEP 1/7] DATA PREPROCESSING")
    preprocessor = DataPreprocessor('Database.csv')
    clean_data = preprocessor.preprocess()
    
    # =====================================================================
    # STEP 2: FEATURE ENGINEERING
    # =====================================================================
    print("\n[STEP 2/7] FEATURE ENGINEERING")
    engineer = FeatureEngineer(clean_data, target_column='Electric_demand')
    engineered_data = engineer.engineer_features()
    
    print("\nFeature Summary:")
    print(engineer.get_feature_summary())
    
    # =====================================================================
    # STEP 3: TRAIN-TEST SPLIT
    # =====================================================================
    print("\n[STEP 3/7] TRAIN-TEST SPLIT")
    X_train, X_test, y_train, y_test, test_data = create_train_test_split(
        engineered_data, test_size=0.2
    )
    
    # =====================================================================
    # STEP 4: MODEL TRAINING
    # =====================================================================
    print("\n[STEP 4/7] MODEL TRAINING")
    
    trainer = ModelTrainer(X_train, X_test, y_train, y_test)
    
    # Train LightGBM
    lgb_model = trainer.train_lightgbm()
    
    # Train XGBoost
    xgb_model = trainer.train_xgboost()
    
    # Compare and select best
    best_model, best_model_name, comparison = trainer.compare_models()
    
    # =====================================================================
    # STEP 5: MODEL EVALUATION
    # =====================================================================
    print("\n[STEP 5/7] MODEL EVALUATION")
    
    y_pred = best_model.predict(X_test)
    evaluator = ModelEvaluator(y_test, y_pred, model_name=best_model_name)
    
    # Calculate and print metrics
    metrics = evaluator.calculate_metrics()
    evaluator.print_metrics()
    
    # Create output directory
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('outputs/plots', exist_ok=True)
    os.makedirs('outputs/models', exist_ok=True)
    
    # Generate evaluation plots
    evaluator.plot_actual_vs_predicted(save_path='outputs/plots/actual_vs_predicted.png')
    evaluator.plot_residuals(save_path='outputs/plots/residual_analysis.png')
    
    # =====================================================================
    # STEP 6: MODEL EXPLAINABILITY (SHAP)
    # =====================================================================
    print("\n[STEP 6/7] MODEL EXPLAINABILITY")
    
    explainer = ModelExplainer(best_model, X_train, X_test)
    explainer_report = explainer.generate_explainability_report(save_dir='outputs/plots')
    
    # =====================================================================
    # STEP 7: SHORT-TERM FORECASTING
    # =====================================================================
    print("\n[STEP 7/7] SHORT-TERM FORECASTING")
    
    # Use last 24 hours of data for forecasting
    last_24h_data = engineered_data.iloc[-288*3:]  # 3 days for safety
    
    # Get feature columns used in training
    exclude_cols = ['Time', 'Electric_demand', 'Unnamed: 0']
    feature_cols = [col for col in engineered_data.columns if col not in exclude_cols]
    
    forecaster = DemandForecaster(best_model, engineer, last_24h_data, feature_cols=feature_cols)
    
    # Generate forecasts
    forecast_1h = forecaster.forecast_1hour()
    forecast_3h = forecaster.forecast_3hour()
    
    # Visualize forecasts
    forecaster.compare_forecasts(
        forecast_1h, forecast_3h,
        save_path='outputs/plots/forecast_comparison.png'
    )
    
    # Save forecasts
    forecast_1h['forecast'].to_csv('outputs/forecast_1hour.csv', index=False)
    forecast_3h['forecast'].to_csv('outputs/forecast_3hour.csv', index=False)
    
    # =====================================================================
    # SAVE ARTIFACTS
    # =====================================================================
    print("\n" + "="*60)
    print("SAVING MODEL AND ARTIFACTS")
    print("="*60)
    
    # Save best model
    trainer.save_model('outputs/models/best_model.pkl')
    
    # Save feature engineer for deployment
    joblib.dump(engineer, 'outputs/models/feature_engineer.pkl')
    
    # Save preprocessor
    joblib.dump(preprocessor, 'outputs/models/preprocessor.pkl')
    
    # Save feature list
    feature_list = X_train.columns.tolist()
    joblib.dump(feature_list, 'outputs/models/feature_list.pkl')
    
    # Save model comparison results
    comparison_df = pd.DataFrame({
        'Model': ['LightGBM', 'XGBoost', 'Best Model'],
        'RMSE': [
            comparison['lightgbm']['rmse'],
            comparison['xgboost']['rmse'],
            comparison['best_metrics']['rmse']
        ],
        'MAE': [
            comparison['lightgbm']['mae'],
            comparison['xgboost']['mae'],
            comparison['best_metrics']['mae']
        ],
        'MAPE': [
            comparison['lightgbm']['mape'],
            comparison['xgboost']['mape'],
            comparison['best_metrics']['mape']
        ],
        'R²': [
            comparison['lightgbm']['r2'],
            comparison['xgboost']['r2'],
            comparison['best_metrics']['r2']
        ]
    })
    comparison_df.to_csv('outputs/model_comparison.csv', index=False)
    
    # Save SHAP top features
    explainer_report['top_features'].to_csv('outputs/top_features.csv', index=False)
    
    # Save predictions for dashboard
    predictions_df = pd.DataFrame({
        'Time': test_data['Time'].values,
        'Actual_Demand': y_test.values,
        'Predicted_Demand': y_pred
    })
    predictions_df.to_csv('outputs/predictions.csv', index=False)
    
    print("\nSaved artifacts:")
    print("  ✓ Model: outputs/models/best_model.pkl")
    print("  ✓ Feature Engineer: outputs/models/feature_engineer.pkl")
    print("  ✓ Preprocessor: outputs/models/preprocessor.pkl")
    print("  ✓ Plots: outputs/plots/")
    print("  ✓ Forecasts: outputs/forecast_*.csv")
    print("  ✓ Predictions: outputs/predictions.csv")
    
    # =====================================================================
    # FINAL SUMMARY
    # =====================================================================
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print("\n" + "="*80)
    print(" "*20 + "TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("="*80)
    
    print(f"\n📊 FINAL RESULTS:")
    print(f"  • Best Model: {best_model_name}")
    print(f"  • RMSE: {metrics['RMSE']:.2f}")
    print(f"  • MAE: {metrics['MAE']:.2f}")
    print(f"  • MAPE: {metrics['MAPE']:.2f}%")
    print(f"  • R² Score: {metrics['R²']:.4f}")
    print(f"\n⏱️  Total Training Time: {duration:.2f} seconds ({duration/60:.2f} minutes)")
    
    print("\n🚀 NEXT STEPS:")
    print("  1. Review outputs/plots/ for visualizations")
    print("  2. Check outputs/model_comparison.csv for detailed metrics")
    print("  3. Launch Streamlit dashboard: streamlit run dashboard.py")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
