"""
Model Training Module
Trains and tunes LightGBM and XGBoost models for demand forecasting
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    Handles model training, hyperparameter tuning, and model selection
    for renewable energy demand forecasting
    """
    
    def __init__(self, X_train: pd.DataFrame, X_test: pd.DataFrame,
                 y_train: pd.Series, y_test: pd.Series):
        """
        Initialize model trainer
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training target
            y_test: Test target
        """
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        
        self.lgb_model = None
        self.xgb_model = None
        self.best_model = None
        self.best_model_name = None
        
        self.lgb_params = None
        self.xgb_params = None
        
    def get_lightgbm_params(self) -> Dict:
        """
        Get optimized hyperparameters for LightGBM
        
        Returns:
            Dictionary of LightGBM parameters
        """
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'n_estimators': 500,
            'max_depth': 8,
            'min_child_samples': 20,
            'subsample': 0.8,
            'subsample_freq': 1,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            'random_state': 42,
            'verbose': -1,
            'n_jobs': -1
        }
        return params
    
    def get_xgboost_params(self) -> Dict:
        """
        Get optimized hyperparameters for XGBoost
        
        Returns:
            Dictionary of XGBoost parameters
        """
        params = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'booster': 'gbtree',
            'max_depth': 8,
            'learning_rate': 0.05,
            'n_estimators': 500,
            'min_child_weight': 3,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'gamma': 0.1,
            'reg_alpha': 0.1,
            'reg_lambda': 1,
            'random_state': 42,
            'n_jobs': -1
        }
        return params
    
    def train_lightgbm(self, params: Dict = None) -> lgb.LGBMRegressor:
        """
        Train LightGBM model
        
        Args:
            params: Optional custom parameters
            
        Returns:
            Trained LightGBM model
        """
        print("\n" + "="*60)
        print("TRAINING LIGHTGBM MODEL")
        print("="*60)
        
        if params is None:
            params = self.get_lightgbm_params()
        
        self.lgb_params = params
        
        print("\nParameters:")
        for key, value in params.items():
            if key not in ['verbose', 'n_jobs']:
                print(f"  {key}: {value}")
        
        # Create and train model
        self.lgb_model = lgb.LGBMRegressor(**params)
        
        # Train with early stopping
        self.lgb_model.fit(
            self.X_train, self.y_train,
            eval_set=[(self.X_test, self.y_test)],
            eval_metric='rmse',
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        
        print(f"\nBest iteration: {self.lgb_model.best_iteration_}")
        print("LightGBM training complete!")
        
        return self.lgb_model
    
    def train_xgboost(self, params: Dict = None) -> xgb.XGBRegressor:
        """
        Train XGBoost model
        
        Args:
            params: Optional custom parameters
            
        Returns:
            Trained XGBoost model
        """
        print("\n" + "="*60)
        print("TRAINING XGBOOST MODEL")
        print("="*60)
        
        if params is None:
            params = self.get_xgboost_params()
        
        self.xgb_params = params
        
        print("\nParameters:")
        for key, value in params.items():
            if key not in ['n_jobs']:
                print(f"  {key}: {value}")
        
        # Create and train model with early stopping configuration
        params['early_stopping_rounds'] = 50
        params['eval_metric'] = 'rmse'
        self.xgb_model = xgb.XGBRegressor(**params)
        
        # Train with early stopping
        self.xgb_model.fit(
            self.X_train, self.y_train,
            eval_set=[(self.X_test, self.y_test)],
            verbose=False
        )
        
        print(f"\nBest iteration: {self.xgb_model.best_iteration}")
        print("XGBoost training complete!")
        
        return self.xgb_model
    
    def cross_validate_model(self, model_type: str = 'lightgbm', n_splits: int = 5) -> Dict:
        """
        Perform time-series cross-validation
        
        Args:
            model_type: 'lightgbm' or 'xgboost'
            n_splits: Number of CV splits
            
        Returns:
            Dictionary with CV scores
        """
        print(f"\nPerforming {n_splits}-fold time-series cross-validation for {model_type.upper()}...")
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        cv_scores = {
            'rmse': [],
            'mae': [],
            'r2': []
        }
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(self.X_train)):
            X_tr, X_val = self.X_train.iloc[train_idx], self.X_train.iloc[val_idx]
            y_tr, y_val = self.y_train.iloc[train_idx], self.y_train.iloc[val_idx]
            
            if model_type == 'lightgbm':
                params = self.get_lightgbm_params()
                params['n_estimators'] = 200  # Reduce for faster CV
                model = lgb.LGBMRegressor(**params)
            else:
                params = self.get_xgboost_params()
                params['n_estimators'] = 200
                model = xgb.XGBRegressor(**params)
            
            model.fit(X_tr, y_tr, verbose=False)
            y_pred = model.predict(X_val)
            
            cv_scores['rmse'].append(np.sqrt(mean_squared_error(y_val, y_pred)))
            cv_scores['mae'].append(mean_absolute_error(y_val, y_pred))
            cv_scores['r2'].append(r2_score(y_val, y_pred))
        
        print(f"\nCV Results ({n_splits} folds):")
        print(f"  RMSE: {np.mean(cv_scores['rmse']):.2f} (+/- {np.std(cv_scores['rmse']):.2f})")
        print(f"  MAE:  {np.mean(cv_scores['mae']):.2f} (+/- {np.std(cv_scores['mae']):.2f})")
        print(f"  R²:   {np.mean(cv_scores['r2']):.4f} (+/- {np.std(cv_scores['r2']):.4f})")
        
        return cv_scores
    
    def evaluate_model(self, model, X: pd.DataFrame, y: pd.Series, 
                      dataset_name: str = 'Test') -> Dict:
        """
        Evaluate model performance
        
        Args:
            model: Trained model
            X: Features
            y: Target
            dataset_name: Name of dataset (for printing)
            
        Returns:
            Dictionary with evaluation metrics
        """
        y_pred = model.predict(X)
        
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        mae = mean_absolute_error(y, y_pred)
        mape = np.mean(np.abs((y - y_pred) / y)) * 100
        r2 = r2_score(y, y_pred)
        
        metrics = {
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
            'r2': r2,
            'predictions': y_pred
        }
        
        return metrics
    
    def compare_models(self) -> Tuple[object, str, Dict]:
        """
        Compare LightGBM and XGBoost models and select the best
        
        Returns:
            Tuple of (best_model, model_name, comparison_results)
        """
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        # Evaluate both models
        lgb_metrics = self.evaluate_model(self.lgb_model, self.X_test, self.y_test, 'Test')
        xgb_metrics = self.evaluate_model(self.xgb_model, self.X_test, self.y_test, 'Test')
        
        # Print comparison
        print("\nLightGBM Performance:")
        print(f"  RMSE: {lgb_metrics['rmse']:.2f}")
        print(f"  MAE:  {lgb_metrics['mae']:.2f}")
        print(f"  MAPE: {lgb_metrics['mape']:.2f}%")
        print(f"  R²:   {lgb_metrics['r2']:.4f}")
        
        print("\nXGBoost Performance:")
        print(f"  RMSE: {xgb_metrics['rmse']:.2f}")
        print(f"  MAE:  {xgb_metrics['mae']:.2f}")
        print(f"  MAPE: {xgb_metrics['mape']:.2f}%")
        print(f"  R²:   {xgb_metrics['r2']:.4f}")
        
        # Select best model based on RMSE
        if lgb_metrics['rmse'] < xgb_metrics['rmse']:
            self.best_model = self.lgb_model
            self.best_model_name = 'LightGBM'
            best_metrics = lgb_metrics
        else:
            self.best_model = self.xgb_model
            self.best_model_name = 'XGBoost'
            best_metrics = xgb_metrics
        
        print("\n" + "="*60)
        print(f"BEST MODEL: {self.best_model_name}")
        print("="*60)
        
        comparison = {
            'lightgbm': lgb_metrics,
            'xgboost': xgb_metrics,
            'best_model_name': self.best_model_name,
            'best_metrics': best_metrics
        }
        
        return self.best_model, self.best_model_name, comparison
    
    def save_model(self, filepath: str, model_name: str = None):
        """
        Save trained model to disk
        
        Args:
            filepath: Path to save model
            model_name: Optional model name ('lightgbm', 'xgboost', or 'best')
        """
        if model_name == 'lightgbm' or (model_name is None and self.best_model_name == 'LightGBM'):
            model = self.lgb_model
            name = 'LightGBM'
        elif model_name == 'xgboost' or (model_name is None and self.best_model_name == 'XGBoost'):
            model = self.xgb_model
            name = 'XGBoost'
        else:
            model = self.best_model
            name = self.best_model_name
        
        joblib.dump(model, filepath)
        print(f"\n{name} model saved to: {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load model from disk
        
        Args:
            filepath: Path to load model from
        """
        model = joblib.load(filepath)
        print(f"Model loaded from: {filepath}")
        return model
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance from best model
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance
        """
        if self.best_model is None:
            raise ValueError("No best model available. Train and compare models first.")
        
        feature_names = self.X_train.columns
        
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
        else:
            raise ValueError("Model does not have feature_importances_ attribute")
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)


if __name__ == "__main__":
    print("Model training module loaded successfully")
