"""
Feature Engineering Module
Creates lag features, rolling statistics, and time-based features
"""

import pandas as pd
import numpy as np
from typing import List
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    Handles advanced feature engineering for time-series demand forecasting:
    - Lag features
    - Rolling statistics (mean, std, max, min)
    - Time-based features (hour, day, week, month, etc.)
    """
    
    def __init__(self, data: pd.DataFrame, target_column: str = 'Electric_demand'):
        """
        Initialize feature engineer
        
        Args:
            data: Preprocessed DataFrame with Time column
            target_column: Name of the target variable
        """
        self.data = data.copy()
        self.target_column = target_column
        self.engineered_data = None
        
    def create_lag_features(self, df: pd.DataFrame = None, lags: List[int] = None) -> pd.DataFrame:
        """
        Create lag features for demand prediction
        
        For 5-minute interval data:
        - t-1, t-3, t-6, t-12 (5min, 15min, 30min, 1hr)
        - t-24, t-48 (2hr, 4hr)
        - t-288 (1 day = 288 5-minute intervals)
        
        Args:
            df: DataFrame to add features to (if None, uses self.data)
            lags: List of lag periods to create
            
        Returns:
            DataFrame with lag features added
        """
        if lags is None:
            # Default lags for 5-minute interval data
            lags = [1, 3, 6, 12, 24, 48, 288]
        
        print(f"\nCreating lag features: {lags}")
        
        if df is None:
            df = self.data.copy()
        
        for lag in lags:
            df[f'demand_lag_{lag}'] = df[self.target_column].shift(lag)
            
        print(f"Created {len(lags)} lag features")
        
        return df
    
    def create_rolling_features(self, df: pd.DataFrame = None, windows: List[int] = None) -> pd.DataFrame:
        """
        Create rolling statistics features
        
        For 5-minute data:
        - 6 intervals = 30 minutes
        - 12 intervals = 1 hour
        - 36 intervals = 3 hours
        
        Args:
            df: DataFrame to add features to (if None, uses self.data)
            windows: List of rolling window sizes
            
        Returns:
            DataFrame with rolling features added
        """
        if windows is None:
            # Default windows: 30min, 1hr, 3hr
            windows = [6, 12, 36]
        
        print(f"\nCreating rolling features with windows: {windows}")
        
        if df is None:
            df = self.data.copy()
        
        for window in windows:
            # Rolling mean
            df[f'rolling_mean_{window}'] = df[self.target_column].rolling(
                window=window, min_periods=1
            ).mean()
            
            # Rolling standard deviation
            df[f'rolling_std_{window}'] = df[self.target_column].rolling(
                window=window, min_periods=1
            ).std()
            
            # Rolling max
            df[f'rolling_max_{window}'] = df[self.target_column].rolling(
                window=window, min_periods=1
            ).max()
            
            # Rolling min
            df[f'rolling_min_{window}'] = df[self.target_column].rolling(
                window=window, min_periods=1
            ).min()
        
        print(f"Created {len(windows) * 4} rolling features")
        
        return df
    
    def create_time_features(self, df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Create time-based features from timestamp
        
        Args:
            df: DataFrame to add features to (if None, uses self.data)
            
        Returns:
            DataFrame with time features added
        """
        print("\nCreating time-based features...")
        
        if df is None:
            df = self.data.copy()
        
        # Extract time components
        df['hour'] = df['Time'].dt.hour
        df['minute'] = df['Time'].dt.minute
        df['day_of_week'] = df['Time'].dt.dayofweek  # 0=Monday, 6=Sunday
        df['day_of_month'] = df['Time'].dt.day
        df['month'] = df['Time'].dt.month
        df['quarter'] = df['Time'].dt.quarter
        df['day_of_year'] = df['Time'].dt.dayofyear
        
        # Binary features
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)
        df['is_peak_hour'] = ((df['hour'] >= 17) & (df['hour'] <= 21)).astype(int)
        
        # Cyclical encoding for hour and month (captures circular nature)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        print("Created 16 time-based features")
        
        return df
    
    def create_interaction_features(self, df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Create interaction features between weather and time
        
        Args:
            df: DataFrame to add features to (if None, uses self.data)
            
        Returns:
            DataFrame with interaction features
        """
        print("\nCreating interaction features...")
        
        if df is None:
            df = self.data.copy()
        
        # Temperature-hour interaction
        if 'Temperature' in df.columns and 'hour' in df.columns:
            df['temp_hour_interaction'] = df['Temperature'] * df['hour']
        
        # Wind-hour interaction
        if 'Wind_speed' in df.columns and 'hour' in df.columns:
            df['wind_hour_interaction'] = df['Wind_speed'] * df['hour']
        
        # Humidity-temperature interaction
        if 'Humidity' in df.columns and 'Temperature' in df.columns:
            df['humidity_temp_interaction'] = df['Humidity'] * df['Temperature']
        
        # Production ratio (if generation data available)
        if 'PV_production' in df.columns and 'Wind_production' in df.columns:
            df['total_renewable_production'] = df['PV_production'] + df['Wind_production']
            df['pv_wind_ratio'] = np.where(
                df['Wind_production'] > 0,
                df['PV_production'] / (df['Wind_production'] + 1),  # +1 to avoid division by zero
                0
            )
        
        print("Created interaction features")
        
        return df
    
    def engineer_features(self) -> pd.DataFrame:
        """
        Execute complete feature engineering pipeline
        
        Returns:
            DataFrame with all engineered features
        """
        print("="*60)
        print("STARTING FEATURE ENGINEERING")
        print("="*60)
        
        # Start with original data and build features sequentially
        df = self.data.copy()
        
        # Create time features first (needed for interactions)
        df = self.create_time_features(df)
        
        # Create lag features
        df = self.create_lag_features(df)
        
        # Create rolling features
        df = self.create_rolling_features(df)
        
        # Create interaction features
        df = self.create_interaction_features(df)
        
        self.engineered_data = df
        
        # Drop rows with NaN values introduced by lagging
        rows_before = len(self.engineered_data)
        self.engineered_data = self.engineered_data.dropna()
        rows_after = len(self.engineered_data)
        
        print(f"\nDropped {rows_before - rows_after} rows due to NaN from lagging")
        
        print("\n" + "="*60)
        print("FEATURE ENGINEERING COMPLETE")
        print("="*60)
        print(f"Total features: {len(self.engineered_data.columns)}")
        print(f"Final dataset size: {len(self.engineered_data)} rows")
        
        return self.engineered_data
    
    def get_feature_list(self, exclude_cols: List[str] = None) -> List[str]:
        """
        Get list of feature columns (excluding target, time, and specified columns)
        
        Args:
            exclude_cols: Additional columns to exclude
            
        Returns:
            List of feature column names
        """
        if self.engineered_data is None:
            raise ValueError("No engineered features available. Run engineer_features() first.")
        
        if exclude_cols is None:
            exclude_cols = []
        
        # Default columns to exclude
        default_exclude = ['Time', self.target_column, 'Unnamed: 0']
        exclude_cols.extend(default_exclude)
        
        features = [col for col in self.engineered_data.columns if col not in exclude_cols]
        
        return features
    
    def get_feature_summary(self) -> pd.DataFrame:
        """
        Get summary of created features by category
        
        Returns:
            DataFrame with feature categories and counts
        """
        if self.engineered_data is None:
            raise ValueError("No engineered features available. Run engineer_features() first.")
        
        features = self.get_feature_list()
        
        categories = {
            'Lag Features': [f for f in features if 'lag' in f],
            'Rolling Features': [f for f in features if 'rolling' in f],
            'Time Features': [f for f in features if any(x in f for x in ['hour', 'minute', 'day', 'month', 'quarter', 'weekend', 'night', 'peak'])],
            'Weather Features': [f for f in features if any(x in f for x in ['Temperature', 'Humidity', 'Wind', 'DHI', 'DNI', 'GHI'])],
            'Production Features': [f for f in features if any(x in f for x in ['PV_', 'Wind_', 'production', 'ratio'])],
            'Interaction Features': [f for f in features if 'interaction' in f or 'ratio' in f],
            'Other Features': []
        }
        
        # Find features not categorized
        all_categorized = []
        for cat_features in categories.values():
            all_categorized.extend(cat_features)
        
        categories['Other Features'] = [f for f in features if f not in all_categorized]
        
        summary = pd.DataFrame([
            {'Category': cat, 'Count': len(feats), 'Features': ', '.join(feats[:5]) + ('...' if len(feats) > 5 else '')}
            for cat, feats in categories.items()
            if len(feats) > 0
        ])
        
        return summary


if __name__ == "__main__":
    # Test feature engineering
    from preprocessing import DataPreprocessor
    
    preprocessor = DataPreprocessor('../Database.csv')
    clean_data = preprocessor.preprocess()
    
    engineer = FeatureEngineer(clean_data)
    engineered_data = engineer.engineer_features()
    
    print("\nFeature Summary:")
    print(engineer.get_feature_summary())
    
    print("\nSample of engineered data:")
    print(engineered_data.head())
