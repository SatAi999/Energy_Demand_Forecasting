"""
Data Preprocessing Module
Handles data loading, cleaning, and preparation
"""

import pandas as pd
import numpy as np
from typing import Tuple
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    Handles all data preprocessing operations including:
    - Data loading and parsing
    - Missing value handling
    - Outlier removal
    - Data sorting
    """
    
    def __init__(self, filepath: str):
        """
        Initialize the preprocessor with the data file path
        
        Args:
            filepath: Path to the CSV file containing energy demand data
        """
        self.filepath = filepath
        self.data = None
        self.clean_data = None
        
    def load_data(self) -> pd.DataFrame:
        """
        Load data from CSV and parse timestamp column
        
        Returns:
            DataFrame with parsed timestamp
        """
        print("Loading data...")
        self.data = pd.read_csv(self.filepath)
        
        # Parse timestamp column
        self.data['Time'] = pd.to_datetime(self.data['Time'], format='%Y-%m-%d-T%H:%M')
        
        # Sort by time chronologically
        self.data = self.data.sort_values('Time').reset_index(drop=True)
        
        print(f"Data loaded: {len(self.data)} rows, {len(self.data.columns)} columns")
        print(f"Date range: {self.data['Time'].min()} to {self.data['Time'].max()}")
        
        return self.data
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values using forward-fill and rolling mean fallback
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with missing values handled
        """
        print("\nHandling missing values...")
        missing_before = df.isnull().sum().sum()
        print(f"Missing values before: {missing_before}")
        
        # Forward fill first
        df = df.fillna(method='ffill')
        
        # Use rolling mean for remaining NaNs (if any)
        for col in df.select_dtypes(include=[np.number]).columns:
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].rolling(window=12, min_periods=1).mean())
        
        # Final backward fill for any edge cases
        df = df.fillna(method='bfill')
        
        missing_after = df.isnull().sum().sum()
        print(f"Missing values after: {missing_after}")
        
        return df
    
    def remove_outliers(self, df: pd.DataFrame, column: str = 'Electric_demand') -> pd.DataFrame:
        """
        Remove extreme outliers using IQR method
        
        Args:
            df: Input DataFrame
            column: Column to check for outliers (default: Electric_demand)
            
        Returns:
            DataFrame with outliers removed
        """
        print(f"\nRemoving outliers from {column}...")
        rows_before = len(df)
        
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        
        # Define outlier boundaries
        lower_bound = Q1 - 3 * IQR  # Using 3*IQR for less aggressive removal
        upper_bound = Q3 + 3 * IQR
        
        # Remove outliers
        df = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]
        
        rows_after = len(df)
        removed = rows_before - rows_after
        print(f"Removed {removed} outliers ({removed/rows_before*100:.2f}%)")
        print(f"Boundaries: [{lower_bound:.2f}, {upper_bound:.2f}]")
        
        return df.reset_index(drop=True)
    
    def preprocess(self) -> pd.DataFrame:
        """
        Execute full preprocessing pipeline
        
        Returns:
            Cleaned and preprocessed DataFrame
        """
        print("="*60)
        print("STARTING DATA PREPROCESSING")
        print("="*60)
        
        # Load data
        self.load_data()
        
        # Handle missing values
        self.data = self.handle_missing_values(self.data)
        
        # Remove outliers from demand column
        self.data = self.remove_outliers(self.data, 'Electric_demand')
        
        # Store clean data
        self.clean_data = self.data.copy()
        
        print("\n" + "="*60)
        print("PREPROCESSING COMPLETE")
        print("="*60)
        print(f"\nFinal dataset: {len(self.clean_data)} rows")
        print(f"Columns: {list(self.clean_data.columns)}")
        
        return self.clean_data
    
    def get_data_info(self) -> dict:
        """
        Get summary statistics of the preprocessed data
        
        Returns:
            Dictionary with data statistics
        """
        if self.clean_data is None:
            raise ValueError("No preprocessed data available. Run preprocess() first.")
        
        info = {
            'total_rows': len(self.clean_data),
            'total_columns': len(self.clean_data.columns),
            'date_range': (self.clean_data['Time'].min(), self.clean_data['Time'].max()),
            'demand_stats': {
                'mean': self.clean_data['Electric_demand'].mean(),
                'std': self.clean_data['Electric_demand'].std(),
                'min': self.clean_data['Electric_demand'].min(),
                'max': self.clean_data['Electric_demand'].max()
            }
        }
        
        return info


if __name__ == "__main__":
    # Test the preprocessor
    preprocessor = DataPreprocessor('../Database.csv')
    clean_data = preprocessor.preprocess()
    info = preprocessor.get_data_info()
    
    print("\nData Info:")
    for key, value in info.items():
        print(f"{key}: {value}")
