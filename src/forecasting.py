"""
Forecasting Module
Generates short-term (1-hour and 3-hour) demand forecasts using recursive prediction
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class DemandForecaster:
    """
    Short-term renewable energy demand forecasting using recursive prediction strategy
    """
    
    def __init__(self, model, feature_engineer, last_known_data: pd.DataFrame, feature_cols: list = None):
        """
        Initialize forecaster
        
        Args:
            model: Trained prediction model
            feature_engineer: FeatureEngineer instance with feature creation methods
            last_known_data: Recent historical data for feature generation
            feature_cols: List of feature column names used in training
        """
        self.model = model
        self.feature_engineer = feature_engineer
        self.last_known_data = last_known_data.copy()
        self.feature_cols = feature_cols
        
    def create_forecast_features(self, timestamp: pd.Timestamp, 
                                 recent_demands: list) -> pd.DataFrame:
        """
        Create features for a single forecast timestep with updated lag features
        
        Args:
            timestamp: Timestamp for prediction
            recent_demands: List of recent demand values (most recent first)
            
        Returns:
            DataFrame with features for prediction (matching training feature set)
        """
        # Get last known row as template
        if not self.last_known_data.empty:
            latest_data = self.last_known_data.iloc[-1].copy()
            features_dict = {}
            
            # Update lag features from recent_demands
            if len(recent_demands) >= 1:
                features_dict['demand_lag_1'] = recent_demands[-1]
            if len(recent_demands) >= 3:
                features_dict['demand_lag_3'] = recent_demands[-3]
            if len(recent_demands) >= 6:
                features_dict['demand_lag_6'] = recent_demands[-6]
            if len(recent_demands) >= 12:
                features_dict['demand_lag_12'] = recent_demands[-12]
            if len(recent_demands) >= 24:
                features_dict['demand_lag_24'] = recent_demands[-24]
            if len(recent_demands) >= 48:
                features_dict['demand_lag_48'] = recent_demands[-48]
            if len(recent_demands) >= 288:
                features_dict['demand_lag_288'] = recent_demands[-288]
            
            # Update rolling features from recent_demands
            if len(recent_demands) >= 6:
                recent_6 = recent_demands[-6:]
                features_dict['rolling_mean_6'] = np.mean(recent_6)
                features_dict['rolling_std_6'] = np.std(recent_6)
                features_dict['rolling_max_6'] = np.max(recent_6)
                features_dict['rolling_min_6'] = np.min(recent_6)
            
            if len(recent_demands) >= 12:
                recent_12 = recent_demands[-12:]
                features_dict['rolling_mean_12'] = np.mean(recent_12)
                features_dict['rolling_std_12'] = np.std(recent_12)
                features_dict['rolling_max_12'] = np.max(recent_12)
                features_dict['rolling_min_12'] = np.min(recent_12)
            
            if len(recent_demands) >= 36:
                recent_36 = recent_demands[-36:]
                features_dict['rolling_mean_36'] = np.mean(recent_36)
                features_dict['rolling_std_36'] = np.std(recent_36)
                features_dict['rolling_max_36'] = np.max(recent_36)
                features_dict['rolling_min_36'] = np.min(recent_36)
            
            # Copy other features (weather, time, etc.) from template
            if self.feature_cols:
                for col in self.feature_cols:
                    if col not in features_dict:  # Only add if not already set
                        if col in latest_data.index:
                            features_dict[col] = latest_data[col]
                        else:
                            features_dict[col] = 0
            
            return pd.DataFrame([features_dict])[self.feature_cols]  # Ensure column order
        else:
            if self.feature_cols:
                return pd.DataFrame(columns=self.feature_cols)
            else:
                return pd.DataFrame()
    
    def forecast_recursive(self, horizon: int, start_time: pd.Timestamp = None) -> Dict:
        """
        Generate recursive forecast for given horizon
        
        Args:
            horizon: Number of 5-minute intervals to forecast
            start_time: Starting timestamp for forecast (default: last known time + 5min)
            
        Returns:
            Dictionary with forecast results
        """
        if start_time is None:
            start_time = self.last_known_data['Time'].iloc[-1] + pd.Timedelta(minutes=5)
        
        print(f"\nGenerating {horizon}-step forecast ({horizon*5} minutes)...")
        print(f"Starting from: {start_time}")
        
        # Initialize with recent historical demands
        recent_demands = self.last_known_data['Electric_demand'].tolist()[-288:]  # Last 24 hours
        
        timestamps = []
        predictions = []
        
        # Recursive prediction
        for step in range(horizon):
            current_time = start_time + pd.Timedelta(minutes=5*step)
            timestamps.append(current_time)
            
            # Create features for this timestep
            X = self.create_forecast_features(current_time, recent_demands)
            
            # Make prediction
            pred = self.model.predict(X)[0]
            predictions.append(pred)
            
            # Update recent_demands for next iteration (add new, keep last 288)
            recent_demands.append(pred)
            if len(recent_demands) > 288:
                recent_demands = recent_demands[-288:]
        
        forecast_df = pd.DataFrame({
            'Time': timestamps,
            'Predicted_Demand': predictions
        })
        
        print(f"Forecast complete: {len(predictions)} predictions generated")
        print(f"Forecast range: {forecast_df['Predicted_Demand'].min():.2f} - {forecast_df['Predicted_Demand'].max():.2f} kW")
        
        return {
            'forecast': forecast_df,
            'start_time': start_time,
            'horizon': horizon,
            'duration_minutes': horizon * 5
        }
    
    def forecast_1hour(self) -> Dict:
        """
        Generate 1-hour ahead forecast (12 steps of 5 minutes)
        
        Returns:
            Dictionary with forecast results
        """
        return self.forecast_recursive(horizon=12)
    
    def forecast_3hour(self) -> Dict:
        """
        Generate 3-hour ahead forecast (36 steps of 5 minutes)
        
        Returns:
            Dictionary with forecast results
        """
        return self.forecast_recursive(horizon=36)
    
    def plot_forecast(self, forecast_result: Dict, include_history: bool = True,
                     history_hours: int = 6, save_path: str = None):
        """
        Visualize forecast with historical context
        
        Args:
            forecast_result: Result dictionary from forecast_recursive()
            include_history: Whether to show historical data
            history_hours: Hours of historical data to show
            save_path: Optional path to save figure
        """
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Plot historical data if requested
        if include_history and not self.last_known_data.empty:
            history_cutoff = forecast_result['start_time'] - pd.Timedelta(hours=history_hours)
            history_data = self.last_known_data[self.last_known_data['Time'] >= history_cutoff]
            
            ax.plot(history_data['Time'], history_data['Electric_demand'],
                   label='Historical Demand', linewidth=2, color='#2E86AB', alpha=0.8)
        
        # Plot forecast
        forecast_df = forecast_result['forecast']
        ax.plot(forecast_df['Time'], forecast_df['Predicted_Demand'],
               label='Forecasted Demand', linewidth=2, color='#E63946', 
               linestyle='--', marker='o', markersize=4)
        
        # Add vertical line at forecast start
        ax.axvline(x=forecast_result['start_time'], color='green', 
                  linestyle=':', linewidth=2, label='Forecast Start')
        
        # Formatting
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Electric Demand (kW)', fontsize=12)
        ax.set_title(f'Renewable Energy Demand Forecast ({forecast_result["duration_minutes"]} minutes ahead)', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        # Rotate x-axis labels
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Forecast plot saved to: {save_path}")
        
        return fig
    
    def compare_forecasts(self, forecast_1h: Dict, forecast_3h: Dict, save_path: str = None):
        """
        Compare 1-hour and 3-hour forecasts side by side
        
        Args:
            forecast_1h: 1-hour forecast result
            forecast_3h: 3-hour forecast result
            save_path: Optional path to save figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # 1-hour forecast
        ax1 = axes[0]
        history_cutoff_1h = forecast_1h['start_time'] - pd.Timedelta(hours=3)
        history_1h = self.last_known_data[self.last_known_data['Time'] >= history_cutoff_1h]
        
        ax1.plot(history_1h['Time'], history_1h['Electric_demand'],
                label='Historical', linewidth=2, color='#2E86AB', alpha=0.8)
        ax1.plot(forecast_1h['forecast']['Time'], forecast_1h['forecast']['Predicted_Demand'],
                label='Forecast', linewidth=2, color='#E63946', linestyle='--', marker='o', markersize=3)
        ax1.axvline(x=forecast_1h['start_time'], color='green', linestyle=':', linewidth=2)
        ax1.set_xlabel('Time', fontsize=11)
        ax1.set_ylabel('Demand (kW)', fontsize=11)
        ax1.set_title('1-Hour Forecast', fontsize=13, fontweight='bold')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # 3-hour forecast
        ax2 = axes[1]
        history_cutoff_3h = forecast_3h['start_time'] - pd.Timedelta(hours=3)
        history_3h = self.last_known_data[self.last_known_data['Time'] >= history_cutoff_3h]
        
        ax2.plot(history_3h['Time'], history_3h['Electric_demand'],
                label='Historical', linewidth=2, color='#2E86AB', alpha=0.8)
        ax2.plot(forecast_3h['forecast']['Time'], forecast_3h['forecast']['Predicted_Demand'],
                label='Forecast', linewidth=2, color='#E63946', linestyle='--', marker='o', markersize=3)
        ax2.axvline(x=forecast_3h['start_time'], color='green', linestyle=':', linewidth=2)
        ax2.set_xlabel('Time', fontsize=11)
        ax2.set_ylabel('Demand (kW)', fontsize=11)
        ax2.set_title('3-Hour Forecast', fontsize=13, fontweight='bold')
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparison plot saved to: {save_path}")
        
        return fig


if __name__ == "__main__":
    print("Forecasting module loaded successfully")
