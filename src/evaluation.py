"""
Evaluation Module
Comprehensive model evaluation with metrics and visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


class ModelEvaluator:
    """
    Comprehensive model evaluation including:
    - Performance metrics (RMSE, MAE, MAPE, R²)
    - Visualization plots (actual vs predicted, residuals)
    - Error analysis
    """
    
    def __init__(self, y_true: pd.Series, y_pred: np.ndarray, model_name: str = 'Model'):
        """
        Initialize evaluator
        
        Args:
            y_true: True target values
            y_pred: Predicted values
            model_name: Name of the model for display
        """
        self.y_true = y_true
        self.y_pred = y_pred
        self.model_name = model_name
        self.metrics = None
        
    def calculate_metrics(self) -> Dict:
        """
        Calculate comprehensive performance metrics
        
        Returns:
            Dictionary with all metrics
        """
        # Basic metrics
        rmse = np.sqrt(mean_squared_error(self.y_true, self.y_pred))
        mae = mean_absolute_error(self.y_true, self.y_pred)
        mape = np.mean(np.abs((self.y_true - self.y_pred) / self.y_true)) * 100
        r2 = r2_score(self.y_true, self.y_pred)
        
        # Additional metrics
        residuals = self.y_true - self.y_pred
        mean_residual = np.mean(residuals)
        std_residual = np.std(residuals)
        max_error = np.max(np.abs(residuals))
        
        # Percentage metrics
        accuracy_95 = np.percentile(np.abs(residuals / self.y_true * 100), 95)
        
        self.metrics = {
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'R²': r2,
            'Mean Residual': mean_residual,
            'Std Residual': std_residual,
            'Max Error': max_error,
            '95% Accuracy': accuracy_95
        }
        
        return self.metrics
    
    def print_metrics(self):
        """
        Print formatted metrics report
        """
        if self.metrics is None:
            self.calculate_metrics()
        
        print("\n" + "="*60)
        print(f"{self.model_name} - PERFORMANCE METRICS")
        print("="*60)
        print(f"\nCore Metrics:")
        print(f"  RMSE:                {self.metrics['RMSE']:>12.2f}")
        print(f"  MAE:                 {self.metrics['MAE']:>12.2f}")
        print(f"  MAPE:                {self.metrics['MAPE']:>11.2f}%")
        print(f"  R² Score:            {self.metrics['R²']:>12.4f}")
        
        print(f"\nError Statistics:")
        print(f"  Mean Residual:       {self.metrics['Mean Residual']:>12.2f}")
        print(f"  Std Residual:        {self.metrics['Std Residual']:>12.2f}")
        print(f"  Max Error:           {self.metrics['Max Error']:>12.2f}")
        print(f"  95% Accuracy:        {self.metrics['95% Accuracy']:>11.2f}%")
        print("="*60)
    
    def plot_actual_vs_predicted(self, save_path: str = None, sample_size: int = 2000):
        """
        Plot actual vs predicted values
        
        Args:
            save_path: Optional path to save figure
            sample_size: Number of points to plot (for readability)
        """
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Sample data if too large
        if len(self.y_true) > sample_size:
            indices = np.random.choice(len(self.y_true), sample_size, replace=False)
            indices = np.sort(indices)
            y_true_plot = self.y_true.iloc[indices]
            y_pred_plot = self.y_pred[indices]
        else:
            y_true_plot = self.y_true
            y_pred_plot = self.y_pred
            indices = range(len(self.y_true))
        
        # Time series plot
        axes[0].plot(indices, y_true_plot, label='Actual', alpha=0.7, linewidth=1.5, color='#2E86AB')
        axes[0].plot(indices, y_pred_plot, label='Predicted', alpha=0.7, linewidth=1.5, color='#A23B72')
        axes[0].set_xlabel('Time Index', fontsize=12)
        axes[0].set_ylabel('Electric Demand (kW)', fontsize=12)
        axes[0].set_title(f'{self.model_name}: Actual vs Predicted Demand Over Time', fontsize=14, fontweight='bold')
        axes[0].legend(loc='best', fontsize=11)
        axes[0].grid(True, alpha=0.3)
        
        # Scatter plot
        axes[1].scatter(self.y_true, self.y_pred, alpha=0.3, s=10, color='#2E86AB')
        
        # Perfect prediction line
        min_val = min(self.y_true.min(), self.y_pred.min())
        max_val = max(self.y_true.max(), self.y_pred.max())
        axes[1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        axes[1].set_xlabel('Actual Demand (kW)', fontsize=12)
        axes[1].set_ylabel('Predicted Demand (kW)', fontsize=12)
        axes[1].set_title(f'{self.model_name}: Prediction Scatter Plot (R²={self.metrics["R²"]:.4f})', 
                         fontsize=14, fontweight='bold')
        axes[1].legend(loc='best', fontsize=11)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {save_path}")
        
        return fig
    
    def plot_residuals(self, save_path: str = None):
        """
        Plot residual analysis
        
        Args:
            save_path: Optional path to save figure
        """
        residuals = self.y_true - self.y_pred
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Residuals over time
        axes[0, 0].scatter(range(len(residuals)), residuals, alpha=0.3, s=5, color='#2E86AB')
        axes[0, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0, 0].set_xlabel('Time Index', fontsize=11)
        axes[0, 0].set_ylabel('Residuals (kW)', fontsize=11)
        axes[0, 0].set_title('Residuals Over Time', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Residuals distribution
        axes[0, 1].hist(residuals, bins=50, edgecolor='black', alpha=0.7, color='#A23B72')
        axes[0, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[0, 1].set_xlabel('Residuals (kW)', fontsize=11)
        axes[0, 1].set_ylabel('Frequency', fontsize=11)
        axes[0, 1].set_title(f'Residuals Distribution (μ={np.mean(residuals):.2f}, σ={np.std(residuals):.2f})', 
                            fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot (Normality Check)', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Residuals vs Predicted
        axes[1, 1].scatter(self.y_pred, residuals, alpha=0.3, s=5, color='#2E86AB')
        axes[1, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[1, 1].set_xlabel('Predicted Demand (kW)', fontsize=11)
        axes[1, 1].set_ylabel('Residuals (kW)', fontsize=11)
        axes[1, 1].set_title('Residuals vs Predicted Values', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Residual plot saved to: {save_path}")
        
        return fig
    
    def plot_error_by_hour(self, timestamps: pd.Series = None, save_path: str = None):
        """
        Analyze prediction error by hour of day
        
        Args:
            timestamps: Optional timestamp series for temporal analysis
            save_path: Optional path to save figure
        """
        if timestamps is None:
            print("Timestamps not provided, skipping hourly error analysis")
            return None
        
        residuals = self.y_true - self.y_pred
        
        # Create DataFrame for analysis
        df = pd.DataFrame({
            'hour': timestamps.dt.hour,
            'error': np.abs(residuals),
            'relative_error': np.abs(residuals / self.y_true * 100)
        })
        
        # Group by hour
        hourly_stats = df.groupby('hour').agg({
            'error': ['mean', 'std'],
            'relative_error': ['mean', 'std']
        }).reset_index()
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Absolute error by hour
        axes[0].bar(hourly_stats['hour'], hourly_stats['error']['mean'], 
                   yerr=hourly_stats['error']['std'], alpha=0.7, color='#2E86AB',
                   capsize=5, edgecolor='black')
        axes[0].set_xlabel('Hour of Day', fontsize=12)
        axes[0].set_ylabel('Mean Absolute Error (kW)', fontsize=12)
        axes[0].set_title('Prediction Error by Hour of Day', fontsize=13, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='y')
        axes[0].set_xticks(range(0, 24, 2))
        
        # Relative error by hour
        axes[1].bar(hourly_stats['hour'], hourly_stats['relative_error']['mean'],
                   yerr=hourly_stats['relative_error']['std'], alpha=0.7, color='#A23B72',
                   capsize=5, edgecolor='black')
        axes[1].set_xlabel('Hour of Day', fontsize=12)
        axes[1].set_ylabel('Mean Relative Error (%)', fontsize=12)
        axes[1].set_title('Relative Prediction Error by Hour of Day', fontsize=13, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        axes[1].set_xticks(range(0, 24, 2))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Hourly error plot saved to: {save_path}")
        
        return fig
    
    def generate_report(self, save_dir: str = None) -> Dict:
        """
        Generate comprehensive evaluation report
        
        Args:
            save_dir: Optional directory to save plots
            
        Returns:
            Dictionary with all evaluation results
        """
        print("\n" + "="*60)
        print("GENERATING EVALUATION REPORT")
        print("="*60)
        
        # Calculate metrics
        self.calculate_metrics()
        self.print_metrics()
        
        # Generate plots
        if save_dir:
            import os
            os.makedirs(save_dir, exist_ok=True)
            
            self.plot_actual_vs_predicted(f"{save_dir}/actual_vs_predicted.png")
            self.plot_residuals(f"{save_dir}/residual_analysis.png")
        else:
            self.plot_actual_vs_predicted()
            self.plot_residuals()
        
        return self.metrics


if __name__ == "__main__":
    print("Evaluation module loaded successfully")
