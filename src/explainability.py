"""
Explainability Module using SHAP
Provides model interpretation and feature importance analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from typing import List
import warnings
warnings.filterwarnings('ignore')


class ModelExplainer:
    """
    SHAP-based model explainability for understanding predictions
    """
    
    def __init__(self, model, X_train: pd.DataFrame, X_test: pd.DataFrame):
        """
        Initialize explainer
        
        Args:
            model: Trained model (LightGBM or XGBoost)
            X_train: Training features
            X_test: Test features
        """
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.explainer = None
        self.shap_values = None
        
    def create_explainer(self, sample_size: int = 1000):
        """
        Create SHAP explainer for the model
        
        Args:
            sample_size: Number of samples to use for explainer background
        """
        print("\n" + "="*60)
        print("CREATING SHAP EXPLAINER")
        print("="*60)
        
        # Sample background data for faster computation
        if len(self.X_train) > sample_size:
            background_data = self.X_train.sample(n=sample_size, random_state=42)
        else:
            background_data = self.X_train
        
        print(f"Using {len(background_data)} samples as background data")
        
        # Create TreeExplainer for tree-based models
        self.explainer = shap.TreeExplainer(self.model)
        
        print("SHAP explainer created successfully!")
        
        return self.explainer
    
    def calculate_shap_values(self, data: pd.DataFrame = None, max_samples: int = 2000):
        """
        Calculate SHAP values for given data
        
        Args:
            data: Data to explain (default: X_test)
            max_samples: Maximum samples to process
            
        Returns:
            SHAP values
        """
        if data is None:
            data = self.X_test
        
        if self.explainer is None:
            self.create_explainer()
        
        print(f"\nCalculating SHAP values for {min(len(data), max_samples)} samples...")
        
        # Limit samples for computational efficiency
        if len(data) > max_samples:
            data = data.sample(n=max_samples, random_state=42)
        
        self.shap_values = self.explainer.shap_values(data)
        
        print("SHAP values calculated successfully!")
        
        return self.shap_values
    
    def plot_feature_importance(self, top_n: int = 20, save_path: str = None):
        """
        Plot global feature importance using SHAP
        
        Args:
            top_n: Number of top features to display
            save_path: Optional path to save figure
        """
        if self.shap_values is None:
            self.calculate_shap_values()
        
        print(f"\nGenerating feature importance plot (top {top_n} features)...")
        
        # Create figure
        plt.figure(figsize=(12, 8))
        
        # Use appropriate data based on what was used for SHAP calculation
        data = self.X_test
        if len(data) > len(self.shap_values):
            data = data.iloc[:len(self.shap_values)]
        
        shap.summary_plot(
            self.shap_values, 
            data,
            max_display=top_n,
            show=False,
            plot_size=(12, 8)
        )
        
        plt.title('SHAP Feature Importance Summary', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Feature importance plot saved to: {save_path}")
        
        return plt.gcf()
    
    def plot_feature_importance_bar(self, top_n: int = 20, save_path: str = None):
        """
        Plot feature importance as bar chart
        
        Args:
            top_n: Number of top features to display
            save_path: Optional path to save figure
        """
        if self.shap_values is None:
            self.calculate_shap_values()
        
        print(f"\nGenerating bar plot for top {top_n} features...")
        
        # Calculate mean absolute SHAP values for each feature
        data = self.X_test
        if len(data) > len(self.shap_values):
            data = data.iloc[:len(self.shap_values)]
        
        shap_importance = pd.DataFrame({
            'feature': data.columns,
            'importance': np.abs(self.shap_values).mean(axis=0)
        }).sort_values('importance', ascending=False).head(top_n)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(shap_importance)))
        bars = ax.barh(range(len(shap_importance)), shap_importance['importance'], color=colors)
        
        ax.set_yticks(range(len(shap_importance)))
        ax.set_yticklabels(shap_importance['feature'])
        ax.set_xlabel('Mean |SHAP Value| (Average Impact on Model Output)', fontsize=11)
        ax.set_title(f'Top {top_n} Features by SHAP Importance', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for i, (bar, value) in enumerate(zip(bars, shap_importance['importance'])):
            ax.text(value, i, f' {value:.3f}', va='center', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Bar plot saved to: {save_path}")
        
        return fig
    
    def plot_dependence(self, feature: str, interaction_feature: str = None, save_path: str = None):
        """
        Plot SHAP dependence plot for a specific feature
        
        Args:
            feature: Feature name to plot
            interaction_feature: Optional feature for interaction coloring
            save_path: Optional path to save figure
        """
        if self.shap_values is None:
            self.calculate_shap_values()
        
        print(f"\nGenerating dependence plot for '{feature}'...")
        
        data = self.X_test
        if len(data) > len(self.shap_values):
            data = data.iloc[:len(self.shap_values)]
        
        plt.figure(figsize=(10, 6))
        
        shap.dependence_plot(
            feature,
            self.shap_values,
            data,
            interaction_index=interaction_feature,
            show=False
        )
        
        plt.title(f'SHAP Dependence Plot: {feature}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Dependence plot saved to: {save_path}")
        
        return plt.gcf()
    
    def explain_prediction(self, sample_idx: int = 0):
        """
        Explain a single prediction using SHAP waterfall plot
        
        Args:
            sample_idx: Index of sample to explain
        """
        if self.shap_values is None:
            self.calculate_shap_values()
        
        data = self.X_test
        if len(data) > len(self.shap_values):
            data = data.iloc[:len(self.shap_values)]
        
        print(f"\nExplaining prediction for sample {sample_idx}...")
        
        # Create explanation object
        explanation = shap.Explanation(
            values=self.shap_values[sample_idx],
            base_values=self.explainer.expected_value,
            data=data.iloc[sample_idx].values,
            feature_names=data.columns.tolist()
        )
        
        # Create waterfall plot
        plt.figure(figsize=(10, 8))
        shap.waterfall_plot(explanation, show=False)
        plt.title(f'SHAP Explanation for Sample {sample_idx}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        return plt.gcf()
    
    def get_top_features(self, top_n: int = 10) -> pd.DataFrame:
        """
        Get top N most important features based on SHAP values
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature names and importance scores
        """
        if self.shap_values is None:
            self.calculate_shap_values()
        
        data = self.X_test
        if len(data) > len(self.shap_values):
            data = data.iloc[:len(self.shap_values)]
        
        # Calculate mean absolute SHAP values
        importance_df = pd.DataFrame({
            'feature': data.columns,
            'mean_shap_value': np.abs(self.shap_values).mean(axis=0)
        }).sort_values('mean_shap_value', ascending=False)
        
        return importance_df.head(top_n)
    
    def analyze_lag_features(self) -> dict:
        """
        Analyze why lag features dominate predictions
        
        Returns:
            Dictionary with lag feature analysis
        """
        if self.shap_values is None:
            self.calculate_shap_values()
        
        print("\n" + "="*60)
        print("LAG FEATURE ANALYSIS")
        print("="*60)
        
        data = self.X_test
        if len(data) > len(self.shap_values):
            data = data.iloc[:len(self.shap_values)]
        
        # Get all lag features
        lag_features = [col for col in data.columns if 'lag' in col]
        other_features = [col for col in data.columns if 'lag' not in col]
        
        # Calculate importance
        all_importance = np.abs(self.shap_values).mean(axis=0)
        feature_importance = dict(zip(data.columns, all_importance))
        
        lag_importance = sum([feature_importance[f] for f in lag_features])
        other_importance = sum([feature_importance[f] for f in other_features])
        total_importance = lag_importance + other_importance
        
        lag_percentage = (lag_importance / total_importance) * 100
        
        # Top lag features
        lag_feature_importance = {f: feature_importance[f] for f in lag_features}
        top_lags = sorted(lag_feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
        
        print(f"\nLag Features Contribution: {lag_percentage:.1f}%")
        print(f"Other Features Contribution: {100-lag_percentage:.1f}%")
        
        print("\nTop 5 Lag Features:")
        for i, (feature, importance) in enumerate(top_lags, 1):
            print(f"  {i}. {feature}: {importance:.4f}")
        
        print("\nWhy Lag Features Dominate:")
        print("  ✓ Energy demand is highly autocorrelated")
        print("  ✓ Recent past values are strong predictors of near-term future")
        print("  ✓ Captures temporal patterns and inertia in energy systems")
        print("  ✓ More direct signal than derived features")
        
        analysis = {
            'lag_contribution_percentage': lag_percentage,
            'top_lag_features': top_lags,
            'num_lag_features': len(lag_features),
            'num_other_features': len(other_features)
        }
        
        return analysis
    
    def generate_explainability_report(self, save_dir: str = None):
        """
        Generate comprehensive explainability report
        
        Args:
            save_dir: Optional directory to save plots
        """
        print("\n" + "="*60)
        print("GENERATING EXPLAINABILITY REPORT")
        print("="*60)
        
        # Calculate SHAP values
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # Generate plots
        if save_dir:
            import os
            os.makedirs(save_dir, exist_ok=True)
            
            self.plot_feature_importance(save_path=f"{save_dir}/shap_summary.png")
            self.plot_feature_importance_bar(save_path=f"{save_dir}/shap_bar.png")
        else:
            self.plot_feature_importance()
            self.plot_feature_importance_bar()
        
        # Analyze lag features
        lag_analysis = self.analyze_lag_features()
        
        # Get top features
        top_features = self.get_top_features(top_n=15)
        print("\nTop 15 Most Important Features:")
        print(top_features.to_string(index=False))
        
        return {
            'top_features': top_features,
            'lag_analysis': lag_analysis
        }


if __name__ == "__main__":
    print("Explainability module loaded successfully")
