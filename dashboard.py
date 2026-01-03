"""
Streamlit Dashboard for Renewable Energy Demand Forecasting
Interactive web interface for model visualization and forecasting
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import joblib
import os
import sys

# Page configuration
st.set_page_config(
    page_title="Energy Demand Forecasting Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 42px;
        font-weight: bold;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 10px;
    }
    .sub-header {
        font-size: 18px;
        color: #666;
        text-align: center;
        margin-bottom: 30px;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #2E86AB;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
        font-size: 16px;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load all necessary data and artifacts"""
    try:
        # Load predictions
        predictions = pd.read_csv('outputs/predictions.csv')
        predictions['Time'] = pd.to_datetime(predictions['Time'])
        
        # Load forecasts
        forecast_1h = pd.read_csv('outputs/forecast_1hour.csv')
        forecast_1h['Time'] = pd.to_datetime(forecast_1h['Time'])
        
        forecast_3h = pd.read_csv('outputs/forecast_3hour.csv')
        forecast_3h['Time'] = pd.to_datetime(forecast_3h['Time'])
        
        # Load model comparison
        model_comparison = pd.read_csv('outputs/model_comparison.csv')
        
        # Load top features
        top_features = pd.read_csv('outputs/top_features.csv')
        
        # Load raw data for overview
        raw_data = pd.read_csv('Database.csv')
        raw_data['Time'] = pd.to_datetime(raw_data['Time'], format='%Y-%m-%d-T%H:%M')
        
        return {
            'predictions': predictions,
            'forecast_1h': forecast_1h,
            'forecast_3h': forecast_3h,
            'model_comparison': model_comparison,
            'top_features': top_features,
            'raw_data': raw_data
        }
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        st.info("Please run train.py first to generate the necessary outputs.")
        return None


def main():
    """Main dashboard function"""
    
    # Header
    st.markdown('<div class="main-header">⚡ Renewable Energy Demand Forecasting</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Short-Term Demand Prediction System</div>', unsafe_allow_html=True)
    
    # Load data
    data = load_data()
    
    if data is None:
        st.stop()
    
    # Sidebar
    st.sidebar.title("📊 Dashboard Controls")
    st.sidebar.markdown("---")
    
    # Navigation
    page = st.sidebar.radio(
        "Navigation",
        ["🏠 Overview", "📈 Model Performance", "🔮 Forecasting", "🔍 Feature Importance", "📊 Data Explorer"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **About this system:**
    
    This dashboard showcases an AI-based renewable energy demand forecasting system using:
    - **LightGBM** & **XGBoost** models
    - **SHAP** explainability
    - **Recursive forecasting** for 1h & 3h ahead predictions
    - 5-minute interval data resolution
    """)
    
    # Main content based on selected page
    if page == "🏠 Overview":
        show_overview(data)
    elif page == "📈 Model Performance":
        show_model_performance(data)
    elif page == "🔮 Forecasting":
        show_forecasting(data)
    elif page == "🔍 Feature Importance":
        show_feature_importance(data)
    elif page == "📊 Data Explorer":
        show_data_explorer(data)


def show_overview(data):
    """Overview page"""
    st.header("📊 System Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    best_model = data['model_comparison'].iloc[2]  # Best model row
    
    with col1:
        st.metric("Model", best_model['Model'], help="Best performing model")
    
    with col2:
        st.metric("RMSE", f"{best_model['RMSE']:.2f}", help="Root Mean Square Error")
    
    with col3:
        st.metric("MAE", f"{best_model['MAE']:.2f}", help="Mean Absolute Error")
    
    with col4:
        st.metric("R² Score", f"{best_model['R²']:.4f}", help="Coefficient of Determination")
    
    st.markdown("---")
    
    # Dataset info
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📁 Dataset Information")
        st.write(f"**Total Records:** {len(data['raw_data']):,}")
        st.write(f"**Date Range:** {data['raw_data']['Time'].min().date()} to {data['raw_data']['Time'].max().date()}")
        st.write(f"**Time Interval:** 5 minutes")
        st.write(f"**Features:** Weather, PV Production, Wind Production")
        
    with col2:
        st.subheader("🎯 Model Comparison")
        comparison_table = data['model_comparison'].copy()
        comparison_table['RMSE'] = comparison_table['RMSE'].apply(lambda x: f"{x:.2f}")
        comparison_table['MAE'] = comparison_table['MAE'].apply(lambda x: f"{x:.2f}")
        comparison_table['MAPE'] = comparison_table['MAPE'].apply(lambda x: f"{x:.2f}%")
        comparison_table['R²'] = comparison_table['R²'].apply(lambda x: f"{x:.4f}")
        st.dataframe(comparison_table, hide_index=True, use_container_width=True)
    
    st.markdown("---")
    
    # Demand trend visualization
    st.subheader("📈 Demand Trend (Last 7 Days)")
    
    # Get last 7 days of data
    last_7_days = data['raw_data'].iloc[-2016:]  # 7 days * 288 intervals
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=last_7_days['Time'],
        y=last_7_days['Electric_demand'],
        mode='lines',
        name='Demand',
        line=dict(color='#2E86AB', width=2)
    ))
    
    fig.update_layout(
        title='Electric Demand - Last 7 Days',
        xaxis_title='Time',
        yaxis_title='Demand (kW)',
        hovermode='x unified',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)


def show_model_performance(data):
    """Model performance page"""
    st.header("📈 Model Performance Analysis")
    
    # Tabs for different visualizations
    tab1, tab2, tab3 = st.tabs(["Actual vs Predicted", "Residual Analysis", "Metrics"])
    
    with tab1:
        st.subheader("Actual vs Predicted Demand")
        
        # Sample size slider
        sample_size = st.slider("Number of points to display", 500, len(data['predictions']), 2000, 100)
        
        # Sample data
        sampled_predictions = data['predictions'].sample(n=min(sample_size, len(data['predictions'])), random_state=42).sort_index()
        
        # Time series plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sampled_predictions['Time'],
            y=sampled_predictions['Actual_Demand'],
            mode='lines',
            name='Actual',
            line=dict(color='#2E86AB', width=2)
        ))
        fig.add_trace(go.Scatter(
            x=sampled_predictions['Time'],
            y=sampled_predictions['Predicted_Demand'],
            mode='lines',
            name='Predicted',
            line=dict(color='#E63946', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title='Time Series: Actual vs Predicted',
            xaxis_title='Time',
            yaxis_title='Demand (kW)',
            hovermode='x unified',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Scatter plot
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=data['predictions']['Actual_Demand'],
            y=data['predictions']['Predicted_Demand'],
            mode='markers',
            marker=dict(color='#2E86AB', size=3, opacity=0.3),
            name='Predictions'
        ))
        
        # Perfect prediction line
        min_val = min(data['predictions']['Actual_Demand'].min(), data['predictions']['Predicted_Demand'].min())
        max_val = max(data['predictions']['Actual_Demand'].max(), data['predictions']['Predicted_Demand'].max())
        fig2.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            line=dict(color='red', width=2, dash='dash'),
            name='Perfect Prediction'
        ))
        
        fig2.update_layout(
            title='Scatter Plot: Actual vs Predicted',
            xaxis_title='Actual Demand (kW)',
            yaxis_title='Predicted Demand (kW)',
            height=400
        )
        
        st.plotly_chart(fig2, use_container_width=True)
    
    with tab2:
        st.subheader("Residual Analysis")
        
        # Calculate residuals
        residuals = data['predictions']['Actual_Demand'] - data['predictions']['Predicted_Demand']
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Residual distribution
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=residuals,
                nbinsx=50,
                marker=dict(color='#2E86AB'),
                name='Residuals'
            ))
            
            fig.update_layout(
                title='Residual Distribution',
                xaxis_title='Residuals (kW)',
                yaxis_title='Frequency',
                height=350
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Residuals over time
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=data['predictions']['Time'],
                y=residuals,
                mode='markers',
                marker=dict(color='#2E86AB', size=2, opacity=0.3),
                name='Residuals'
            ))
            
            fig.add_hline(y=0, line_dash="dash", line_color="red")
            
            fig.update_layout(
                title='Residuals Over Time',
                xaxis_title='Time',
                yaxis_title='Residuals (kW)',
                height=350
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Residual statistics
        st.subheader("Residual Statistics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Mean", f"{residuals.mean():.2f}")
        with col2:
            st.metric("Std Dev", f"{residuals.std():.2f}")
        with col3:
            st.metric("Max Error", f"{residuals.abs().max():.2f}")
        with col4:
            st.metric("95th Percentile", f"{np.percentile(residuals.abs(), 95):.2f}")
    
    with tab3:
        st.subheader("Performance Metrics")
        
        # Display metrics in a nice format
        metrics_df = data['model_comparison'].copy()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Model Comparison")
            st.dataframe(metrics_df, hide_index=True, use_container_width=True)
        
        with col2:
            st.markdown("### Metrics Explanation")
            st.info("""
            **RMSE (Root Mean Square Error):** Lower is better. Penalizes large errors.
            
            **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual.
            
            **MAPE (Mean Absolute Percentage Error):** Average percentage error.
            
            **R² Score:** Proportion of variance explained by the model (closer to 1 is better).
            """)


def show_forecasting(data):
    """Forecasting page"""
    st.header("🔮 Short-Term Demand Forecasting")
    
    # Select forecast horizon
    horizon = st.radio("Select Forecast Horizon", ["1-Hour Forecast", "3-Hour Forecast", "Compare Both"])
    
    st.markdown("---")
    
    if horizon == "1-Hour Forecast":
        st.subheader("📊 1-Hour Ahead Forecast (12 intervals)")
        
        # Historical context
        historical = data['raw_data'].iloc[-72:]  # Last 6 hours
        forecast = data['forecast_1h']
        
        fig = go.Figure()
        
        # Historical
        fig.add_trace(go.Scatter(
            x=historical['Time'],
            y=historical['Electric_demand'],
            mode='lines',
            name='Historical',
            line=dict(color='#2E86AB', width=2)
        ))
        
        # Forecast
        fig.add_trace(go.Scatter(
            x=forecast['Time'],
            y=forecast['Predicted_Demand'],
            mode='lines+markers',
            name='Forecast',
            line=dict(color='#E63946', width=2, dash='dash'),
            marker=dict(size=6)
        ))
        
        # Vertical line at forecast start using add_shape
        forecast_start = forecast['Time'].iloc[0]
        fig.add_shape(
            type="line",
            x0=forecast_start, x1=forecast_start,
            y0=0, y1=1,
            yref="paper",
            line=dict(color="green", width=2, dash="dot")
        )
        fig.add_annotation(
            x=forecast_start,
            y=1.05,
            yref="paper",
            text="Forecast Start",
            showarrow=False,
            font=dict(color="green", size=10)
        )
        
        fig.update_layout(
            title='1-Hour Forecast with Historical Context',
            xaxis_title='Time',
            yaxis_title='Demand (kW)',
            hovermode='x unified',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Forecast statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Min Forecast", f"{forecast['Predicted_Demand'].min():.2f} kW")
        with col2:
            st.metric("Max Forecast", f"{forecast['Predicted_Demand'].max():.2f} kW")
        with col3:
            st.metric("Mean Forecast", f"{forecast['Predicted_Demand'].mean():.2f} kW")
        with col4:
            st.metric("Std Dev", f"{forecast['Predicted_Demand'].std():.2f} kW")
        
        # Show forecast table
        with st.expander("📋 View Forecast Data"):
            st.dataframe(forecast, hide_index=True, use_container_width=True)
    
    elif horizon == "3-Hour Forecast":
        st.subheader("📊 3-Hour Ahead Forecast (36 intervals)")
        
        # Historical context
        historical = data['raw_data'].iloc[-72:]  # Last 6 hours
        forecast = data['forecast_3h']
        
        fig = go.Figure()
        
        # Historical
        fig.add_trace(go.Scatter(
            x=historical['Time'],
            y=historical['Electric_demand'],
            mode='lines',
            name='Historical',
            line=dict(color='#2E86AB', width=2)
        ))
        
        # Forecast
        fig.add_trace(go.Scatter(
            x=forecast['Time'],
            y=forecast['Predicted_Demand'],
            mode='lines+markers',
            name='Forecast',
            line=dict(color='#E63946', width=2, dash='dash'),
            marker=dict(size=4)
        ))
        
        # Vertical line at forecast start using add_shape
        forecast_start = forecast['Time'].iloc[0]
        fig.add_shape(
            type="line",
            x0=forecast_start, x1=forecast_start,
            y0=0, y1=1,
            yref="paper",
            line=dict(color="green", width=2, dash="dot")
        )
        fig.add_annotation(
            x=forecast_start,
            y=1.05,
            yref="paper",
            text="Forecast Start",
            showarrow=False,
            font=dict(color="green", size=10)
        )
        
        fig.update_layout(
            title='3-Hour Forecast with Historical Context',
            xaxis_title='Time',
            yaxis_title='Demand (kW)',
            hovermode='x unified',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Forecast statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Min Forecast", f"{forecast['Predicted_Demand'].min():.2f} kW")
        with col2:
            st.metric("Max Forecast", f"{forecast['Predicted_Demand'].max():.2f} kW")
        with col3:
            st.metric("Mean Forecast", f"{forecast['Predicted_Demand'].mean():.2f} kW")
        with col4:
            st.metric("Std Dev", f"{forecast['Predicted_Demand'].std():.2f} kW")
        
        # Show forecast table
        with st.expander("📋 View Forecast Data"):
            st.dataframe(forecast, hide_index=True, use_container_width=True)
    
    else:  # Compare Both
        st.subheader("📊 Forecast Comparison: 1-Hour vs 3-Hour")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 1-Hour Forecast")
            historical_1h = data['raw_data'].iloc[-72:]
            forecast_1h = data['forecast_1h']
            
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(
                x=historical_1h['Time'],
                y=historical_1h['Electric_demand'],
                mode='lines',
                name='Historical',
                line=dict(color='#2E86AB', width=2)
            ))
            fig1.add_trace(go.Scatter(
                x=forecast_1h['Time'],
                y=forecast_1h['Predicted_Demand'],
                mode='lines+markers',
                name='Forecast',
                line=dict(color='#E63946', width=2, dash='dash'),
                marker=dict(size=5)
            ))
            forecast_start_1h = forecast_1h['Time'].iloc[0]
            fig1.add_shape(
                type="line", x0=forecast_start_1h, x1=forecast_start_1h,
                y0=0, y1=1, yref="paper",
                line=dict(color="green", width=2, dash="dot")
            )
            fig1.update_layout(height=350, xaxis_title='Time', yaxis_title='Demand (kW)')
            
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            st.markdown("#### 3-Hour Forecast")
            historical_3h = data['raw_data'].iloc[-72:]
            forecast_3h = data['forecast_3h']
            
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=historical_3h['Time'],
                y=historical_3h['Electric_demand'],
                mode='lines',
                name='Historical',
                line=dict(color='#2E86AB', width=2)
            ))
            fig2.add_trace(go.Scatter(
                x=forecast_3h['Time'],
                y=forecast_3h['Predicted_Demand'],
                mode='lines+markers',
                name='Forecast',
                line=dict(color='#E63946', width=2, dash='dash'),
                marker=dict(size=4)
            ))
            forecast_start_3h = forecast_3h['Time'].iloc[0]
            fig2.add_shape(
                type="line", x0=forecast_start_3h, x1=forecast_start_3h,
                y0=0, y1=1, yref="paper",
                line=dict(color="green", width=2, dash="dot")
            )
            fig2.update_layout(height=350, xaxis_title='Time', yaxis_title='Demand (kW)')
            
            st.plotly_chart(fig2, use_container_width=True)


def show_feature_importance(data):
    """Feature importance page"""
    st.header("🔍 Feature Importance Analysis (SHAP)")
    
    st.info("""
    **SHAP (SHapley Additive exPlanations)** values show the impact of each feature on model predictions.
    Higher SHAP values indicate greater feature importance.
    """)
    
    # Top features
    st.subheader("📊 Top 20 Most Important Features")
    
    top_features = data['top_features'].head(20)
    
    # Create bar chart
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=top_features['feature'][::-1],
        x=top_features['mean_shap_value'][::-1],
        orientation='h',
        marker=dict(
            color=top_features['mean_shap_value'][::-1],
            colorscale='Viridis'
        )
    ))
    
    fig.update_layout(
        title='Top 20 Features by SHAP Importance',
        xaxis_title='Mean |SHAP Value|',
        yaxis_title='Feature',
        height=600
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Feature categories analysis
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Feature Categories")
        
        # Categorize features
        lag_features = [f for f in top_features['feature'] if 'lag' in f]
        rolling_features = [f for f in top_features['feature'] if 'rolling' in f]
        time_features = [f for f in top_features['feature'] if any(x in f for x in ['hour', 'day', 'month', 'weekend'])]
        
        categories_data = {
            'Category': ['Lag Features', 'Rolling Features', 'Time Features', 'Other Features'],
            'Count': [
                len(lag_features),
                len(rolling_features),
                len(time_features),
                20 - len(lag_features) - len(rolling_features) - len(time_features)
            ]
        }
        
        fig = go.Figure(data=[go.Pie(
            labels=categories_data['Category'],
            values=categories_data['Count'],
            hole=0.3
        )])
        
        fig.update_layout(title='Feature Distribution in Top 20', height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("💡 Key Insights")
        
        st.success("""
        **Why Lag Features Dominate:**
        
        ✓ **High Autocorrelation:** Energy demand exhibits strong temporal patterns
        
        ✓ **Recent History Matters:** Past values are excellent predictors of near-term future
        
        ✓ **System Inertia:** Energy systems have inherent momentum and don't change abruptly
        
        ✓ **Direct Signal:** Lag features provide more direct information than derived features
        """)
    
    # Show full table
    with st.expander("📋 View All Features"):
        st.dataframe(data['top_features'], hide_index=True, use_container_width=True)


def show_data_explorer(data):
    """Data explorer page"""
    st.header("📊 Data Explorer")
    
    # Dataset preview
    st.subheader("📁 Dataset Preview")
    
    # Show sample
    sample_size = st.slider("Number of rows to display", 10, 100, 20)
    st.dataframe(data['raw_data'].head(sample_size), use_container_width=True)
    
    st.markdown("---")
    
    # Statistical summary
    st.subheader("📈 Statistical Summary")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Demand Statistics**")
        st.write(data['raw_data']['Electric_demand'].describe())
    
    with col2:
        st.write("**Temperature Statistics**")
        st.write(data['raw_data']['Temperature'].describe())
    
    st.markdown("---")
    
    # Correlation heatmap
    st.subheader("🔥 Feature Correlations")
    
    # Select numeric columns
    numeric_cols = ['Electric_demand', 'Temperature', 'Humidity', 'Wind_speed', 
                   'PV_production', 'Wind_production', 'DHI', 'DNI', 'GHI']
    
    corr_matrix = data['raw_data'][numeric_cols].corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=corr_matrix.values,
        texttemplate='%{text:.2f}',
        textfont={"size": 10}
    ))
    
    fig.update_layout(
        title='Feature Correlation Heatmap',
        height=600
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Time-based analysis
    st.subheader("⏰ Demand by Hour of Day")
    
    # Extract hour
    data['raw_data']['hour'] = data['raw_data']['Time'].dt.hour
    hourly_avg = data['raw_data'].groupby('hour')['Electric_demand'].mean().reset_index()
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=hourly_avg['hour'],
        y=hourly_avg['Electric_demand'],
        marker=dict(color='#2E86AB')
    ))
    
    fig.update_layout(
        title='Average Demand by Hour of Day',
        xaxis_title='Hour',
        yaxis_title='Average Demand (kW)',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
