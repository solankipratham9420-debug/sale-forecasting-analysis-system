import streamlit as st
import pandas as pd
import numpy as np
import io
import os
from datetime import datetime

# Import local modules
from src.data_preprocessing import clean_and_preprocess_data, resample_data
from src.forecasting import train_and_evaluate_models, generate_forecasts
from src.visualizations import (
    plot_sales_trend,
    plot_monthly_bar,
    plot_product_analysis,
    plot_region_analysis,
    plot_forecast_chart
)

def st_dataframe_responsive(df):
    try:
        st.dataframe(df, width="stretch")
    except Exception:
        st.dataframe(df, use_container_width=True)

# Page Configuration
st.set_page_config(
    page_title="Sales Forecasting & Analysis System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Title banner styling */
    .header-container {
        background: linear-gradient(135deg, #4F46E5 0%, #06B6D4 100%);
        padding: 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 15px -3px rgba(79, 70, 229, 0.2);
    }
    .header-container h1 {
        margin: 0;
        font-weight: 700;
        font-size: 2.5rem;
        color: white !important;
    }
    .header-container p {
        margin: 0.5rem 0 0 0;
        opacity: 0.9;
        font-size: 1.1rem;
    }
    
    /* KPI Card styling */
    .kpi-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 1.5rem;
        margin-bottom: 2.5rem;
    }
    .kpi-card {
        background: white;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        border: 1px solid #E2E8F0;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        text-align: left;
    }
    .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08);
        border-color: #CBD5E1;
    }
    .kpi-title {
        color: #64748B;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        color: #1E293B;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
    }
    .kpi-subtitle {
        color: #10B981;
        font-size: 0.8rem;
        font-weight: 500;
        margin-top: 0.4rem;
    }
    
    /* Custom info boxes */
    .viva-box {
        background: #F8FAFC;
        border-left: 5px solid #4F46E5;
        padding: 1.5rem;
        border-radius: 0 12px 12px 0;
        margin-bottom: 1.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .viva-q {
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.5rem;
    }
    .viva-a {
        color: #475569;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)

# App Logo / Header Section
st.markdown("""
<div class="header-container">
    <h1>Sales Forecasting & Business Analysis Dashboard</h1>
</div>
""", unsafe_allow_html=True)

# Sidebar layout
st.sidebar.image("https://img.icons8.com/color/96/combo-chart.png", width=75)
st.sidebar.markdown("### **Data Controls**")

# File Upload / Selection
uploaded_file = st.sidebar.file_uploader("Upload Sales CSV File", type=["csv"])

# Read Default Dataset
DEFAULT_FILE = "sample_sales_data.csv"
df_raw = None

if uploaded_file is not None:
    try:
        df_raw = pd.read_csv(uploaded_file)
        st.sidebar.success("Custom Dataset Uploaded!")
    except Exception as e:
        st.sidebar.error(f"Error reading file: {e}")
else:
    # Check if sample file exists, if not generate it
    if not os.path.exists(DEFAULT_FILE):
        try:
            from generate_sample_data import generate_mock_data
            generate_mock_data(DEFAULT_FILE)
        except Exception as e:
            st.sidebar.error(f"Failed to generate demo data: {e}")
            
    if os.path.exists(DEFAULT_FILE):
        try:
            df_raw = pd.read_csv(DEFAULT_FILE)
            st.sidebar.info("Using sample sales dataset.")
            
            # Allow user to download the sample file format
            with open(DEFAULT_FILE, "rb") as file:
                btn = st.sidebar.download_button(
                    label="📥 Download Sample CSV Template",
                    data=file,
                    file_name="sample_sales_format.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.sidebar.error(f"Error loading demo file: {e}")

if df_raw is not None:
    # ------------------ PREPROCESSING ------------------
    cleaned_df, metadata = clean_and_preprocess_data(df_raw)
    
    # Sidebar Filters
    st.sidebar.markdown("---")
    st.sidebar.markdown("### **Dashboard Filters**")
    
    # 1. Date filter
    min_date = metadata["min_date"]
    max_date = metadata["max_date"]
    
    date_range = st.sidebar.slider(
        "Select Date Range",
        min_value=min_date.to_pydatetime(),
        max_value=max_date.to_pydatetime(),
        value=(min_date.to_pydatetime(), max_date.to_pydatetime()),
        format="YYYY-MM-DD"
    )
    
    # 2. Product filter
    unique_products = sorted(cleaned_df["Product"].unique().tolist())
    selected_products = st.sidebar.multiselect(
        "Filter by Product Category",
        options=unique_products,
        default=unique_products
    )
    
    # 3. Region filter
    unique_regions = sorted(cleaned_df["Region"].unique().tolist())
    selected_regions = st.sidebar.multiselect(
        "Filter by Region",
        options=unique_regions,
        default=unique_regions
    )
    
    # Apply Filters
    filtered_df = cleaned_df[
        (cleaned_df["Date"] >= date_range[0]) &
        (cleaned_df["Date"] <= date_range[1]) &
        (cleaned_df["Product"].isin(selected_products)) &
        (cleaned_df["Region"].isin(selected_regions))
    ]
    
    if filtered_df.empty:
        st.warning("⚠️ No records match the selected filters. Please expand your filter options.")
    else:
        # Calculate Key Business Metrics
        total_sales = filtered_df["Sales"].sum()
        avg_sales_transaction = filtered_df["Sales"].mean()
        total_qty = filtered_df["Quantity"].sum()
        total_tx = len(filtered_df)
        
        # Display Metric Cards
        st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-card">
                <div class="kpi-title">Total Revenue</div>
                <div class="kpi-value">₹{total_sales:,.2f}</div>
                <div class="kpi-subtitle">Sum of filtered sales</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Average Order Value</div>
                <div class="kpi-value">₹{avg_sales_transaction:,.2f}</div>
                <div class="kpi-subtitle">Mean per transaction</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Total Units Sold</div>
                <div class="kpi-value">{total_qty:,}</div>
                <div class="kpi-subtitle">Quantity contribution</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Total Transactions</div>
                <div class="kpi-value">{total_tx:,}</div>
                <div class="kpi-subtitle">Order volume</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Dashboard Navigation Tabs
        tab1, tab2 = st.tabs([
            "📊 Business Analysis & Insights", 
            "🔮 Machine Learning & Forecasting"
        ])
        
        # ==========================================
        # TAB 1: Business Analysis & Insights
        # ==========================================
        with tab1:
            # Row 1: Line Chart
            st.subheader("Sales Trends Analysis")
            st.plotly_chart(plot_sales_trend(filtered_df), use_container_width=True)
            
            # Row 2: Product & Region
            st.markdown("---")
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Product-Wise Distribution")
                st.plotly_chart(plot_product_analysis(filtered_df), use_container_width=True)
            with col2:
                st.subheader("Regional Performance")
                st.plotly_chart(plot_region_analysis(filtered_df), use_container_width=True)
                
            # Row 3: Monthly Distribution
            st.markdown("---")
            st.subheader("Monthly Sales Breakdown")
            monthly_aggregated = resample_data(filtered_df, "M")
            st.plotly_chart(plot_monthly_bar(monthly_aggregated), use_container_width=True)
            
            # Row 4: Raw Data Explorer
            st.markdown("---")
            with st.expander("🔍 View Preprocessed Dataset Explorer"):
                st.write(f"Showing {len(filtered_df)} filtered transactions of standard format:")
                st_dataframe_responsive(filtered_df.head(100))
                st.info("The table above displays the first 100 rows of preprocessed data containing standard columns (Date, Sales, Product, Region, Quantity, UnitPrice).")
                
        # ==========================================
        # TAB 2: Machine Learning & Forecasting
        # ==========================================
        with tab2:
            st.subheader("Future Sales Prediction")
            st.markdown(
                "This tab implements predictive analysis by resampling your filtered dataset to a monthly frequency "
                "and feeding it to a **Linear Regression** model (using time-trend index and seasonal month indicators) "
                "and a **Holt-Winters Exponential Smoothing** model."
            )
            
            # Horizontal Resampling configuration
            horizon_col, val_col = st.columns(2)
            with horizon_col:
                forecast_months = st.selectbox(
                    "Forecast Horizon (Months)",
                    options=[3, 6, 12],
                    index=1,
                    help="Number of future months to predict"
                )
            with val_col:
                validation_months = st.slider(
                    "Validation Split Size (Months)",
                    min_value=3,
                    max_value=12,
                    value=6,
                    help="Number of ending months to hold out for measuring model error."
                )
            
            # Aggregate monthly for time series
            ts_df = resample_data(filtered_df, "M")
            
            if len(ts_df) < 6:
                st.error(
                    "❌ Not enough data points (months) to run the models. Time-series forecasting requires "
                    "at least 6 months of historical data. Please widen your Date Range filter in the sidebar."
                )
            else:
                # 1. Run Train-Test Validation
                with st.spinner("Training models and calculating validation metrics..."):
                    metrics, test_dates, test_actuals, lr_test_preds, hw_test_preds = train_and_evaluate_models(
                        ts_df, 
                        test_months=validation_months
                    )
                    
                    # 2. Run Full Forecast
                    forecast_combined = generate_forecasts(ts_df, forecast_horizon=forecast_months)
                
                # Plot forecast comparison
                st.plotly_chart(
                    plot_forecast_chart(
                        forecast_combined, 
                        test_dates, 
                        test_actuals, 
                        lr_test_preds, 
                        hw_test_preds
                    ), 
                    use_container_width=True
                )
                
                # Display Metrics and Explanations
                st.markdown("### **Model Evaluation Metrics**")
                st.markdown(
                    "Metrics are evaluated on the test partition (the held-out period) to see how accurately the models predict unseen data."
                )
                
                # Make dataframe for table
                metric_rows = []
                for model_name, m_values in metrics.items():
                    metric_rows.append({
                        "Model Name": model_name,
                        "Mean Absolute Error (MAE)": f"₹{m_values['MAE']:,.2f}",
                        "Root Mean Squared Error (RMSE)": f"₹{m_values['RMSE']:,.2f}",
                        "Mean Absolute Percentage Error (MAPE)": f"{m_values['MAPE']:.2f}%"
                    })
                st_dataframe_responsive(pd.DataFrame(metric_rows))



else:
    st.info("👋 Please upload a CSV sales file or make sure the default 'sample_sales_data.csv' is present to render the analysis.")
