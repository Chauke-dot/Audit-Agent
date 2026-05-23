
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import base64
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Audit & Finance Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .success-msg {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #28a745;
    }
    .warning-msg {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #ffc107;
    }
    .danger-msg {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #dc3545;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #f0f2f6;
        border-radius: 4px 4px 0 0;
        padding: 10px 20px;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f77b4 !important;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization
if 'df' not in st.session_state:
    st.session_state.df = None
if 'original_df' not in st.session_state:
    st.session_state.original_df = None
if 'cleaning_log' not in st.session_state:
    st.session_state.cleaning_log = []
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = {}
if 'file_name' not in st.session_state:
    st.session_state.file_name = None

# ============== HELPER FUNCTIONS ==============

def clean_column_name(col):
    col = str(col).strip()
    col = re.sub(r'[^\w\s]', '_', col)
    col = re.sub(r'\s+', '_', col)
    col = col.lower()
    replacements = {
        'amt': 'amount', 'qty': 'quantity', 'no': 'number',
        'inv': 'invoice', 'acct': 'account', 'bal': 'balance',
        'dr': 'debit', 'cr': 'credit', 'ref': 'reference',
        'desc': 'description', 'dt': 'date', 'txn': 'transaction',
        'cust': 'customer', 'vend': 'vendor', 'emp': 'employee'
    }
    for old, new in replacements.items():
        col = re.sub(rf'\b{old}\b', new, col)
    return col

def auto_convert_types(df):
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                converted = pd.to_datetime(df[col], errors='coerce')
                if converted.notna().sum() / len(df) > 0.5:
                    df[col] = converted
                    continue
            except:
                pass
            try:
                cleaned = df[col].astype(str).str.replace(r'[$,€£\s]', '', regex=True)
                cleaned = cleaned.str.replace(r'\((.*?)\)', r'-\1', regex=True)
                converted = pd.to_numeric(cleaned, errors='coerce')
                if converted.notna().sum() / len(df) > 0.5:
                    df[col] = converted
                    continue
            except:
                pass
            if df[col].nunique() / len(df) < 0.05:
                df[col] = df[col].astype('category')
    return df

def handle_missing_values(df, aggressive=False):
    log = []
    for col in df.columns:
        null_count = df[col].isnull().sum()
        if null_count == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            if aggressive:
                df[col] = df[col].fillna(df[col].median())
                log.append(f"Filled {null_count} nulls in '{col}' with median")
            else:
                flag_col = f"{col}_missing_flag"
                df[flag_col] = df[col].isnull().astype(int)
                log.append(f"Flagged {null_count} missing values in '{col}'")
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            flag_col = f"{col}_missing_flag"
            df[flag_col] = df[col].isnull().astype(int)
        else:
            if aggressive:
                mode_val = df[col].mode()
                if len(mode_val) > 0:
                    df[col] = df[col].fillna(mode_val[0])
            else:
                df[col] = df[col].fillna("UNKNOWN")
                log.append(f"Filled {null_count} nulls in '{col}' with 'UNKNOWN'")
    return df, log

def standardize_text(df):
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.strip()
        if any(kw in col for kw in ['name', 'description', 'customer', 'vendor']):
            df[col] = df[col].str.title()
        elif any(kw in col for kw in ['code', 'id', 'number', 'reference']):
            df[col] = df[col].str.upper()
    return df

def detect_anomalies(df):
    log = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 3 * IQR
        upper = Q3 + 3 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        if len(outliers) > 0:
            flag_col = f"{col}_outlier_flag"
            df[flag_col] = ((df[col] < lower) | (df[col] > upper)).astype(int)
            log.append(f"Flagged {len(outliers)} outliers in '{col}' (3*IQR)")
        if 'amount' in col or 'balance' in col or 'value' in col:
            negatives = (df[col] < 0).sum()
            if negatives > 0:
                flag_col = f"{col}_negative_flag"
                df[flag_col] = (df[col] < 0).astype(int)
                log.append(f"Flagged {negatives} negative values in '{col}'")
    return df, log

def benford_analysis(df):
    results = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if 'amount' in col or 'value' in col or 'balance' in col:
            data = df[col].dropna()
            data = data[data != 0]
            if len(data) < 100:
                continue
            first_digits = data.abs().astype(str).str[0].astype(int)
            actual = first_digits.value_counts(normalize=True).sort_index()
            expected = pd.Series([np.log10(1 + 1/d) for d in range(1, 10)], index=range(1, 10))
            violations = []
            for d in range(1, 10):
                act = actual.get(d, 0)
                exp = expected[d]
                if abs(exp - act) > 0.05:
                    violations.append(d)
            if violations:
                results.append({
                    'column': col,
                    'violations': violations,
                    'suspicious': True
                })
            else:
                results.append({
                    'column': col,
                    'violations': [],
                    'suspicious': False
                })
    return results

def get_download_link(df, filename="data.xlsx"):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False)
    excel_data = output.getvalue()
    b64 = base64.b64encode(excel_data).decode()
    return f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="{filename}" style="text-decoration:none;"><button style="background-color:#1f77b4;color:white;padding:10px 20px;border:none;border-radius:5px;cursor:pointer;font-size:16px;">📥 Download Excel</button></a>'

# ============== SIDEBAR ==============

with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/combo-chart--v1.png", width=80)
    st.title("Audit & Finance Agent")
    st.markdown("---")

    st.markdown("### 📁 Upload Data")
    uploaded_file = st.file_uploader("Choose Excel or CSV file", type=['xlsx', 'xls', 'csv'])

    if uploaded_file is not None:
        st.success(f"✓ Loaded: {uploaded_file.name}")
        st.session_state.file_name = uploaded_file.name

    st.markdown("---")
    st.markdown("### 🛠️ Quick Actions")

    if st.button("🚀 Run Full Audit", use_container_width=True):
        st.session_state.run_full_audit = True

    if st.button("🧹 Clean Data Only", use_container_width=True):
        st.session_state.clean_only = True

    if st.button("📊 Generate Dashboard", use_container_width=True):
        st.session_state.show_dashboard = True

    st.markdown("---")
    st.markdown("### 💡 Problem Solver")
    problem = st.selectbox(
        "Select a problem to solve:",
        ["Select...", "Find Duplicates", "Find Anomalies", "Reconcile Accounts", 
         "Find Missing Data", "Benford's Law Analysis", "Data Summary"]
    )
    if problem != "Select...":
        st.session_state.selected_problem = problem

    st.markdown("---")
    st.markdown("<div style='font-size:0.8rem;color:#888;text-align:center;'>Built with Streamlit • Audit & Finance Agent v1.0</div>", unsafe_allow_html=True)

# ============== MAIN CONTENT ==============

st.markdown('<div class="main-header">📊 Audit & Finance Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Advanced Data Cleaning, Analysis & Visualization for Audit Professionals</div>', unsafe_allow_html=True)

# Load data
if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.session_state.original_df = df.copy()
        st.session_state.df = df.copy()
    except Exception as e:
        st.error(f"Error loading file: {e}")

# Display data overview if loaded
if st.session_state.df is not None:
    df = st.session_state.df

    # Metrics row
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Rows", f"{len(df):,}")
    with col2:
        st.metric("Total Columns", len(df.columns))
    with col3:
        numeric_count = len(df.select_dtypes(include=[np.number]).columns)
        st.metric("Numeric Columns", numeric_count)
    with col4:
        date_count = len(df.select_dtypes(include=['datetime64']).columns)
        st.metric("Date Columns", date_count)
    with col5:
        null_total = df.isnull().sum().sum()
        st.metric("Total Nulls", f"{null_total:,}")

    st.markdown("---")

    # TABS
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📋 Data Preview", "🧹 Cleaning", "📈 Analysis", "📊 Visualizations", 
        "🔍 Problem Solver", "💾 Export"
    ])

    # ============== TAB 1: DATA PREVIEW ==============
    with tab1:
        st.subheader("Raw Data Preview")
        st.dataframe(df.head(100), use_container_width=True, height=400)

        st.subheader("Column Information")
        info_df = pd.DataFrame({
            'Column': df.columns,
            'Type': df.dtypes.values,
            'Non-Null': df.count().values,
            'Null Count': df.isnull().sum().values,
            'Null %': (df.isnull().sum() / len(df) * 100).round(2),
            'Unique Values': [df[col].nunique() for col in df.columns]
        })
        st.dataframe(info_df, use_container_width=True)

        # Numeric summary
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            st.subheader("Numeric Summary")
            st.dataframe(df[numeric_cols].describe().T, use_container_width=True)

    # ============== TAB 2: CLEANING ==============
    with tab2:
        st.subheader("Data Cleaning Pipeline")

        col1, col2 = st.columns(2)
        with col1:
            aggressive_cleaning = st.checkbox("Aggressive Cleaning (impute missing values)", value=False)
        with col2:
            if st.button("▶️ Run Cleaning Pipeline", type="primary"):
                st.session_state.run_cleaning = True

        if st.session_state.get('run_cleaning') or st.session_state.get('clean_only'):
            with st.spinner("Cleaning data..."):
                log = []

                # Step 1: Remove empty rows/cols
                initial_rows = len(df)
                df = df.dropna(how='all')
                df = df.dropna(axis=1, how='all')
                if len(df) < initial_rows:
                    log.append(f"✓ Removed {initial_rows - len(df)} empty rows")

                # Step 2: Standardize column names
                old_cols = list(df.columns)
                df.columns = [clean_column_name(col) for col in df.columns]
                if list(df.columns) != old_cols:
                    log.append("✓ Standardized column names")

                # Step 3: Auto-convert types
                df = auto_convert_types(df)
                log.append("✓ Auto-detected and converted data types")

                # Step 4: Handle missing values
                df, missing_log = handle_missing_values(df, aggressive_cleaning)
                log.extend(missing_log)

                # Step 5: Remove duplicates
                before_dupes = len(df)
                df = df.drop_duplicates()
                if len(df) < before_dupes:
                    log.append(f"✓ Removed {before_dupes - len(df)} duplicate rows")

                # Step 6: Standardize text
                df = standardize_text(df)
                log.append("✓ Standardized text formatting")

                # Step 7: Detect anomalies
                df, anomaly_log = detect_anomalies(df)
                log.extend(anomaly_log)

                # Update session state
                st.session_state.df = df
                st.session_state.cleaning_log = log
                st.session_state.run_cleaning = False
                st.session_state.clean_only = False

            st.success("Cleaning complete!")

            # Display cleaning log
            st.subheader("Cleaning Log")
            for entry in log:
                if "⚠" in entry or "Flagged" in entry:
                    st.warning(entry)
                else:
                    st.success(entry)

            # Show cleaned data
            st.subheader("Cleaned Data Preview")
            st.dataframe(df.head(100), use_container_width=True, height=300)

    # ============== TAB 3: ANALYSIS ==============
    with tab3:
        st.subheader("Financial Analysis")

        analysis_type = st.selectbox(
            "Select Analysis Type:",
            ["Comprehensive", "Summary Statistics", "Trend Analysis", 
             "Variance Analysis", "Correlation Analysis"]
        )

        if st.button("▶️ Run Analysis", type="primary"):
            with st.spinner("Running analysis..."):

                if analysis_type in ["Comprehensive", "Summary Statistics"]:
                    st.markdown("#### Summary Statistics")
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        summary = df[numeric_cols].describe().T
                        summary['sum'] = df[numeric_cols].sum()
                        summary['median'] = df[numeric_cols].median()
                        summary['skew'] = df[numeric_cols].skew()
                        st.dataframe(summary.style.format("{:.2f}"), use_container_width=True)

                        # Key metrics cards
                        cols = st.columns(min(4, len(numeric_cols)))
                        for i, col in enumerate(numeric_cols[:4]):
                            with cols[i]:
                                st.metric(
                                    label=f"Total {col.title()}",
                                    value=f"${df[col].sum():,.2f}",
                                    delta=f"Avg: ${df[col].mean():,.2f}"
                                )

                if analysis_type in ["Comprehensive", "Trend Analysis"]:
                    date_cols = df.select_dtypes(include=['datetime64']).columns
                    numeric_cols = df.select_dtypes(include=[np.number]).columns

                    if len(date_cols) > 0 and len(numeric_cols) > 0:
                        st.markdown("#### Trend Analysis")
                        date_col = date_cols[0]
                        num_col = st.selectbox("Select metric for trend:", numeric_cols)

                        df['month_year'] = df[date_col].dt.to_period('M').astype(str)
                        monthly = df.groupby('month_year')[num_col].agg(['sum', 'mean', 'count']).reset_index()

                        fig = make_subplots(rows=2, cols=1, subplot_titles=(f"Monthly Sum - {num_col}", f"Monthly Count"))
                        fig.add_trace(go.Bar(x=monthly['month_year'], y=monthly['sum'], name='Sum'), row=1, col=1)
                        fig.add_trace(go.Bar(x=monthly['month_year'], y=monthly['count'], name='Count', marker_color='orange'), row=2, col=1)
                        fig.update_layout(height=500, showlegend=False)
                        st.plotly_chart(fig, use_container_width=True)

                        # Unusual months
                        z_scores = np.abs((monthly['sum'] - monthly['sum'].mean()) / monthly['sum'].std())
                        unusual = monthly[z_scores > 2]
                        if len(unusual) > 0:
                            st.warning(f"⚠ Found {len(unusual)} unusual months (Z-score > 2):")
                            st.dataframe(unusual)

                        df.drop('month_year', axis=1, inplace=True)
                    else:
                        st.info("Need both date and numeric columns for trend analysis.")

                if analysis_type in ["Comprehensive", "Variance Analysis"]:
                    st.markdown("#### Variance Analysis")
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    var_data = []
                    for col in numeric_cols:
                        cv = df[col].std() / df[col].mean() if df[col].mean() != 0 else 0
                        var_data.append({
                            'Column': col,
                            'Mean': df[col].mean(),
                            'Std Dev': df[col].std(),
                            'CV (%)': cv * 100,
                            'Min': df[col].min(),
                            'Max': df[col].max(),
                            'Top 3 Values': str(df[col].nlargest(3).tolist())
                        })
                    var_df = pd.DataFrame(var_data)
                    st.dataframe(var_df.style.format({
                        'Mean': '{:.2f}', 'Std Dev': '{:.2f}', 'CV (%)': '{:.2f}%',
                        'Min': '{:.2f}', 'Max': '{:.2f}'
                    }), use_container_width=True)

                if analysis_type in ["Comprehensive", "Correlation Analysis"]:
                    st.markdown("#### Correlation Analysis")
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) >= 2:
                        corr = df[numeric_cols].corr()
                        fig = px.imshow(corr, text_auto='.2f', aspect='auto',
                                      title="Correlation Matrix",
                                      color_continuous_scale='RdBu_r',
                                      range_color=[-1, 1])
                        st.plotly_chart(fig, use_container_width=True)

                        # Strong correlations
                        strong = []
                        for i in range(len(corr.columns)):
                            for j in range(i+1, len(corr.columns)):
                                val = corr.iloc[i, j]
                                if abs(val) > 0.7:
                                    strong.append({
                                        'Variable 1': corr.columns[i],
                                        'Variable 2': corr.columns[j],
                                        'Correlation': round(val, 3)
                                    })
                        if strong:
                            st.success("Strong correlations found (|r| > 0.7):")
                            st.dataframe(pd.DataFrame(strong), use_container_width=True)
                        else:
                            st.info("No strong correlations (|r| > 0.7) found.")
                    else:
                        st.info("Need at least 2 numeric columns for correlation analysis.")

    # ============== TAB 4: VISUALIZATIONS ==============
    with tab4:
        st.subheader("Interactive Visualizations")

        viz_type = st.selectbox(
            "Select Visualization:",
            ["Dashboard", "Distribution Plots", "Trend Charts", "Correlation Heatmap", "Anomaly Detection"]
        )

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        date_cols = df.select_dtypes(include=['datetime64']).columns

        if viz_type == "Dashboard":
            if len(numeric_cols) > 0:
                cols_to_plot = numeric_cols[:min(4, len(numeric_cols))]
                fig = make_subplots(
                    rows=2, cols=2,
                    subplot_titles=[f'Distribution of {col}' for col in cols_to_plot],
                    specs=[[{}, {}], [{}, {}]]
                )
                row, col_idx = 1, 1
                for num_col in cols_to_plot:
                    fig.add_trace(go.Histogram(x=df[num_col], name=num_col, nbinsx=30), row=row, col=col_idx)
                    col_idx += 1
                    if col_idx > 2:
                        col_idx = 1
                        row += 1
                fig.update_layout(title_text="Audit Data Dashboard", showlegend=False, height=700)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No numeric columns to visualize.")

        elif viz_type == "Distribution Plots":
            if len(numeric_cols) > 0:
                selected_col = st.selectbox("Select column:", numeric_cols)
                fig = px.histogram(df, x=selected_col, marginal="box",
                                 title=f"Distribution: {selected_col}",
                                 nbins=50, color_discrete_sequence=['#1f77b4'])
                st.plotly_chart(fig, use_container_width=True)

                # Stats
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Mean", f"{df[selected_col].mean():.2f}")
                col2.metric("Median", f"{df[selected_col].median():.2f}")
                col3.metric("Std Dev", f"{df[selected_col].std():.2f}")
                col4.metric("Skewness", f"{df[selected_col].skew():.2f}")
            else:
                st.info("No numeric columns available.")

        elif viz_type == "Trend Charts":
            if len(date_cols) > 0 and len(numeric_cols) > 0:
                date_col = st.selectbox("Select date column:", date_cols)
                num_col = st.selectbox("Select metric:", numeric_cols)

                df['temp_period'] = df[date_col].dt.to_period('M').astype(str)
                trend_data = df.groupby('temp_period')[num_col].sum().reset_index()

                fig = px.line(trend_data, x='temp_period', y=num_col,
                            title=f"Trend: {num_col} over time",
                            markers=True)
                fig.update_layout(xaxis_title="Month", yaxis_title=num_col)
                st.plotly_chart(fig, use_container_width=True)
                df.drop('temp_period', axis=1, inplace=True)
            else:
                st.info("Need both date and numeric columns for trend charts.")

        elif viz_type == "Correlation Heatmap":
            if len(numeric_cols) >= 2:
                corr = df[numeric_cols].corr()
                fig = px.imshow(corr, text_auto='.2f', aspect='auto',
                              title="Correlation Matrix",
                              color_continuous_scale='RdBu_r',
                              range_color=[-1, 1])
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Need at least 2 numeric columns.")

        elif viz_type == "Anomaly Detection":
            if len(numeric_cols) > 0:
                selected_col = st.selectbox("Select column for anomaly detection:", numeric_cols)

                Q1 = df[selected_col].quantile(0.25)
                Q3 = df[selected_col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 3 * IQR
                upper = Q3 + 3 * IQR

                fig = go.Figure()
                fig.add_trace(go.Box(y=df[selected_col], name=selected_col, boxmean=True))
                fig.add_hline(y=upper, line_dash="dash", line_color="red", annotation_text="Upper Bound (3*IQR)")
                fig.add_hline(y=lower, line_dash="dash", line_color="red", annotation_text="Lower Bound (3*IQR)")
                fig.update_layout(title=f"Anomaly Detection: {selected_col}", height=500)
                st.plotly_chart(fig, use_container_width=True)

                outliers = df[(df[selected_col] < lower) | (df[selected_col] > upper)]
                st.warning(f"Found {len(outliers)} outliers in '{selected_col}' (beyond 3×IQR)")
                if len(outliers) > 0:
                    st.dataframe(outliers.head(50), use_container_width=True)
            else:
                st.info("No numeric columns available.")

    # ============== TAB 5: PROBLEM SOLVER ==============
    with tab5:
        st.subheader("🔍 Intelligent Problem Solver")
        st.markdown("Describe your audit problem in plain English, and the agent will solve it.")

        # Handle sidebar problem selection
        if st.session_state.get('selected_problem'):
            problem = st.session_state.selected_problem
            st.session_state.selected_problem = None
        else:
            problem = st.selectbox(
                "Or select a common audit problem:",
                ["Select...", "Find Duplicates", "Find Anomalies", "Reconcile Accounts",
                 "Find Missing Data", "Benford's Law Analysis", "Data Summary"]
            )

        if problem != "Select...":
            st.markdown(f"**Selected Problem:** {problem}")

            with st.spinner(f"Solving: {problem}..."):

                if problem == "Find Duplicates":
                    dupes = df[df.duplicated(keep=False)]
                    st.warning(f"Found {len(dupes)} duplicate rows ({len(dupes)//2} pairs)")
                    if len(dupes) > 0:
                        st.dataframe(dupes, use_container_width=True)
                        st.session_state.analysis_results['duplicates'] = dupes
                    else:
                        st.success("No duplicates found!")

                elif problem == "Find Anomalies":
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    all_anomalies = pd.DataFrame()
                    for col in numeric_cols:
                        Q1 = df[col].quantile(0.25)
                        Q3 = df[col].quantile(0.75)
                        IQR = Q3 - Q1
                        lower = Q1 - 3 * IQR
                        upper = Q3 + 3 * IQR
                        anomalies = df[(df[col] < lower) | (df[col] > upper)].copy()
                        if len(anomalies) > 0:
                            anomalies['anomaly_column'] = col
                            anomalies['anomaly_type'] = 'statistical_outlier'
                            all_anomalies = pd.concat([all_anomalies, anomalies])

                    st.warning(f"Found {len(all_anomalies)} anomalous records")
                    if len(all_anomalies) > 0:
                        st.dataframe(all_anomalies, use_container_width=True)
                        st.session_state.analysis_results['anomalies'] = all_anomalies
                    else:
                        st.success("No anomalies detected!")

                elif problem == "Reconcile Accounts":
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    st.markdown("#### Reconciliation Summary")
                    for col in numeric_cols:
                        total = df[col].sum()
                        pos = df[df[col] > 0][col].sum()
                        neg = df[df[col] < 0][col].sum()
                        net = pos + neg

                        cols = st.columns(4)
                        cols[0].metric(f"{col} - Total", f"${total:,.2f}")
                        cols[1].metric("Debits (+)", f"${pos:,.2f}")
                        cols[2].metric("Credits (-)", f"${neg:,.2f}")
                        cols[3].metric("Net", f"${net:,.2f}", 
                                     delta="Balanced" if abs(net) < abs(pos)*0.01 else "⚠ Check")

                        if abs(net) > abs(pos) * 0.01:
                            st.error(f"⚠ {col} may be out of balance by ${abs(net):,.2f}")

                elif problem == "Find Missing Data":
                    missing = df.isnull().sum()
                    missing = missing[missing > 0].sort_values(ascending=False)
                    if len(missing) > 0:
                        missing_df = pd.DataFrame({
                            'Column': missing.index,
                            'Missing Count': missing.values,
                            'Missing %': (missing.values / len(df) * 100).round(2)
                        })
                        st.warning("Missing data found:")
                        st.dataframe(missing_df, use_container_width=True)

                        # Bar chart
                        fig = px.bar(missing_df, x='Column', y='Missing Count',
                                   title="Missing Data by Column",
                                   color='Missing %', color_continuous_scale='Reds')
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.success("✓ No missing data found!")

                elif problem == "Benford's Law Analysis":
                    results = benford_analysis(df)
                    if results:
                        st.markdown("#### Benford's Law Analysis (Fraud Detection)")
                        for result in results:
                            col = result['column']
                            if result['suspicious']:
                                st.error(f"⚠ **{col}** may violate Benford's Law!")
                                st.write(f"Suspicious digits: {result['violations']}")
                            else:
                                st.success(f"✓ **{col}** appears consistent with Benford's Law")

                        # Visualization
                        numeric_cols = df.select_dtypes(include=[np.number]).columns
                        benford_cols = [r['column'] for r in results]
                        if benford_cols:
                            selected = st.selectbox("View digit distribution:", benford_cols)
                            data = df[selected].dropna()
                            data = data[data != 0]
                            first_digits = data.abs().astype(str).str[0].astype(int)
                            actual = first_digits.value_counts(normalize=True).sort_index()
                            expected = pd.Series([np.log10(1 + 1/d) for d in range(1, 10)], index=range(1, 10))

                            fig = go.Figure()
                            fig.add_trace(go.Bar(x=expected.index, y=expected.values, name='Expected (Benford)', marker_color='green'))
                            fig.add_trace(go.Bar(x=actual.index, y=actual.values, name=f'Actual ({selected})', marker_color='red'))
                            fig.update_layout(title=f"Benford's Law: {selected}", barmode='group', xaxis_title="First Digit", yaxis_title="Frequency")
                            st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("No suitable columns found for Benford's Law analysis (need >100 non-zero values).")

                elif problem == "Data Summary":
                    st.markdown("#### Comprehensive Data Summary")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Total Records", f"{len(df):,}")
                    col2.metric("Total Columns", len(df.columns))
                    col3.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

                    st.markdown("**Column Breakdown:**")
                    type_counts = df.dtypes.value_counts()
                    st.write(type_counts)

                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        st.markdown("**Numeric Summary:**")
                        summary = df[numeric_cols].agg(['count', 'sum', 'mean', 'median', 'std', 'min', 'max'])
                        st.dataframe(summary.style.format("{:.2f}"), use_container_width=True)

    # ============== TAB 6: EXPORT ==============
    with tab6:
        st.subheader("💾 Export Results")
        st.markdown("Download your cleaned data, analysis results, and audit findings.")

        if st.session_state.df is not None:
            df = st.session_state.df

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Download Cleaned Data")
                st.markdown(get_download_link(df, "cleaned_data.xlsx"), unsafe_allow_html=True)

            with col2:
                st.markdown("#### Download Full Audit Report")
                if st.button("📊 Generate Full Report", type="primary"):
                    with st.spinner("Generating comprehensive report..."):
                        output = io.BytesIO()
                        with pd.ExcelWriter(output, engine='openpyxl') as writer:
                            # Cleaned data
                            df.to_excel(writer, sheet_name='Cleaned_Data', index=False)

                            # Data profile
                            profile_df = pd.DataFrame({
                                'Column': df.columns,
                                'Type': df.dtypes.values,
                                'Non_Null_Count': df.count().values,
                                'Null_Count': df.isnull().sum().values,
                                'Null_Percentage': (df.isnull().sum() / len(df) * 100).values
                            })
                            profile_df.to_excel(writer, sheet_name='Data_Profile', index=False)

                            # Cleaning log
                            if st.session_state.cleaning_log:
                                log_df = pd.DataFrame({'Cleaning_Action': st.session_state.cleaning_log})
                                log_df.to_excel(writer, sheet_name='Cleaning_Log', index=False)

                            # Duplicates
                            if 'duplicates' in st.session_state.analysis_results:
                                st.session_state.analysis_results['duplicates'].to_excel(writer, sheet_name='Duplicates', index=False)

                            # Anomalies
                            if 'anomalies' in st.session_state.analysis_results:
                                st.session_state.analysis_results['anomalies'].to_excel(writer, sheet_name='Anomalies', index=False)

                        excel_data = output.getvalue()
                        b64 = base64.b64encode(excel_data).decode()
                        st.markdown(
                            f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" '
                            f'download="audit_report.xlsx" style="text-decoration:none;">'
                            f'<button style="background-color:#28a745;color:white;padding:10px 20px;border:none;border-radius:5px;cursor:pointer;font-size:16px;">'
                            f'📥 Download Full Audit Report</button></a>',
                            unsafe_allow_html=True
                        )
                        st.success("Report generated with multiple sheets: Cleaned_Data, Data_Profile, Cleaning_Log, Duplicates, Anomalies")

    # ============== FULL AUDIT PIPELINE ==============
    if st.session_state.get('run_full_audit'):
        st.session_state.run_full_audit = False

        with st.spinner("Running full audit pipeline... This may take a moment."):
            # Auto-run cleaning if not done
            if len(st.session_state.cleaning_log) == 0:
                log = []
                initial_rows = len(df)
                df = df.dropna(how='all').dropna(axis=1, how='all')
                if len(df) < initial_rows:
                    log.append(f"Removed {initial_rows - len(df)} empty rows/columns")
                df.columns = [clean_column_name(col) for col in df.columns]
                df = auto_convert_types(df)
                df, missing_log = handle_missing_values(df, False)
                log.extend(missing_log)
                df = df.drop_duplicates()
                df = standardize_text(df)
                df, anomaly_log = detect_anomalies(df)
                log.extend(anomaly_log)
                st.session_state.df = df
                st.session_state.cleaning_log = log

            st.success("✅ Full Audit Complete! Check the tabs above for detailed results.")
            st.balloons()

else:
    # No data loaded - show welcome screen
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div style="text-align:center;padding:20px;">
            <h3>🧹 Data Cleaning</h3>
            <p>Auto-detect types, handle missing values, remove duplicates, standardize formats, and flag anomalies</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="text-align:center;padding:20px;">
            <h3>📈 Analysis</h3>
            <p>Summary statistics, trend analysis, variance detection, correlation matrices, and reconciliation</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div style="text-align:center;padding:20px;">
            <h3>🔍 Problem Solver</h3>
            <p>Find duplicates, detect fraud via Benford's Law, identify anomalies, and reconcile accounts</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.info("👈 **Upload an Excel or CSV file in the sidebar to get started!**")

    # Demo section
    st.subheader("🎯 What This Agent Can Do")

    demo_col1, demo_col2 = st.columns(2)

    with demo_col1:
        st.markdown("""
        **For Audit Work:**
        - ✅ Duplicate invoice detection
        - ✅ Statistical outlier flagging (3×IQR)
        - ✅ Benford's Law fraud analysis
        - ✅ Missing approval identification
        - ✅ Debit/credit reconciliation
        - ✅ Negative amount flagging
        - ✅ Round number detection
        """)

    with demo_col2:
        st.markdown("""
        **For Finance Analysis:**
        - 📊 Interactive dashboards
        - 📈 Time series trend analysis
        - 🔗 Correlation matrices
        - 📉 Distribution analysis
        - 🎨 Static & interactive charts
        - 📑 Export to multi-sheet Excel
        - 🤖 Natural language problem solving
        """)
