from contextlib import contextmanager

import streamlit as st
import pandas as pd
import google.generativeai as genai
import plotly.graph_objects as go
import numpy as np
import json
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Yaounde Sanitation AI Dashboard",
    page_icon="🚰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Global style sheet
st.markdown("""
<style>
:root {
    --brand-primary: #4A6CF7;
    --brand-secondary: #1F3C88;
    --brand-accent: #7EA1FF;
    --brand-soft: #F7F9FC;
    --neutral-100: #EEF1F7;
    --neutral-200: #E2E6F0;
    --neutral-300: #D5DBEA;
    --text-strong: #1C2A4A;
    --text-muted: #72809B;
}

html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: var(--brand-soft);
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-strong);
}

.block-container {
    /* Extra top padding so page titles are never hidden under the browser/Streamlit chrome */
    padding-top: 3.5rem;
    padding-bottom: 2.5rem;
    max-width: 1300px;
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid var(--neutral-200) !important;
    box-shadow: 4px 0 25px rgba(12, 40, 100, 0.05);
}

[data-testid="stSidebar"] * {
    color: var(--text-strong) !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--text-strong) !important;
}

.main-header {
    font-size: 2.35rem;
    font-weight: 700;
    color: var(--text-strong);
    text-align: left;
    padding: 0;
}

.main-subheader {
    color: var(--text-muted);
    margin-bottom: 2rem;
    font-size: 1.05rem;
}

.section-card {
    background: #fff;
    border-radius: 24px;
    padding: 1.75rem;
    border: 1px solid var(--neutral-200);
    box-shadow: 0 20px 45px rgba(17, 24, 39, 0.08);
    margin-bottom: 2rem;
}

div[data-testid="stMetric"] {
    background: #FFFFFF;
    border-radius: 22px;
    padding: 1.5rem;
    border: 1px solid rgba(74, 108, 247, 0.18);
    box-shadow: 0 18px 40px rgba(74, 108, 247, 0.09);
}

div[data-testid="stMetricValue"] {
    color: var(--brand-secondary);
}

div[data-testid="stMetricDelta"] {
    font-weight: 600;
}

.alert-card {
    border-radius: 18px;
    padding: 1.15rem 1.4rem;
    margin-bottom: 1rem;
    border: 1px solid transparent;
    background: rgba(74, 108, 247, 0.08);
}

.alert-card.high {
    background: rgba(252, 120, 120, 0.15);
    border-color: rgba(252, 120, 120, 0.3);
}

.alert-card.medium {
    background: rgba(255, 210, 126, 0.2);
    border-color: rgba(255, 210, 126, 0.35);
}

.stButton>button {
    width: 100%;
    border-radius: 14px;
    font-weight: 600;
    background: linear-gradient(135deg, var(--brand-primary), var(--brand-accent));
    border: none;
    color: #fff;
    box-shadow: 0 12px 30px rgba(74, 108, 247, 0.35);
}

.stButton>button:hover {
    background: linear-gradient(135deg, #3f5fe6, #6d90ff);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    border-bottom: none;
}

.stTabs [data-baseweb="tab"] {
    background-color: #eef1f9;
    border-radius: 15px;
    padding: 0.4rem 1.25rem;
    font-weight: 600;
    border: 1px solid transparent;
}

.stTabs [aria-selected="true"] {
    background-color: #fff;
    border-color: rgba(74, 108, 247, 0.35);
    color: var(--brand-secondary) !important;
    box-shadow: 0 12px 30px rgba(74, 108, 247, 0.15);
}

.st-expander {
    border-radius: 20px;
    border: 1px solid var(--neutral-200);
}

.st-expander summary {
    font-weight: 600;
    color: var(--text-strong);
}
</style>
""", unsafe_allow_html=True)


@contextmanager
def section_card(title=None, subtitle=None):
    """Reusable container with consistent styling."""
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    if title:
        st.markdown(
            f"<h3 style='margin-bottom:0.25rem;color:var(--text-strong);'>{title}</h3>",
            unsafe_allow_html=True
        )
    if subtitle:
        st.markdown(
            f"<p style='margin-top:0;color:var(--text-muted);'>{subtitle}</p>",
            unsafe_allow_html=True
        )
    try:
        yield
    finally:
        st.markdown("</div>", unsafe_allow_html=True)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'api_configured' not in st.session_state:
    st.session_state.api_configured = False

# Helper function to load and prepare data
@st.cache_data
def load_data():
    """Load and prepare the dataset"""
    df = pd.read_csv('../data/sanitation_data.csv')
    
    # Add calculated columns
    df['resolution_rate'] = (df['resolved'] / df['complaints']) * 100
    df['total_staff'] = df['san_staff'] + df['w_staff']
    df['revenue_efficiency'] = df['sewer_revenue'] / df['opex']
    df['cost_per_complaint'] = df['opex'] / df['complaints']
    
    return df

# Helper function to configure AI
def configure_ai(api_key):
    """Configure Gemini AI"""
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('models/gemini-2.5-flash')
        # Test it works
        model.generate_content("test")
        return model, True
    except Exception as e:
        return None, False

# Sidebar
with st.sidebar:
    st.image("https://via.placeholder.com/300x120/4A6CF7/ffffff?text=Yaounde+Sanitation+AI", use_container_width=True)
    
    st.header("⚙️ Configuration")
    
    # API Key input
    api_key = st.text_input("Gemini API Key", type="password", 
                            help="Get free key from https://aistudio.google.com/app/apikey")
    
    if api_key:
        if not st.session_state.api_configured:
            model, success = configure_ai(api_key)
            if success:
                st.session_state.model = model
                st.session_state.api_configured = True
                st.success("✅ API Key configured!")
            else:
                st.error("❌ Invalid API Key")
        else:
            st.success("✅ API Key configured!")
    else:
        st.warning("⚠️ Enter API key to use AI features")
    
    st.markdown("---")
    
    # Navigation
    st.header("📍 Navigation")
    page = st.radio("Select Module", [
        "🏠 Dashboard",
        "💬 AI Chatbot",
        "🚨 Alerts & Anomalies",
        "📄 Reports",
        "📊 Analytics",
        "ℹ️ About"
    ])
    
    st.markdown("---")
    
    # Dataset info
    st.header("📁 AUDC Dataset")
    df = load_data()
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Records", len(df))
        st.metric("Metrics", len(df.columns))
    with col2:
        st.metric("From", df['date'].min())
        st.metric("To", df['date'].max())
    
    st.markdown("---")
    
    # Footer
    st.caption("💡 Source: AUDC  sanitation dataset")
    st.caption(f"🕐 Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

# Load data
df = load_data()
latest = df.iloc[-1]

# ===========================================
# PAGE 1: DASHBOARD
# ===========================================

if page == "🏠 Dashboard":
    st.markdown('<p class="main-header">🚰 Yaounde Sanitation Dashboard</p>', unsafe_allow_html=True)
    st.markdown('<p class="main-subheader">Operational intelligence powered by the AUDC sanitation dataset</p>', unsafe_allow_html=True)
    
    # Key metrics in colored cards
    with section_card("Operational Pulse", "Latest AUDC readings vs long-term means"):
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="📅 Latest Month",
                value=latest['date']
            )
        
        with col2:
            complaints = latest['complaints']
            avg_complaints = df['complaints'].mean()
            delta = ((complaints - avg_complaints) / avg_complaints * 100)
            st.metric(
                label="📞 Complaints",
                value=f"{complaints:,.0f}",
                delta=f"{delta:+.1f}% vs avg",
                delta_color="inverse"
            )
        
        with col3:
            resolution = latest['resolution_rate']
            st.metric(
                label="✅ Resolution Rate",
                value=f"{resolution:.1f}%",
                delta=f"{resolution - 80:.1f}% vs target",
                delta_color="normal" if resolution >= 80 else "inverse"
            )
        
        with col4:
            revenue_eff = latest['revenue_efficiency']
            st.metric(
                label="💰 Revenue/Cost",
                value=f"{revenue_eff:.2f}",
                delta="Profitable" if revenue_eff > 1 else "Loss",
                delta_color="normal" if revenue_eff > 1 else "inverse"
            )
    
    # Trends section
    with section_card("📈 Key Performance Trends", "Track volume, finances, and staffing in one glance"):
        tab1, tab2, tab3 = st.tabs(["Complaints", "Revenue & Costs", "Staffing"])
        
        with tab1:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                avg_complaints = df['complaints'].mean()
                complaints_fig = go.Figure()
                complaints_fig.add_trace(
                    go.Scatter(
                        x=df['date'],
                        y=df['complaints'],
                        mode="lines+markers",
                        name="Complaints",
                        line=dict(color="#4A6CF7", width=3),
                        marker=dict(size=7)
                    )
                )
                complaints_fig.add_hline(
                    y=avg_complaints,
                    line_dash="dash",
                    line_color="#AFC4FF",
                    annotation=dict(
                        text=f"Average {avg_complaints:.0f}",
                        font=dict(color="#72809B")
                    )
                )
                complaints_fig.update_layout(
                    title="Complaints Over Time",
                    xaxis_title="Date",
                    yaxis_title="Complaints",
                    template="plotly_white",
                    hovermode="x unified",
                    margin=dict(l=40, r=20, t=60, b=60),
                )
                complaints_fig.update_xaxes(tickangle=-45)
                st.plotly_chart(complaints_fig, use_container_width=True)
            
            with col2:
                st.markdown("### 📊 Statistics")
                st.metric("Total", f"{df['complaints'].sum():,.0f}")
                st.metric("Average", f"{df['complaints'].mean():.0f}")
                st.metric("Max", f"{df['complaints'].max():,.0f}")
                st.metric("Min", f"{df['complaints'].min():,.0f}")
                st.metric("Std Dev", f"{df['complaints'].std():,.0f}")
        
        with tab2:
            revenue_cost_fig = go.Figure()
            revenue_cost_fig.add_trace(
                go.Bar(
                    x=df['date'],
                    y=df['sewer_revenue'] / 1e6,
                    name="Revenue",
                    marker_color="#4A6CF7",
                    opacity=0.95
                )
            )
            revenue_cost_fig.add_trace(
                go.Bar(
                    x=df['date'],
                    y=df['opex'] / 1e6,
                    name="Operating Cost",
                    marker_color="#B2BBD0",
                    opacity=0.9
                )
            )
            revenue_cost_fig.update_layout(
                barmode="group",
                title="Revenue vs Operating Costs",
                xaxis_title="Date",
                yaxis_title="Million CFA",
                template="plotly_white",
                hovermode="x unified",
                margin=dict(l=40, r=20, t=60, b=60),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            revenue_cost_fig.update_xaxes(tickangle=-45)
            st.plotly_chart(revenue_cost_fig, use_container_width=True)
            
            # Efficiency metric
            avg_efficiency = df['revenue_efficiency'].mean()
            st.info(f"💡 Average Revenue Efficiency: **{avg_efficiency:.2f}** (Target: >1.0)")
        
        with tab3:
            staffing_fig = go.Figure()
            staffing_fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df['san_staff'],
                    mode="lines+markers",
                    name="Sanitation Staff",
                    line=dict(color="#4A6CF7", width=3),
                    marker=dict(symbol="circle", size=7)
                )
            )
            staffing_fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df['w_staff'],
                    mode="lines+markers",
                    name="Water Staff",
                    line=dict(color="#7EA1FF", width=2.5),
                    marker=dict(symbol="square", size=7)
                )
            )
            staffing_fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df['total_staff'],
                    mode="lines+markers",
                    name="Total Staff",
                    line=dict(color="#1F3C88", width=2.5, dash="dash"),
                    marker=dict(symbol="triangle-up", size=7)
                )
            )
            staffing_fig.update_layout(
                title="Staffing Levels Over Time",
                xaxis_title="Date",
                yaxis_title="Staff Count",
                template="plotly_white",
                hovermode="x unified",
                margin=dict(l=40, r=20, t=60, b=60),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            staffing_fig.update_xaxes(tickangle=-45)
            st.plotly_chart(staffing_fig, use_container_width=True)
    
    # Recent alerts
    with section_card("⚠️ Current Status Alerts", "Automated checks against dynamic thresholds"):
        alerts = []
    
    # Check various thresholds
    if latest['complaints'] > df['complaints'].quantile(0.75):
        alerts.append(("HIGH", "📞 Complaints Spike", 
                      f"Current complaints ({latest['complaints']}) exceed 75th percentile"))
    
    if latest['resolution_rate'] < 80:
        alerts.append(("MEDIUM", "⚠️ Low Resolution Rate", 
                      f"Resolution rate at {latest['resolution_rate']:.1f}% (Target: 80%)"))
    
    if latest['blocks'] > df['blocks'].quantile(0.75):
        alerts.append(("HIGH", "🚧 High Blockages", 
                      f"Blockages ({latest['blocks']}) above normal levels"))
    
    if latest['revenue_efficiency'] < 1.0:
        alerts.append(("MEDIUM", "💸 Operating at Loss", 
                      f"Revenue/Cost ratio at {latest['revenue_efficiency']:.2f} (Target: >1.0)"))
    
    if alerts:
        for severity, title, message in alerts:
            css_class = "high" if severity == "HIGH" else "medium"
            st.markdown(f"""
            <div class="alert-card {css_class}">
                <strong>{title}</strong><br>{message}
            </div>
            """, unsafe_allow_html=True)
    else:
        st.success("✅ All metrics within acceptable ranges!")

# ===========================================
# PAGE 2: AI CHATBOT
# ===========================================

elif page == "💬 AI Chatbot":
    st.markdown('<p class="main-header">💬 AI Query Assistant</p>', unsafe_allow_html=True)
    st.markdown('<p class="main-subheader">Ask questions about the AUDC sanitation dataset or get help navigating the dashboard.</p>', unsafe_allow_html=True)
    
    if not st.session_state.api_configured:
        st.error("⚠️ Please enter your Gemini API key in the sidebar to use this feature.")
        st.info("💡 Get a free API key from: https://aistudio.google.com/app/apikey")
        st.stop()
    
    # Example questions in expandable section
    with section_card("Prompt Starters", "Tap a chip to auto-fill common requests"):
        with st.expander("💡 Try These Example Questions", expanded=True):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("**📊 Data Questions:**")
                if st.button("How many complaints in 2024?", key="ex1"):
                    st.session_state.user_input = "How many complaints in 2024?"
                    st.rerun()
                if st.button("What's the average revenue?", key="ex2"):
                    st.session_state.user_input = "What's the average revenue?"
                    st.rerun()
            
            with col2:
                st.markdown("**📈 Trend Questions:**")
                if st.button("Show complaints trend", key="ex3"):
                    st.session_state.user_input = "Show me complaints trend over time"
                    st.rerun()
                if st.button("Revenue trend in 2023", key="ex4"):
                    st.session_state.user_input = "Show revenue trend in 2023"
                    st.rerun()
            
            with col3:
                st.markdown("**📍 Navigation Questions:**")
                if st.button("Where are the KPIs?", key="ex5"):
                    st.session_state.user_input = "Where are the KPIs?"
                    st.rerun()
                if st.button("Where should I find reports?", key="ex6"):
                    st.session_state.user_input = "Where should I find the reports?"
                    st.rerun()
                if st.button("Where is the dashboard?", key="ex7"):
                    st.session_state.user_input = "Where is the dashboard?"
                    st.rerun()
    
    with section_card("Conversation", "Responses include contextual cards and charts"):
        # Display chat history
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                if "chart" in message:
                    st.plotly_chart(message["chart"], use_container_width=True)
    
    # Chat input
    user_input = st.chat_input("Type your question here... (e.g., 'How many complaints in 2024?' or 'Where are the KPIs?')")
    
    # Handle user input (including from example buttons)
    if user_input or ('user_input' in st.session_state and st.session_state.user_input):
        if 'user_input' in st.session_state:
            user_input = st.session_state.user_input
            del st.session_state.user_input
        
        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        
        with st.chat_message("user"):
            st.write(user_input)
        
        # Process with AI
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                try:
                    model = st.session_state.model
                    
                    # Create prompt with navigation and data query support
                    prompt = f"""You are an AI assistant for the Yaounde Sanitation Dashboard. Analyze the user's question and determine if it's:
1. A NAVIGATION question (asking where to find something in the app)
2. A DATA question (asking about the sanitation dataset)

APP STRUCTURE & NAVIGATION:
- 🏠 Dashboard: Main page with KPIs, trends, and current status alerts. Shows key metrics like complaints, resolution rate, revenue/cost ratio, and operational pulse.
- 💬 AI Chatbot: This page - where you can ask questions about data or navigation.
- 🚨 Alerts & Anomalies: Find threshold alerts and anomaly detection using machine learning.
- 📄 Reports: Generate AI-powered monthly reports (Executive or Technical format).
- 📊 Analytics: Advanced analytics with metric comparison, correlation analysis, and statistics.
- ℹ️ About: Information about the dashboard and sample data.

KEY METRICS LOCATIONS:
- KPIs (Key Performance Indicators): Found on the 🏠 Dashboard page in the "Operational Pulse" section
- Reports: Found on the 📄 Reports page - select a month and generate Executive or Technical reports
- Analytics: Found on the 📊 Analytics page - compare metrics, view correlations, and statistics
- Alerts: Found on the 🚨 Alerts & Anomalies page - shows current issues and anomalies
- Trends: Found on the 🏠 Dashboard page in the "Key Performance Trends" section

DATA AVAILABLE:
Columns: {', '.join(df.columns)}
Date range: {df['date'].min()} to {df['date'].max()}

Column meanings:
- complaints: Service complaints
- resolved: Resolved complaints
- blocks: Sewer blockages
- sewer_revenue: Revenue in CFA
- opex: Operating expenses
- san_staff: Sanitation staff
- w_staff: Water staff
- propoor_popn: Pro-poor population served

USER QUESTION: "{user_input}"

Return ONLY this JSON (no markdown):
{{
    "question_type": "navigation|data",
    "action": "sum|mean|max|min|trend|navigation",
    "metric": "column_name or null",
    "time_filter": "YYYY or Mon YYYY or null",
    "navigation_topic": "dashboard|reports|analytics|alerts|kpis|trends|about or null",
    "confidence": 0.0-1.0
}}

EXAMPLES:
- "Where is the dashboard?" → {{"question_type": "navigation", "action": "navigation", "navigation_topic": "dashboard", "metric": null, "time_filter": null, "confidence": 0.95}}
- "Where should I find the reports?" → {{"question_type": "navigation", "action": "navigation", "navigation_topic": "reports", "metric": null, "time_filter": null, "confidence": 0.95}}
- "Where are the KPIs?" → {{"question_type": "navigation", "action": "navigation", "navigation_topic": "kpis", "metric": null, "time_filter": null, "confidence": 0.95}}
- "How many complaints in 2024?" → {{"question_type": "data", "action": "sum", "metric": "complaints", "time_filter": "2024", "navigation_topic": null, "confidence": 0.95}}"""

                    # Get AI response
                    response = model.generate_content(prompt)
                    text = response.text.strip()
                    
                    # Clean JSON
                    if '```json' in text:
                        text = text.split('```json')[1].split('```')[0]
                    elif '```' in text:
                        text = text.split('```')[1].split('```')[0]
                    
                    intent = json.loads(text.strip())
                    
                    # Handle navigation questions
                    if intent.get('question_type') == 'navigation' or intent.get('action') == 'navigation':
                        navigation_topic = intent.get('navigation_topic', '').lower()
                        
                        navigation_answers = {
                            'dashboard': """**📍 Dashboard Location:**
The **🏠 Dashboard** is the main page of the application. You can access it by:
1. Looking in the **sidebar** (left side of the screen)
2. Selecting **"🏠 Dashboard"** from the "Select Module" radio buttons
3. The Dashboard shows:
   - **Operational Pulse**: Key metrics like complaints, resolution rate, revenue/cost ratio
   - **Key Performance Trends**: Charts for complaints, revenue & costs, and staffing
   - **Current Status Alerts**: Automated alerts for issues""",
                            
                            'reports': """**📍 Reports Location:**
You can find **📄 Reports** by:
1. Looking in the **sidebar** navigation
2. Selecting **"📄 Reports"** from the "Select Module" radio buttons
3. On the Reports page, you can:
   - Select any month from the dataset
   - Choose between Executive or Technical report formats
   - Generate AI-powered monthly summaries
   - Download reports as text files""",
                            
                            'analytics': """**📍 Analytics Location:**
You can find **📊 Analytics** by:
1. Looking in the **sidebar** navigation
2. Selecting **"📊 Analytics"** from the "Select Module" radio buttons
3. On the Analytics page, you can:
   - Compare any two metrics side-by-side
   - View time series, correlations, and statistics
   - Analyze relationships between different indicators""",
                            
                            'alerts': """**📍 Alerts Location:**
You can find **🚨 Alerts & Anomalies** by:
1. Looking in the **sidebar** navigation
2. Selecting **"🚨 Alerts & Anomalies"** from the "Select Module" radio buttons
3. This page shows:
   - **Threshold Alerts**: Current issues based on dynamic thresholds
   - **Anomaly Detection**: Machine learning-based outlier detection
   - Recommended actions for each alert""",
                            
                            'kpis': """**📍 KPIs Location:**
**Key Performance Indicators (KPIs)** are found on the **🏠 Dashboard** page:
1. Go to the sidebar and select **"🏠 Dashboard"**
2. Look for the **"Operational Pulse"** section at the top
3. The KPIs displayed include:
   - 📅 Latest Month
   - 📞 Complaints (with comparison to average)
   - ✅ Resolution Rate (with target comparison)
   - 💰 Revenue/Cost ratio (profitability indicator)
   
You can also see trends for these metrics in the **"Key Performance Trends"** section below.""",
                            
                            'trends': """**📍 Trends Location:**
**Trends and Charts** are found on the **🏠 Dashboard** page:
1. Go to the sidebar and select **"🏠 Dashboard"**
2. Scroll to the **"📈 Key Performance Trends"** section
3. You'll find three tabs:
   - **Complaints**: Trend over time with statistics
   - **Revenue & Costs**: Comparison of revenue vs operating expenses
   - **Staffing**: Sanitation staff, water staff, and total staff levels
   
You can also view detailed analytics on the **📊 Analytics** page.""",
                            
                            'about': """**📍 About Page Location:**
You can find the **ℹ️ About** page by:
1. Looking in the **sidebar** navigation
2. Selecting **"ℹ️ About"** from the "Select Module" radio buttons
3. This page contains:
   - Information about the dashboard
   - Features overview
   - Technologies used
   - Data coverage details
   - Sample data preview"""
                        }
                        
                        # Get answer or provide general navigation help
                        if navigation_topic in navigation_answers:
                            answer = navigation_answers[navigation_topic]
                        else:
                            answer = """**📍 Navigation Help:**
This dashboard has several pages accessible from the **sidebar** (left side):
- **🏠 Dashboard**: Main page with KPIs and trends
- **💬 AI Chatbot**: Ask questions (you're here!)
- **🚨 Alerts & Anomalies**: View alerts and detect anomalies
- **📄 Reports**: Generate monthly reports
- **📊 Analytics**: Advanced metric comparisons
- **ℹ️ About**: Dashboard information

Simply select any page from the "Select Module" radio buttons in the sidebar to navigate."""
                        
                        st.markdown(answer)
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer
                        })
                        st.stop()
                    
                    # Handle data questions (existing logic)
                    # Filter data
                    df_filtered = df.copy()
                    if intent.get('time_filter'):
                        df_filtered = df_filtered[df_filtered['date'].str.contains(intent['time_filter'])]
                    
                    if len(df_filtered) == 0:
                        answer = f"No data found for {intent.get('time_filter', 'the specified period')}"
                        st.error(answer)
                        st.session_state.chat_history.append({"role": "assistant", "content": answer})
                        st.stop()
                    
                    metric = intent.get('metric')
                    action = intent.get('action')
                    
                    # Execute query
                    if action == 'sum':
                        result = df_filtered[metric].sum()
                        answer = f"**Total {metric.replace('_', ' ').title()}:** {result:,.0f}"
                        if intent['time_filter']:
                            answer += f" (in {intent['time_filter']})"
                    
                    elif action == 'mean':
                        result = df_filtered[metric].mean()
                        answer = f"**Average {metric.replace('_', ' ').title()}:** {result:,.2f}"
                        if intent['time_filter']:
                            answer += f" (in {intent['time_filter']})"
                    
                    elif action == 'max':
                        max_row = df_filtered.loc[df_filtered[metric].idxmax()]
                        answer = f"**Maximum {metric.replace('_', ' ').title()}:** {max_row[metric]:,.0f} in **{max_row['date']}**"
                    
                    elif action == 'min':
                        min_row = df_filtered.loc[df_filtered[metric].idxmin()]
                        answer = f"**Minimum {metric.replace('_', ' ').title()}:** {min_row[metric]:,.0f} in **{min_row['date']}**"
                    
                    elif action == 'trend':
                        answer = f"**{metric.replace('_', ' ').title()} Trend:**"
                        
                        trend_fig = go.Figure()
                        trend_fig.add_trace(
                            go.Scatter(
                                x=df_filtered['date'],
                                y=df_filtered[metric],
                                mode="lines+markers",
                                name=metric.replace('_', ' ').title(),
                                line=dict(color="#4A6CF7", width=3),
                                marker=dict(size=7)
                            )
                        )
                        avg = df_filtered[metric].mean()
                        trend_fig.add_hline(
                            y=avg,
                            line_dash="dash",
                            line_color="#F43F5E",
                            annotation=dict(text=f"Average {avg:,.0f}", font=dict(color="#F43F5E"))
                        )
                        trend_fig.update_layout(
                            title=f"{metric.replace('_', ' ').title()} Over Time",
                            xaxis_title="Date",
                            yaxis_title=metric.replace('_', ' ').title(),
                            template="plotly_white",
                            hovermode="x unified",
                            margin=dict(l=40, r=20, t=60, b=60)
                        )
                        trend_fig.update_xaxes(tickangle=-45)
                        
                        st.plotly_chart(trend_fig, use_container_width=True)
                        
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer,
                            "chart": trend_fig
                        })
                    
                    else:
                        answer = "I couldn't process that query. Please try rephrasing."
                    
                    # Display answer
                    st.markdown(answer)
                    
                    # Add context box
                    with st.expander("🧠 How I understood your question"):
                        st.json(intent)
                    
                    if action != 'trend':
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer
                        })
                
                except Exception as e:
                    error_msg = f"❌ Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_msg
                    })
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# ===========================================
# PAGE 3: ALERTS & ANOMALIES
# ===========================================

elif page == "🚨 Alerts & Anomalies":
    st.markdown('<p class="main-header">🚨 Alerts & Anomaly Detection</p>', unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["Threshold Alerts", "Anomaly Detection"])
    
    with tab1:
        with section_card("📊 Current Status Checks", "Live thresholds informed by recent AUDC baselines"):
            # Generate alerts
            alerts = []
            
            if latest['complaints'] > df['complaints'].quantile(0.75):
                alerts.append({
                    'severity': 'HIGH',
                    'type': 'Complaints Spike',
                    'message': f"Complaints ({latest['complaints']}) exceed 75th percentile ({df['complaints'].quantile(0.75):.0f})",
                    'action': 'Investigate root cause and allocate additional resources'
                })
            
            if latest['resolution_rate'] < 80:
                alerts.append({
                    'severity': 'MEDIUM',
                    'type': 'Low Resolution Rate',
                    'message': f"Resolution rate at {latest['resolution_rate']:.1f}% (Target: 80%)",
                    'action': 'Review resolution workflows and staff capacity'
                })
            
            if latest['blocks'] > df['blocks'].quantile(0.75):
                alerts.append({
                    'severity': 'HIGH',
                    'type': 'High Blockages',
                    'message': f"Blockages ({latest['blocks']}) above 75th percentile ({df['blocks'].quantile(0.75):.0f})",
                    'action': 'Schedule preventive maintenance sweep'
                })
            
            if latest['total_staff'] < df['total_staff'].mean() * 0.85:
                alerts.append({
                    'severity': 'MEDIUM',
                    'type': 'Understaffing',
                    'message': f"Staff count ({latest['total_staff']}) is 15% below average ({df['total_staff'].mean():.0f})",
                    'action': 'Consider temporary hiring or overtime'
                })
            
            if latest['revenue_efficiency'] < 0.9:
                alerts.append({
                    'severity': 'HIGH',
                    'type': 'Low Revenue Efficiency',
                    'message': f"Revenue/Cost ratio at {latest['revenue_efficiency']:.2f} (Target: >1.0)",
                    'action': 'Review billing efficiency and collection rates'
                })
            
            # Display alerts
            if alerts:
                for alert in alerts:
                    tone = "🔴" if alert['severity'] == 'HIGH' else "🟡"
                    st.markdown(f"### {tone} {alert['type']}")
                    
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.write(f"**Issue:** {alert['message']}")
                        st.write(f"**Recommended Action:** {alert['action']}")
                    with col2:
                        st.metric("Date", latest['date'])
                    
                    st.markdown("---")
            else:
                st.success("✅ All metrics within acceptable thresholds!")
    
    with tab2:
        with section_card("🔍 Machine Learning Anomaly Detection", "Isolation Forest flags outliers against historical patterns"):
            metric = st.selectbox("Select Metric to Analyze", [
                'complaints', 'blocks', 'sewer_revenue', 'opex', 
                'resolution_rate', 'total_staff'
            ])
            
            sensitivity = st.slider("Detection Sensitivity", 0.05, 0.2, 0.1, 0.05,
                                   help="Lower = more sensitive (more anomalies detected)")
            
            if st.button("🔍 Detect Anomalies", type="primary"):
                from sklearn.ensemble import IsolationForest
                
                with st.spinner("Analyzing data..."):
                    # Prepare data
                    X = df[[metric]].values
                    
                    # Use Isolation Forest
                    model = IsolationForest(contamination=sensitivity, random_state=42)
                    predictions = model.fit_predict(X)
                    
                    # Mark anomalies
                    df['is_anomaly'] = predictions == -1
                    anomalies = df[df['is_anomaly']]
                    
                    if len(anomalies) > 0:
                        st.warning(f"⚠️ Found {len(anomalies)} anomalies in {metric}")
                        
                        # Show anomaly table
                        st.dataframe(
                            anomalies[['date', metric, 'is_anomaly']].style.highlight_max(subset=[metric], color='#ffcccc'),
                            use_container_width=True
                        )
                        
                        # Visualize
                        normal = df[~df['is_anomaly']]
                        anomaly_fig = go.Figure()
                        anomaly_fig.add_trace(
                            go.Scatter(
                                x=normal['date'],
                                y=normal[metric],
                                mode="lines+markers",
                                name="Normal",
                                line=dict(color="#4A6CF7", width=2.2),
                                marker=dict(size=7)
                            )
                        )
                        anomaly_fig.add_trace(
                            go.Scatter(
                                x=anomalies['date'],
                                y=anomalies[metric],
                                mode="markers",
                                name="Anomaly",
                                marker=dict(
                                    color="#F43F5E",
                                    size=14,
                                    symbol="x",
                                    line=dict(color="#B91C1C", width=2)
                                )
                            )
                        )
                        anomaly_fig.update_layout(
                            title=f"Anomaly Detection: {metric.replace('_', ' ').title()}",
                            xaxis_title="Date",
                            yaxis_title=metric.replace('_', ' ').title(),
                            template="plotly_white",
                            hovermode="x unified",
                            margin=dict(l=40, r=20, t=60, b=60)
                        )
                        anomaly_fig.update_xaxes(tickangle=-45)
                        st.plotly_chart(anomaly_fig, use_container_width=True)
                        
                    else:
                        st.success(f"✅ No anomalies detected in {metric}")

# ===========================================
# PAGE 4: REPORTS
# ===========================================

elif page == "📄 Reports":
    st.markdown('<p class="main-header">📄 AI-Generated Reports</p>', unsafe_allow_html=True)
    st.markdown('<p class="main-subheader">Generate narrative insights directly from the AUDC dataset.</p>', unsafe_allow_html=True)
    
    if not st.session_state.api_configured:
        st.error("⚠️ Please enter your Gemini API key in the sidebar.")
        st.stop()
    
    with section_card("Report Builder", "Choose a month and narrative lens"):
        # Month selection
        col1, col2 = st.columns([3, 1])
        
        with col1:
            selected_month = st.selectbox("Select Month", df['date'].tolist()[::-1])
        
        with col2:
            report_type = st.radio("Report Type", ["Executive", "Technical"])
        
        if st.button("📄 Generate Report", type="primary"):
            with st.spinner("🤖 AI is generating your report..."):
                try:
                    month_data = df[df['date'] == selected_month].iloc[0]
                    
                    # Get previous month
                    all_dates = df['date'].tolist()
                    current_idx = all_dates.index(selected_month)
                    
                    if current_idx > 0:
                        prev_month = all_dates[current_idx - 1]
                        prev_data = df[df['date'] == prev_month].iloc[0]
                        
                        complaint_change = ((month_data['complaints'] - prev_data['complaints']) / prev_data['complaints']) * 100
                        revenue_change = ((month_data['sewer_revenue'] - prev_data['sewer_revenue']) / prev_data['sewer_revenue']) * 100
                    else:
                        complaint_change = 0
                        revenue_change = 0
                    
                    # Prepare summary
                    summary = f"""
    MONTH: {selected_month}
    
    KEY METRICS:
    - Complaints: {month_data['complaints']:.0f} ({complaint_change:+.1f}% vs previous month)
    - Resolution Rate: {month_data['resolution_rate']:.1f}%
    - Blockages: {month_data['blocks']:.0f}
    - Revenue: {month_data['sewer_revenue']:,.0f} CFA ({revenue_change:+.1f}% vs previous)
    - Operating Costs: {month_data['opex']:,.0f} CFA
    - Revenue Efficiency: {month_data['revenue_efficiency']:.2f}
    - Total Staff: {month_data['total_staff']:.0f}
    - Population Served: {month_data['propoor_popn']:,.0f}
    """
                    
                    if report_type == "Executive":
                        prompt = f"""Write an executive summary for Yaounde's Sanitation Department.
    
{summary}
    
Format:
1. **Executive Summary** (2-3 sentences) - Overall assessment
2. **Highlights** (3 bullet points) - What went well
3. **Concerns** (3 bullet points) - Issues needing attention
4. **Recommendations** (4 specific actions with priorities)
    
Use clear language, specific numbers, be constructive."""
                    
                    else:  # Technical
                        prompt = f"""Write a technical report for Yaounde's Sanitation Department.
    
{summary}
    
Format:
1. **Performance Metrics Analysis** (detailed breakdown)
2. **Operational Efficiency** (cost analysis, staffing levels)
3. **Technical Issues** (blockages, infrastructure)
4. **Data-Driven Recommendations** (with metrics)
    
Include specific numbers and technical details."""
                    
                    model = st.session_state.model
                    response = model.generate_content(prompt)
                    
                    # Display report
                    st.markdown("---")
                    st.markdown(f"## 📋 {report_type} Report - {selected_month}")
                    st.markdown(response.text)
                    st.markdown("---")
                    
                    # Download button
                    st.download_button(
                        label="⬇️ Download Report as Text",
                        data=response.text,
                        file_name=f"sanitation_report_{selected_month.replace(' ', '_')}.txt",
                        mime="text/plain"
                    )
                    
                except Exception as e:
                    st.error(f"Error generating report: {e}")

# ===========================================
# PAGE 5: ANALYTICS
# ===========================================

elif page == "📊 Analytics":
    st.markdown('<p class="main-header">📊 Advanced Analytics</p>', unsafe_allow_html=True)
    
    with section_card("🔍 Metric Comparison Tool", "Blend any two AUDC indicators for deeper analysis"):
        col1, col2 = st.columns(2)
        with col1:
            metric1 = st.selectbox("Primary Metric", df.columns.tolist(), index=4)
        with col2:
            metric2 = st.selectbox("Secondary Metric", df.columns.tolist(), index=8)
        
        # Visualization tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Time Series", "📊 Comparison", "🔍 Correlation", "📋 Statistics"])
        
        with tab1:
            metric1_fig = go.Figure()
            metric1_fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df[metric1],
                    mode="lines+markers",
                    name=metric1.replace('_', ' ').title(),
                    line=dict(color="#4A6CF7", width=3),
                    marker=dict(size=7)
                )
            )
            metric1_fig.update_layout(
                title=f"{metric1.replace('_', ' ').title()} Over Time",
                xaxis_title="Date",
                yaxis_title=metric1.replace('_', ' ').title(),
                template="plotly_white",
                hovermode="x unified",
                margin=dict(l=40, r=20, t=60, b=60)
            )
            metric1_fig.update_xaxes(tickangle=-45)
            st.plotly_chart(metric1_fig, use_container_width=True)
        
        with tab2:
            dual_fig = go.Figure()
            dual_fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df[metric1],
                    mode="lines+markers",
                    name=metric1.replace('_', ' ').title(),
                    line=dict(color="#4A6CF7", width=3),
                    marker=dict(size=7),
                    yaxis="y1"
                )
            )
            dual_fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df[metric2],
                    mode="lines+markers",
                    name=metric2.replace('_', ' ').title(),
                    line=dict(color="#7EA1FF", width=2.5),
                    marker=dict(size=7, symbol="square"),
                    yaxis="y2"
                )
            )
            dual_fig.update_layout(
                title="Dual Metric Comparison",
                xaxis=dict(title="Date", tickangle=-45),
                yaxis=dict(
                    title=metric1.replace('_', ' ').title(),
                    titlefont=dict(color="#4A6CF7"),
                    tickfont=dict(color="#4A6CF7")
                ),
                yaxis2=dict(
                    title=metric2.replace('_', ' ').title(),
                    titlefont=dict(color="#7EA1FF"),
                    tickfont=dict(color="#7EA1FF"),
                    overlaying="y",
                    side="right"
                ),
                template="plotly_white",
                hovermode="x unified",
                margin=dict(l=40, r=40, t=60, b=60),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(dual_fig, use_container_width=True)
        
        with tab3:
            corr = df[metric1].corr(df[metric2])
            z = np.polyfit(df[metric1], df[metric2], 1)
            p = np.poly1d(z)
            
            scatter_fig = go.Figure()
            scatter_fig.add_trace(
                go.Scatter(
                    x=df[metric1],
                    y=df[metric2],
                    mode="markers",
                    name="Data points",
                    marker=dict(
                        size=12,
                        color=list(range(len(df))),
                        colorscale="Blues",
                        showscale=True,
                        colorbar=dict(title="Time index")
                    ),
                    text=df['date'],
                    hovertemplate=f"{metric1.replace('_', ' ').title()}: %{{x:.2f}}<br>{metric2.replace('_', ' ').title()}: %{{y:.2f}}<br>Date: %{{text}}<extra></extra>"
                )
            )
            scatter_fig.add_trace(
                go.Scatter(
                    x=df[metric1],
                    y=p(df[metric1]),
                    mode="lines",
                    name="Trend",
                    line=dict(color="#1F3C88", width=3, dash="dash")
                )
            )
            scatter_fig.update_layout(
                title=f"Correlation: {metric1.replace('_', ' ').title()} vs {metric2.replace('_', ' ').title()} (ρ={corr:.3f})",
                xaxis_title=metric1.replace('_', ' ').title(),
                yaxis_title=metric2.replace('_', ' ').title(),
                template="plotly_white",
                margin=dict(l=40, r=20, t=60, b=60),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(scatter_fig, use_container_width=True)
        
        with tab4:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"### 📊 {metric1.replace('_', ' ').title()}")
                st.dataframe(df[metric1].describe().to_frame().style.format("{:.2f}"), use_container_width=True)
            
            with col2:
                st.markdown(f"### 📊 {metric2.replace('_', ' ').title()}")
                st.dataframe(df[metric2].describe().to_frame().style.format("{:.2f}"), use_container_width=True)

# ===========================================
# PAGE 6: ABOUT
# ===========================================

elif page == "ℹ️ About":
    st.markdown('<p class="main-header">ℹ️ About This Dashboard</p>', unsafe_allow_html=True)
    
    with section_card("About the Experience"):
        st.markdown("""
        ## 🚰 Yaounde Sanitation AI Dashboard
        
        This dashboard provides intelligent insights into sanitation service delivery in Yaounde, Cameroon. It is powered by the **AUDC sanitation dataset** and blends descriptive analytics with conversational AI.
        
        ### ✨ Features
        - **🏠 Dashboard:** Real-time overview of key performance indicators
        - **💬 AI Chatbot:** Natural language queries about data
        - **🚨 Alerts:** Automated detection of issues and anomalies
        - **📄 Reports:** AI-generated monthly summaries
        - **📊 Analytics:** Advanced data visualization and correlation analysis
        
        ### 🛠️ Technologies Used
        - Streamlit
        - Google Gemini
        - Pandas & NumPy
        - Plotly
        - Scikit-learn
        
        ### 📊 Data Coverage
        January 2020 – December 2024 metrics:
        - Service complaints and resolution rates
        - Sewer blockages and maintenance
        - Revenue and operating costs
        - Staffing levels
        - Pro-poor population served
        
        ---
        **Version:** 1.0.0 · **Last Updated:** November 2024 · **Built with:** ❤️ and AI
        """)
    
    # Show sample data
    with section_card("Sample of the AUDC Dataset"):
        with st.expander("📋 View Sample Data"):
            st.dataframe(df.head(10), use_container_width=True)
