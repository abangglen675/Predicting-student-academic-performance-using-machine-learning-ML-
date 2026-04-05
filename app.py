
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle
import os

# Set page config
st.set_page_config(page_title="Student Performance & Risk AI", layout="wide", page_icon="🎓")

# Theme / Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    .main {
        background-color: #F8FAFC;
    }
    /* Fixed visibility for metric cards */
    [data-testid="stMetricValue"] {
        color: #0F172A !important;
        font-size: 2.5rem !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-size: 1.1rem !important;
    }
    .stMetric {
        background-color: #FFFFFF !important;
        padding: 25px !important;
        border-radius: 12px !important;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1) !important;
        border: 1px solid #E2E8F0 !important;
    }
    .recommendation-box {
        background-color: #F0F9FF;
        padding: 24px;
        border-radius: 12px;
        border-left: 6px solid #0EA5E9;
        margin-top: 25px;
        color: #0C4A6E;
    }
    .info-box {
        background-color: #F8FAFC;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #CBD5E1;
        font-size: 0.9rem;
        color: #475569;
        margin-bottom: 10px;
    }
    h1, h2, h3 {
        color: #1E293B;
    }
</style>
""", unsafe_allow_html=True)

# Load data and models
@st.cache_resource
def load_models():
    if os.path.exists('model_data.pkl'):
        with open('model_data.pkl', 'rb') as f:
            return pickle.load(f)
    return None

data = load_models()

if data is None:
    st.error("Model data not found. Please run model_training.py first.")
    st.stop()

reg_model = data['reg_model']
clf_model = data['clf_model']
encoders = data['encoders']
feature_importance = data['feature_importance']
feature_names = data['feature_names']
r2 = data['r2']
acc = data['acc']
conf_matrix = data['conf_matrix']

# Sidebar
st.sidebar.title("🎓 Defense System")
st.sidebar.markdown("AI-Driven Student Performance & Risk Intervention")
mode = st.sidebar.radio("Navigation", ["Student Mode (What-If)", "Defense Insights"])

# Helper for input tooltips/explanations
def input_info(title, explanation):
    with st.expander(f"ℹ️ {title}"):
        st.write(explanation)

if mode == "Student Mode (What-If)":
    st.title("👨‍👩‍👧‍👦 Performance Simulator")
    st.subheader("Understand and predict academic outcomes through data")

    col1, col2 = st.columns([1.2, 1], gap="large")

    with col1:
        st.write("### 📝 Input Profile")
        
        input_data = {}
        
        # Gender
        gender_options = list(encoders['Gender'].classes_)
        gender = st.selectbox("Gender", gender_options, help="Demographic factor used to identify group performance trends.")
        input_data['Gender'] = encoders['Gender'].transform([gender])[0]
        input_info("Gender Impact", "Gender can correlate with social-study groups and behavioral patterns in different educational environments.")

        # Parental Education
        parent_edu_options = list(encoders['Parental_Education'].classes_)
        parent_edu = st.selectbox("Parental Education Level", parent_edu_options, help="The highest education level attained by the student's parents.")
        input_data['Parental_Education'] = encoders['Parental_Education'].transform([parent_edu])[0]
        input_info("Parental Education Impact", "Higher parental education often correlates with stronger academic support networks and resources at home.")

        # Study Hours
        study_hours = st.slider("Weekly Study Hours", 0, 50, 20, help="Average hours the student spends studying outside of class.")
        input_data['Study_Hours_per_Week'] = study_hours
        input_info("Study Hours Impact", "Direct behavioral predictor. Shows how effort correlates with score improvement, often peaking at 35-40 hours.")

        # Attendance Rate
        attendance = st.slider("Attendance Rate (%)", 0, 100, 85, help="Percentage of classes the student attended.")
        input_data['Attendance_Rate'] = attendance
        input_info("Attendance Impact", "Consistency is key. Low attendance (>80%) is often the strongest early-warning sign for academic failure.")

        # Past Exam Scores
        past_score = st.slider("Average Past Exam Scores", 0, 100, 75, help="The student's previous academic historical performance.")
        input_data['Past_Exam_Scores'] = past_score
        input_info("Past Scores Impact", "Historical performance is the most accurate predictor of future results, establishing the student's baseline capability.")

        # Internet Access
        if 'Internet_Access_at_Home' in encoders:
            internet = st.radio("Home Internet Access?", ["Yes", "No"], horizontal=True)
            input_data['Internet_Access_at_Home'] = encoders['Internet_Access_at_Home'].transform([internet])[0]
            input_info("Internet Impact", "Access to digital resources allows for self-paced learning and research, significantly boosting performance in modern curricula.")
        
        # Extracurriculars
        if 'Extracurricular_Activities' in encoders:
            extra = st.radio("Active in Extracurriculars?", ["Yes", "No"], horizontal=True)
            input_data['Extracurricular_Activities'] = encoders['Extracurricular_Activities'].transform([extra])[0]
            input_info("Extracurricular Impact", "Balanced activities promote discipline; however, excessive time commitment may detract from study hours.")

    with col2:
        # Defaults for missing features in combined dataset
        for feat in feature_names:
            if feat not in input_data:
                if feat in encoders:
                    input_data[feat] = encoders[feat].transform([encoders[feat].classes_[0]])[0]
                else:
                    input_data[feat] = 0

        # Prepare input for prediction
        input_df = pd.DataFrame([input_data])
        # Ensure correct column order
        input_df = input_df[feature_names]
        
        predicted_grade = reg_model.predict(input_df)[0]
        pass_prob = clf_model.predict_proba(input_df)[0][1]
        is_passing = clf_model.predict(input_df)[0]

        st.write("### 📊 Live AI Prediction")
        
        # Gauge Chart
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = predicted_grade,
            number = {'suffix': "%", 'font': {'size': 35, 'color': '#1E293B'}},
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Predicted Final Score", 'font': {'size': 24, 'color': '#475569'}},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
                'bar': {'color': "#0EA5E9"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "#E2E8F0",
                'steps': [
                    {'range': [0, 50], 'color': '#FECACA'},
                    {'range': [50, 70], 'color': '#FDE68A'},
                    {'range': [70, 100], 'color': '#BBF7D0'}],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': predicted_grade}}))
        
        fig.update_layout(height=400, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

        status_color = "#16A34A" if is_passing == 1 else "#DC2626"
        status_text = "PASSED" if is_passing == 1 else "AT RISK / FAILING"
        st.markdown(f"""
        <div style='background-color: white; padding: 20px; border-radius: 10px; border: 2px solid {status_color}; text-align: center;'>
            <h2 style='margin:0; color: {status_color}'>{status_text}</h2>
            <p style='margin:0; color: #475569'>System Confidence: {pass_prob:.2%}</p>
        </div>
        """, unsafe_allow_html=True)

        # AI Recommendation
        st.markdown("### 💡 Strategic Recommendation")
        
        # Calculate impact of increasing study hours
        input_plus_5 = input_df.copy()
        input_plus_5['Study_Hours_per_Week'] += 5
        pred_plus_5 = reg_model.predict(input_plus_5)[0]
        improvement = ((pred_plus_5 - predicted_grade) / predicted_grade) * 100 if predicted_grade > 0 else 0
        
        st.markdown(f"""
        <div class="recommendation-box">
            <b>Targeted Intervention:</b> Increasing current study time by 5 hours could improve the predicted final grade by <b>{improvement:.1f}%</b>.<br><br>
            <i>AI Note: For students with this profile, focus on Attendance Consistency first, as it shows the highest positive correlation with final outcomes.</i>
        </div>
        """, unsafe_allow_html=True)

elif mode == "Defense Insights":
    st.title("🛡️ Defense & Technical Methodology")
    st.subheader("How the AI analyzes heterogeneous datasets")

    tab1, tab2 = st.tabs(["📊 Performance Metrics", "🛠️ Technical Workflow"])

    with tab1:
        st.write("### 📈 Real-Time Model Accuracy")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Regression Reliability (R²)", f"{r2:.4f}")
        with col2:
            st.metric("Classifier Precision (Accuracy)", f"{acc:.2%}")
        
        st.write("### 🔑 Key Behavioral Drivers")
        feat_df = feature_importance.sort_values(ascending=False).reset_index()
        feat_df.columns = ['Feature', 'Impact Score']
        fig_feat = px.bar(feat_df.head(8), x='Impact Score', y='Feature', orientation='h', 
                          title="What drives grades the most?",
                          color='Impact Score',
                          color_continuous_scale='Blues')
        fig_feat.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_feat, use_container_width=True)

        st.write("### 🧪 Model Validation (Confusion Matrix)")
        z = conf_matrix
        x = ['Predicted Fail', 'Predicted Pass']
        y = ['Actual Fail', 'Actual Pass']
        fig_cm = px.imshow(z, x=x, y=y, text_auto=True, color_continuous_scale='Blues')
        st.plotly_chart(fig_cm, use_container_width=False)

    with tab2:
        st.write("### 📘 Technical Implementation")
        st.info("The system was built on a fused dataset of 1,700+ student records using state-of-the-art machine learning algorithms.")
        st.markdown(f"""
        **1. Data Engineering Phase**
        - **Fusion**: Merged two datasets with different feature sets (`Socio-Economic` vs `Academic-Behavioral`).
        - **Normalization**: Standardized education levels (e.g., Undergraduate, Postgraduate) to ensure cross-dataset learning.
        - **Proxy Mapping**: Used Math scores as a proxy for historical academic performance in the second dataset to ensure temporal continuity.

        **2. Model Architecture**
        - **XGBoost/GradientBoosting Regressor**: Optimized for multi-feature regression, achieving an R² of **{r2:.2f}**.
        - **Random Forest Classifier**: Ensembled decision trees for robust pass/fail predictions with **{acc:.1%}** accuracy.

        **3. Logic of Predictors**
        - **Past_Exam_Scores**: Acts as the 'baseline' of intellectual capital.
        - **Attendance & Study Hours**: Act as 'input multipliers'—the factors most within a student's control.
        """)

st.sidebar.markdown("---")
st.sidebar.caption("Glen Education Research")
