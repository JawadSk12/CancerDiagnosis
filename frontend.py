import streamlit as st
import joblib
import re
import numpy as np
from scipy.sparse import hstack
import pandas as pd
from nltk.corpus import stopwords
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# ============================
# PAGE CONFIGURATION
# ============================
st.set_page_config(
    page_title="AI Cancer Mutation Classifier",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================
# CUSTOM CSS STYLING
# ============================
st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main background - dark theme */
    .main {
        background-color: #0a0a0a;
        color: #ffffff;
    }
    
    /* Remove default padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Header styling */
    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
        font-weight: 600;
    }
    
    /* Card-like containers */
    div[data-testid="stForm"] {
        background: #1a1a1a;
        padding: 2.5rem;
        border-radius: 16px;
        border: 1px solid #2a2a2a;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
    }
    
    /* Input fields styling - light background for contrast */
    .stTextInput > div > div > input {
        background-color: #f5f5f5 !important;
        border: 2px solid #e0e0e0 !important;
        border-radius: 10px !important;
        padding: 12px 16px !important;
        font-size: 15px !important;
        color: #1a1a1a !important;
        transition: all 0.3s ease;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.2) !important;
        background-color: #ffffff !important;
    }
    
    .stTextArea > div > div > textarea {
        background-color: #f5f5f5 !important;
        border: 2px solid #e0e0e0 !important;
        border-radius: 10px !important;
        padding: 12px 16px !important;
        font-size: 15px !important;
        color: #1a1a1a !important;
        transition: all 0.3s ease;
    }
    
    .stTextArea > div > div > textarea:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.2) !important;
        background-color: #ffffff !important;
    }
    
    /* Label styling */
    .stTextInput label, .stTextArea label {
        color: #ffffff !important;
        font-weight: 500 !important;
        font-size: 14px !important;
        margin-bottom: 8px !important;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 32px !important;
        font-size: 16px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6) !important;
    }
    
    /* Form submit button specific */
    button[kind="formSubmit"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    }
    
    /* Success/Error messages */
    .stSuccess, .stError, .stWarning, .stInfo {
        border-radius: 10px;
        padding: 1rem;
        border: none;
    }
    
    .stSuccess {
        background-color: #1a3a1a;
        color: #4ade80;
    }
    
    .stError {
        background-color: #3a1a1a;
        color: #f87171;
    }
    
    .stWarning {
        background-color: #3a2a1a;
        color: #fbbf24;
    }
    
    .stInfo {
        background-color: #1a2a3a;
        color: #60a5fa;
    }
    
    /* Metrics styling */
    div[data-testid="stMetric"] {
        background-color: #1a1a1a;
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #2a2a2a;
    }
    
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: bold;
        color: #667eea !important;
    }
    
    div[data-testid="stMetricLabel"] {
        color: #a0a0a0 !important;
        font-size: 0.9rem;
    }
    
    /* Sidebar styling - dark theme */
    section[data-testid="stSidebar"] {
        background-color: #667eea;
    }
    
    section[data-testid="stSidebar"] > div {
        background-color: #667eea;
    }
    
    /* Sidebar text */
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label {
        color: #ffffff !important;
    }
    
    /* Radio buttons in sidebar */
    section[data-testid="stSidebar"] .stRadio > label {
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #ffffff !important;
    }
    
    /* Table styling */
    .dataframe {
        background-color: #1a1a1a !important;
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid #2a2a2a !important;
    }
    
    .dataframe th {
        background-color: #2a2a2a !important;
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    
    .dataframe td {
        background-color: #1a1a1a !important;
        color: #e0e0e0 !important;
        border-color: #2a2a2a !important;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #1a1a1a !important;
        border-radius: 10px;
        font-weight: 600;
        color: #ffffff !important;
        border: 1px solid #2a2a2a;
    }
    
    .streamlit-expanderContent {
        background-color: #1a1a1a;
        border: 1px solid #2a2a2a;
        border-top: none;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #1a1a1a;
        color: #a0a0a0;
        border-radius: 8px;
        padding: 10px 20px;
        border: 1px solid #2a2a2a;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #667eea;
        color: #ffffff;
    }
    
    /* Plotly chart background */
    .js-plotly-plot {
        background-color: #1a1a1a !important;
        border-radius: 12px;
        border: 1px solid #2a2a2a;
    }
    
    /* Remove Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Animation for cards */
    @keyframes fadeIn {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .element-container {
        animation: fadeIn 0.5s ease-out;
    }
    
    /* Horizontal rule */
    hr {
        border-color: #2a2a2a;
        margin: 2rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# ============================
# LOAD MODEL & VECTORIZERS
# ============================
@st.cache_resource
def load_resources():
    try:
        model = joblib.load("final_lr_model.pkl")
        gene_vectorizer = joblib.load("gene_vectorizer.pkl")
        variation_vectorizer = joblib.load("variation_vectorizer.pkl")
        text_vectorizer = joblib.load("text_vectorizer.pkl")
        return model, gene_vectorizer, variation_vectorizer, text_vectorizer, None
    except Exception as e:
        return None, None, None, None, str(e)

model, gene_vectorizer, variation_vectorizer, text_vectorizer, error = load_resources()

# ============================
# PREPROCESSING FUNCTIONS
# ============================
try:
    stop_words = set(stopwords.words('english'))
except:
    stop_words = set()

def nlp_preprocessing(total_text):
    if type(total_text) is not int and total_text:
        string = ""
        total_text = re.sub('[^a-zA-Z0-9\n]', ' ', total_text)
        total_text = re.sub(r'\s+', ' ', total_text)
        total_text = total_text.lower()
        for word in total_text.split():
            if word not in stop_words:
                string += word + " "
        return string.strip()
    return ""

def predict_mutation(gene, variation, text=""):
    """Main prediction function"""
    gene_proc = gene.lower()
    variation_proc = variation.lower()
    
    # Combine gene and variation with text if provided
    combined_text = f"{gene} {variation}"
    if text:
        combined_text += f" {text}"
    
    text_proc = nlp_preprocessing(combined_text)
    
    # Transform features
    gene_feat = gene_vectorizer.transform([gene_proc])
    var_feat = variation_vectorizer.transform([variation_proc])
    text_feat = text_vectorizer.transform([text_proc])
    
    # Combine features
    from sklearn.preprocessing import normalize
    text_feat = normalize(text_feat, axis=0)
    x = hstack([gene_feat, var_feat, text_feat]).tocsr()
    
    # Predict
    pred_class = model.predict(x)[0]
    pred_proba = model.predict_proba(x)[0]
    
    # Get feature importance
    gene_features = gene_vectorizer.get_feature_names_out()
    variation_features = variation_vectorizer.get_feature_names_out()
    text_features = text_vectorizer.get_feature_names_out()
    text_words = set(text_proc.split())
    
    coefs = model.estimator.coef_[pred_class-1]
    n_gene = len(gene_features)
    n_var = len(variation_features)
    n_text = len(text_features)
    
    # Collect all features with importance
    feature_data = []
    for idx in range(len(coefs)):
        if idx < n_gene:
            present = (gene_features[idx] == gene_proc)
            feature_data.append({
                "Type": "Gene",
                "Feature": gene_features[idx],
                "Present": present,
                "Importance": coefs[idx],
                "Abs_Importance": abs(coefs[idx])
            })
        elif idx < n_gene + n_var:
            v_idx = idx - n_gene
            present = (variation_features[v_idx] == variation_proc)
            feature_data.append({
                "Type": "Variation",
                "Feature": variation_features[v_idx],
                "Present": present,
                "Importance": coefs[v_idx],
                "Abs_Importance": abs(coefs[v_idx])
            })
        else:
            t_idx = idx - n_gene - n_var
            if t_idx < n_text:
                word = text_features[t_idx]
                present = word in text_words
                feature_data.append({
                    "Type": "Text",
                    "Feature": word,
                    "Present": present,
                    "Importance": coefs[idx],
                    "Abs_Importance": abs(coefs[idx])
                })
    
    # Sort by absolute importance
    feature_df = pd.DataFrame(feature_data)
    feature_df = feature_df.sort_values('Abs_Importance', ascending=False)
    
    return pred_class, pred_proba, feature_df

# ============================
# SIDEBAR
# ============================
with st.sidebar:
    st.markdown("# 🧬 Navigation")
    st.markdown("---")
    
    page = st.radio(
        "Choose Mode",
        ["🔍 Single Prediction", "ℹ️ About"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("### 📋 Quick Guide")
    st.markdown("""
    **Gene**: e.g., BRCA1, TP53, EGFR
    
    **Variation**: e.g., Truncating Mutations, W802*
    
    **Text**: Additional clinical text (optional)
    """)
    
    st.markdown("---")
    st.markdown("### 📈 Model Info")
    if model is not None:
        st.success("✅ Model Loaded")
        st.info(f"Classes: 1-9")
    else:
        st.error("❌ Model Not Loaded")
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: white;'>
        <small>Powered by AI & ML<br>Version 1.0</small>
    </div>
    """, unsafe_allow_html=True)

# ============================
# MAIN CONTENT
# ============================

if error:
    st.error(f"❌ Error loading model: {error}")
    st.stop()

# Header
st.markdown("""
    <div style='text-align: center; padding: 2rem 0;'>
        <h1 style='font-size: 3rem; margin-bottom: 0.5rem;'>🧬 AI Cancer Mutation Classifier</h1>
        <p style='font-size: 1.2rem; color: #a0a0a0;'>
            Advanced Machine Learning for Precision Oncology
        </p>
    </div>
""", unsafe_allow_html=True)

# ============================
# SINGLE PREDICTION PAGE
# ============================
if page == "🔍 Single Prediction":
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 🔬 Enter Mutation Details")
        
        with st.form("prediction_form", clear_on_submit=False):
            gene = st.text_input(
                "🧬 Gene Name",
                placeholder="e.g., BRCA1, TP53, EGFR",
                help="Enter the gene name associated with the mutation"
            )
            
            variation = st.text_input(
                "🔀 Variation",
                placeholder="e.g., Truncating Mutations, W802*",
                help="Enter the specific variation or mutation type"
            )
            
            text = st.text_area(
                "📝 Additional Clinical Text (Optional)",
                placeholder="Enter any additional clinical notes or literature text...",
                height=150,
                help="Optional: Add clinical context or literature excerpt"
            )
            
            col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
            with col_btn1:
                submit = st.form_submit_button("🚀 Predict", use_container_width=True)
            with col_btn2:
                clear = st.form_submit_button("🧹 Clear", use_container_width=True)
        
        if clear:
            st.rerun()
        
        if submit:
            if not gene or not variation:
                st.warning("⚠️ Please enter both Gene and Variation!")
            elif not re.match(r"^[A-Za-z0-9_\-\*]+$", gene.strip()):
                st.error("❌ Invalid gene name format!")
            elif not re.match(r"^[A-Za-z0-9_\-\* ]+$", variation.strip()):
                st.error("❌ Invalid variation format!")
            else:
                with st.spinner("🔄 Analyzing mutation..."):
                    try:
                        pred_class, pred_proba, feature_df = predict_mutation(gene, variation, text)
                        
                        # Store in session state
                        st.session_state.prediction_result = {
                            'class': pred_class,
                            'proba': pred_proba,
                            'features': feature_df,
                            'gene': gene,
                            'variation': variation,
                            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        }
                    except Exception as e:
                        st.error(f"❌ Prediction error: {str(e)}")
    
    with col2:
        st.markdown("### 💡 Example Cases")
        
        examples = [
            {"gene": "BRCA1", "var": "Truncating Mutations", "class": "1"},
            {"gene": "TP53", "var": "R175H", "class": "7"},
            {"gene": "EGFR", "var": "L858R", "class": "5"},
        ]
        
        for i, ex in enumerate(examples):
            with st.expander(f"Example {i+1}: {ex['gene']} - {ex['var']}"):
                st.markdown(f"""
                **Gene:** `{ex['gene']}`  
                **Variation:** `{ex['var']}`  
                **Expected Class:** {ex['class']}
                """)
    
    # Display results if available
    if 'prediction_result' in st.session_state:
        result = st.session_state.prediction_result
        
        st.markdown("---")
        st.markdown("## 📊 Prediction Results")
        
        # Result header
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🎯 Predicted Class", f"Class {result['class']}")
        with col2:
            confidence = result['proba'][result['class']-1] * 100
            st.metric("📈 Confidence", f"{confidence:.1f}%")
        with col3:
            st.metric("⏰ Timestamp", result['timestamp'].split()[1])
        
        # Probability distribution
        st.markdown("### 📊 Class Probability Distribution")
        
        fig = go.Figure(data=[
            go.Bar(
                x=[f"Class {i+1}" for i in range(len(result['proba']))],
                y=result['proba'],
                marker=dict(
                    color=result['proba'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Probability")
                ),
                text=[f"{p:.2%}" for p in result['proba']],
                textposition='auto',
            )
        ])
        
        fig.update_layout(
            title="Probability for Each Class",
            xaxis_title="Class",
            yaxis_title="Probability",
            height=400,
            template="plotly_dark",
            showlegend=False,
            paper_bgcolor='#1a1a1a',
            plot_bgcolor='#1a1a1a',
            font=dict(color='#ffffff')
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance
        st.markdown("### 🔍 Top Contributing Features")
        
        tab1, tab2, tab3 = st.tabs(["📋 Table View", "📊 Chart View", "🔬 Detailed Analysis"])
        
        with tab1:
            top_features = result['features'].head(20).copy()
            top_features['Present'] = top_features['Present'].map({True: '✅', False: '❌'})
            top_features['Importance'] = top_features['Importance'].round(4)
            
            st.dataframe(
                top_features[['Type', 'Feature', 'Present', 'Importance']],
                use_container_width=True,
                hide_index=True
            )
        
        with tab2:
            top_20 = result['features'].head(20)
            
            fig2 = go.Figure(data=[
                go.Bar(
                    x=top_20['Abs_Importance'],
                    y=top_20['Feature'],
                    orientation='h',
                    marker=dict(
                        color=top_20['Importance'],
                        colorscale='RdBu',
                        showscale=True,
                        colorbar=dict(title="Impact")
                    ),
                    text=[f"{imp:.3f}" for imp in top_20['Importance']],
                    textposition='auto',
                )
            ])
            
            fig2.update_layout(
                title="Feature Importance (Top 20)",
                xaxis_title="Absolute Importance",
                yaxis_title="Feature",
                height=600,
                template="plotly_dark",
                showlegend=False,
                paper_bgcolor='#1a1a1a',
                plot_bgcolor='#1a1a1a',
                font=dict(color='#ffffff')
            )
            
            st.plotly_chart(fig2, use_container_width=True)
        
        with tab3:
            st.markdown("#### 📊 Feature Type Distribution")
            
            type_counts = result['features'].head(20)['Type'].value_counts()
            
            fig3 = go.Figure(data=[
                go.Pie(
                    labels=type_counts.index,
                    values=type_counts.values,
                    hole=0.4,
                    marker=dict(colors=['#667eea', '#764ba2', '#f093fb'])
                )
            ])
            
            fig3.update_layout(
                title="Top 20 Features by Type",
                height=400,
                template="plotly_dark",
                paper_bgcolor='#1a1a1a',
                plot_bgcolor='#1a1a1a',
                font=dict(color='#ffffff')
            )
            
            st.plotly_chart(fig3, use_container_width=True)
            
            st.markdown("#### ✅ Present Features")
            present_features = result['features'][result['features']['Present'] == True].head(10)
            if not present_features.empty:
                st.dataframe(
                    present_features[['Type', 'Feature', 'Importance']],
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("No features from input found in top contributors")

# ============================
# ABOUT PAGE
# ============================
else:
    st.markdown("### ℹ️ About This Application")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### 🎯 Purpose
        This AI-powered system classifies cancer genetic mutations into 9 distinct classes 
        based on gene names, variations, and clinical text data.
        
        #### 🤖 Technology Stack
        - **Model**: Logistic Regression with SGD
        - **Features**: TF-IDF Vectorization
        - **Calibration**: Sigmoid Calibration
        - **Framework**: Scikit-learn, Streamlit
        
        #### 📊 Model Performance
        - Multi-class classification (Classes 1-9)
        - Calibrated probability estimates
        - Feature importance visualization
        """)
    
    with col2:
        st.markdown("""
        #### 🔬 Input Requirements
        - **Gene**: Gene name (e.g., BRCA1, TP53)
        - **Variation**: Mutation type (e.g., W802*)
        - **Text**: Optional clinical context
        
        #### 💡 Use Cases
        - Clinical decision support
        - Research analysis
        - Mutation classification
        - Literature-based prediction
        
        #### ⚠️ Disclaimer
        This tool is for research and clinical decision support only. 
        Always consult with medical professionals for diagnosis and treatment.
        """)
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; padding: 2rem; background: #1a1a1a; border-radius: 10px; border: 1px solid #2a2a2a;'>
        <h3 style='color: #ffffff;'>🏥 For Medical Professionals Only</h3>
        <p style='color: #a0a0a0;'>This system assists in understanding genetic mutations but should not replace clinical judgment.</p>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; padding: 1rem; color: #a0a0a0;'>
        <p>🧬 AI Cancer Mutation Classifier | Powered by Machine Learning</p>
        <small>© 2024 | Built with Streamlit & Scikit-learn</small>
    </div>
""", unsafe_allow_html=True)