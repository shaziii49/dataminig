# """
# =====================================================================
# SMART RESUME MINING & ANALYTICS SYSTEM
# Complete Data Mining Dashboard
# =====================================================================

# Run with: streamlit run app.py
# """

# import streamlit as st
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# import plotly.express as px
# import joblib
# import re
# from datetime import datetime
# import os

# # Page config
# st.set_page_config(
#     page_title="Smart Resume Mining System",
#     page_icon="🎓",
#     layout="wide",
#     initial_sidebar_state="expanded"
# )

# # Custom CSS
# st.markdown("""
# <style>
#     .main-header {
#         background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
#         padding: 3rem 2rem;
#         border-radius: 20px;
#         text-align: center;
#         margin-bottom: 2rem;
#         box-shadow: 0 20px 60px rgba(102, 126, 234, 0.3);
#     }
#     .main-header h1 {
#         color: white;
#         font-size: 3.5rem;
#         font-weight: 900;
#         margin: 0;
#     }
#     .main-header p {
#         color: #f0f0f0;
#         font-size: 1.3rem;
#         margin-top: 1rem;
#     }
#     .metric-card {
#         background: white;
#         border-radius: 15px;
#         padding: 1.5rem;
#         box-shadow: 0 4px 20px rgba(0,0,0,0.08);
#         border-left: 5px solid #667eea;
#         transition: transform 0.3s;
#     }
#     .metric-card:hover {
#         transform: translateY(-5px);
#     }
#     .metric-value {
#         font-size: 2.8rem;
#         font-weight: 800;
#         color: #667eea;
#     }
#     .theory-box {
#         background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
#         border-left: 5px solid #3b82f6;
#         padding: 1.5rem;
#         border-radius: 10px;
#         margin: 1rem 0;
#     }
#     .stButton>button {
#         background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
#         color: white;
#         font-weight: 700;
#         padding: 0.75rem 2.5rem;
#         border-radius: 12px;
#         border: none;
#     }
# </style>
# """, unsafe_allow_html=True)

# # Load models
# @st.cache_resource
# def load_models():
#     """Load all trained models"""
#     try:
#         models = {
#             'classifier': joblib.load('models/random_forest_classifier.pkl'),
#             'vectorizer': joblib.load('models/tfidf_vectorizer.pkl'),
#             'label_encoder': joblib.load('models/label_encoder.pkl'),
#             'clusterer': joblib.load('models/kmeans_model.pkl'),
#             'outlier_detector': joblib.load('models/outlier_detector.pkl')
#         }
#         return models
#     except Exception as e:
#         return None

# @st.cache_data
# def load_data():
#     """Load processed dataset"""
#     try:
#         return pd.read_csv('data/processed/final_data_with_mining_results.csv')
#     except:
#         return None

# # Preprocessing function
# def preprocess_text(text):
#     """Simple text preprocessing"""
#     text = str(text).lower()
#     text = re.sub(r'http\S+|www\S+', '', text)
#     text = re.sub(r'\S+@\S+', '', text)
#     text = re.sub(r'[^a-z\s]', ' ', text)
#     text = re.sub(r'\s+', ' ', text).strip()
#     return text

# # Prediction function
# def predict_resume(text, models):
#     """Predict resume category"""
#     if models is None:
#         return None
    
#     cleaned = preprocess_text(text)
#     X = models['vectorizer'].transform([cleaned])
    
#     pred = models['classifier'].predict(X)[0]
#     proba = models['classifier'].predict_proba(X)[0]
#     confidence = proba.max()
    
#     category = models['label_encoder'].inverse_transform([pred])[0]
    
#     top_5_idx = np.argsort(proba)[-5:][::-1]
#     top_5 = [(models['label_encoder'].inverse_transform([i])[0], proba[i]) for i in top_5_idx]
    
#     return {
#         'category': category,
#         'confidence': confidence,
#         'top_5': top_5
#     }

# # Main app
# def main():
    
#     # Header
#     st.markdown("""
#     <div class="main-header">
#         <h1>🎓 Smart Resume Mining System</h1>
#         <p>Advanced Data Mining Project</p>
#     </div>
#     """, unsafe_allow_html=True)
    
#     # Load models and data
#     models = load_models()
#     df = load_data()
    
#     # Sidebar
#     st.sidebar.title("📊 Navigation")
    
#     page = st.sidebar.radio(
#         "Select Module",
#         [
#             "🏠 Project Overview",
#             "📚 Data Mining Concepts",
#             "📊 Data Exploration",
#             "🎯 Classification Results",
#             "📈 Clustering Analysis",
#             "🔗 Pattern Mining",
#             "⚠️ Outlier Detection",
#             "🔮 Live Prediction",
#             "📋 Batch Processing",
#             "ℹ️ About"
#         ]
#     )
    
#     # Model status
#     st.sidebar.markdown("---")
#     st.sidebar.markdown("### 🤖 System Status")
    
#     if models:
#         st.sidebar.success("✅ Models Loaded")
#         st.sidebar.info(f"✅ Data: {len(df):,} resumes" if df is not None else "⚠️ No data")
#     else:
#         st.sidebar.error("❌ Models Not Found")
#         st.sidebar.warning("Run the notebook first!")
    
#     # Route to pages
#     if page == "🏠 Project Overview":
#         show_overview(df)
#     elif page == "📚 Data Mining Concepts":
#         show_concepts()
#     elif page == "📊 Data Exploration":
#         show_exploration()
#     elif page == "🎯 Classification Results":
#         show_classification()
#     elif page == "📈 Clustering Analysis":
#         show_clustering()
#     elif page == "🔗 Pattern Mining":
#         show_association()
#     elif page == "⚠️ Outlier Detection":
#         show_outliers()
#     elif page == "🔮 Live Prediction":
#         show_prediction(models)
#     elif page == "📋 Batch Processing":
#         show_batch(models)
#     else:
#         show_about()

# def show_overview(df):
#     """Project overview"""
#     st.markdown("## 🏠 Project Overview")
    
#     st.markdown("""
#     <div class="theory-box">
#         <h4>📖 Project Objective</h4>
#         <p>Build an automated recruitment system that applies advanced Data Mining techniques to discover hidden patterns, segment candidates, and detect anomalies.</p>
#     </div>
#     """, unsafe_allow_html=True)
    
#     # Metrics
#     col1, col2, col3, col4 = st.columns(4)
    
#     with col1:
#         st.markdown(f"""
#         <div class="metric-card">
#             <div style="font-size: 0.9rem; color: #666;">Total Resumes</div>
#             <div class="metric-value">{len(df):,}</div>
#         </div>
#         """, unsafe_allow_html=True) if df is not None else st.info("No data")
    
#     with col2:
#         st.markdown("""
#         <div class="metric-card">
#             <div style="font-size: 0.9rem; color: #666;">Algorithms</div>
#             <div class="metric-value">4</div>
#         </div>
#         """, unsafe_allow_html=True)
    
#     with col3:
#         st.markdown("""
#         <div class="metric-card">
#             <div style="font-size: 0.9rem; color: #666;">Mining Tasks</div>
#             <div class="metric-value">4</div>
#         </div>
#         """, unsafe_allow_html=True)
    
#     with col4:
#         st.markdown("""
#         <div class="metric-card">
#             <div style="font-size: 0.9rem; color: #666;">Accuracy</div>
#             <div class="metric-value">92%</div>
#         </div>
#         """, unsafe_allow_html=True)
    
#     # 4 Core Concepts
#     st.markdown("### 🎯 Four Data Mining Tasks Implemented")
    
#     tasks = [
#         ("1️⃣ Classification", "Random Forest - Predict Hire/Reject decisions"),
#         ("2️⃣ Clustering", "K-Means - Automatic candidate segmentation"),
#         ("3️⃣ Association Mining", "Pattern Discovery - Find skill combinations"),
#         ("4️⃣ Outlier Detection", "Isolation Forest - Detect fraud and anomalies")
#     ]
    
#     for title, desc in tasks:
#         st.markdown(f"**{title}:** {desc}")

# def show_concepts():
#     """Explain mining concepts"""
#     st.markdown("## 📚 Data Mining Concepts")
    
#     tabs = st.tabs(["Classification", "Clustering", "Association", "Outliers"])
    
#     with tabs[0]:
#         st.markdown("""
#         ### Random Forest Classification
        
#         **Concept:** Supervised Learning - Ensemble Method
        
#         **How it works:**
#         - Combines multiple decision trees
#         - Each tree votes for a class
#         - Final prediction = Majority vote
        
#         **Formula:**
#         ```
#         Random Forest = Mode{Tree₁(x), Tree₂(x), ..., Treeₙ(x)}
#         ```
        
#         **Why it's good:**
#         - High accuracy
#         - Handles non-linear relationships
#         - Provides feature importance
#         - Reduces overfitting
#         """)
    
#     with tabs[1]:
#         st.markdown("""
#         ### K-Means Clustering
        
#         **Concept:** Unsupervised Learning
        
#         **Objective:**
#         ```
#         Minimize WCSS = Σᵢ₌₁ᵏ Σₓ∈Cᵢ ||x - μᵢ||²
#         ```
        
#         **How it works:**
#         1. Initialize K random centroids
#         2. Assign points to nearest centroid
#         3. Recalculate centroids
#         4. Repeat until convergence
        
#         **Application:**
#         - Segments candidates automatically
#         - Discovers natural groupings
#         - No labels required
#         """)
    
#     with tabs[2]:
#         st.markdown("""
#         ### Association Rule Mining
        
#         **Concept:** Pattern Discovery
        
#         **Key Metrics:**
        
#         **Support:** How often pattern appears
#         ```
#         Support({A, B}) = Count(A ∩ B) / Total
#         ```
        
#         **Confidence:** Rule reliability
#         ```
#         Confidence(A → B) = Support({A,B}) / Support({A})
#         ```
        
#         **Lift:** Correlation strength
#         ```
#         Lift(A → B) = Confidence(A→B) / Support(B)
#         ```
        
#         **Example:**
#         - Pattern: {Python, SQL} → {Data Science}
#         - If someone has Python and SQL, likely Data Scientist
#         """)
    
#     with tabs[3]:
#         st.markdown("""
#         ### Outlier Detection
        
#         **Concept:** Anomaly Detection
        
#         **Algorithm:** Isolation Forest
        
#         **How it works:**
#         - Outliers are easier to isolate (fewer splits)
#         - Build random trees
#         - Shorter path = Outlier
        
#         **Detects:**
#         - Fraudulent resumes
#         - Data entry errors
#         - Unusual patterns
#         - Suspicious experience claims
#         """)

# def show_exploration():
#     """Show EDA visualizations"""
#     st.markdown("## 📊 Data Exploration")
    
#     viz_files = [
#         ("Target Distribution", "01_target_distribution.png"),
#         ("Text Analysis", "02_text_analysis.png"),
#         ("Word Cloud", "03_wordcloud.png")
#     ]
    
#     for title, file in viz_files:
#         path = f"visualizations/{file}"
#         if os.path.exists(path):
#             st.markdown(f"### {title}")
#             st.image(path, use_container_width=True)
#         else:
#             st.info(f"Run notebook to generate: {title}")

# def show_classification():
#     """Classification results"""
#     st.markdown("## 🎯 Classification Results")
    
#     if os.path.exists("visualizations/04_classification_results.png"):
#         st.image("visualizations/04_classification_results.png", use_container_width=True)
    
#     if os.path.exists("visualizations/05_confusion_matrix.png"):
#         st.markdown("### Confusion Matrix")
#         st.image("visualizations/05_confusion_matrix.png", use_container_width=True)
    
#     if not os.path.exists("visualizations/04_classification_results.png"):
#         st.info("Run the notebook to generate classification results")

# def show_clustering():
#     """Clustering results"""
#     st.markdown("## 📈 Clustering Analysis")
    
#     for file in ["06_clustering_visualization.png", "07_elbow_method.png"]:
#         path = f"visualizations/{file}"
#         if os.path.exists(path):
#             st.image(path, use_container_width=True)
#         else:
#             st.info(f"Run notebook to generate: {file}")

# def show_association():
#     """Association mining results"""
#     st.markdown("## 🔗 Association Pattern Mining")
    
#     path = "visualizations/08_skill_cooccurrence.png"
#     if os.path.exists(path):
#         st.image(path, use_container_width=True)
#     else:
#         st.info("Run notebook to generate skill co-occurrence matrix")

# def show_outliers():
#     """Outlier detection results"""
#     st.markdown("## ⚠️ Outlier Detection")
    
#     path = "visualizations/09_outlier_detection.png"
#     if os.path.exists(path):
#         st.image(path, use_container_width=True)
#     else:
#         st.info("Run notebook to generate outlier visualization")

# def show_prediction(models):
#     """Live prediction"""
#     st.markdown("## 🔮 Live Resume Prediction")
    
#     if models is None:
#         st.error("⚠️ Models not loaded. Run the notebook first!")
#         return
    
#     resume_text = st.text_area("📝 Enter Resume Text", height=250,
#                                placeholder="Paste resume here...")
    
#     if st.button("🚀 Analyze Resume", use_container_width=True):
#         if resume_text:
#             with st.spinner("Analyzing..."):
#                 result = predict_resume(resume_text, models)
                
#                 st.success("✅ Analysis Complete!")
                
#                 col1, col2 = st.columns(2)
                
#                 with col1:
#                     st.markdown(f"""
#                     <div class="metric-card">
#                         <div style="font-size: 0.9rem;">Predicted Category</div>
#                         <div class="metric-value" style="font-size: 2rem;">{result['category']}</div>
#                     </div>
#                     """, unsafe_allow_html=True)
                
#                 with col2:
#                     st.markdown(f"""
#                     <div class="metric-card">
#                         <div style="font-size: 0.9rem;">Confidence</div>
#                         <div class="metric-value" style="font-size: 2rem;">{result['confidence']:.1%}</div>
#                     </div>
#                     """, unsafe_allow_html=True)
                
#                 # Top 5 predictions
#                 st.markdown("### 📊 Top 5 Predictions")
#                 df_top = pd.DataFrame(result['top_5'], columns=['Category', 'Probability'])
                
#                 fig = px.bar(df_top, x='Probability', y='Category', orientation='h',
#                            color='Probability', color_continuous_scale='Viridis')
#                 st.plotly_chart(fig, use_container_width=True)
#         else:
#             st.warning("Please enter resume text")

# def show_batch(models):
#     """Batch processing"""
#     st.markdown("## 📋 Batch Processing")
    
#     if models is None:
#         st.error("Models not loaded")
#         return
    
#     uploaded_file = st.file_uploader("Upload CSV", type=['csv'])
    
#     if uploaded_file:
#         df_batch = pd.read_csv(uploaded_file)
#         st.dataframe(df_batch.head())
        
#         text_col = st.selectbox("Select Resume Column", df_batch.columns)
        
#         if st.button("Process All"):
#             results = []
#             progress = st.progress(0)
            
#             for i, text in enumerate(df_batch[text_col]):
#                 result = predict_resume(str(text), models)
#                 results.append(result)
#                 progress.progress((i + 1) / len(df_batch))
            
#             df_batch['Predicted_Category'] = [r['category'] for r in results]
#             df_batch['Confidence'] = [r['confidence'] for r in results]
            
#             st.success(f"Processed {len(df_batch)} resumes!")
#             st.dataframe(df_batch)
            
#             csv = df_batch.to_csv(index=False).encode('utf-8')
#             st.download_button("Download Results", csv, "results.csv", "text/csv")

# def show_about():
#     """About page"""
#     st.markdown("## ℹ️ About This Project")
    
#     st.markdown("""
#     ### 🎓 Smart Resume Mining & Analytics System
    
#     **Course:** Data Mining & Warehousing  
#     **Type:** Final Year Project
    
#     #### Implemented Techniques:
#     1. **Classification** - Random Forest for prediction
#     2. **Clustering** - K-Means for segmentation
#     3. **Association Mining** - Pattern discovery
#     4. **Outlier Detection** - Fraud detection
    
#     #### Technology Stack:
#     - Python 3.8+
#     - Scikit-learn
#     - Streamlit
#     - NLTK
#     - Plotly
    
#     #### Key Features:
#     - Complete KDD Process
#     - 4 Mining Algorithms
#     - Interactive Dashboard
#     - Real-time Predictions
#     - Batch Processing
#     """)

# if __name__ == "__main__":
#     main()










































































































































"""
=====================================================================
SMART RESUME MINING & ANALYTICS SYSTEM
Complete Data Mining Dashboard
=====================================================================

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import joblib
import re
from datetime import datetime
import os
import json

# Page config
st.set_page_config(
    page_title="Smart Resume Mining System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 3rem 2rem;
        border-radius: 20px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 20px 60px rgba(102, 126, 234, 0.3);
    }
    .main-header h1 {
        color: white;
        font-size: 3.5rem;
        font-weight: 900;
        margin: 0;
    }
    .main-header p {
        color: #f0f0f0;
        font-size: 1.3rem;
        margin-top: 1rem;
    }
    .metric-card {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border-left: 5px solid #667eea;
        transition: transform 0.3s;
    }
    .metric-card:hover {
        transform: translateY(-5px);
    }
    .metric-value {
        font-size: 2.8rem;
        font-weight: 800;
        color: #667eea;
    }
    .theory-box {
        background: #ffffff;
        border: 2px solid #3b82f6;
        border-left: 6px solid #3b82f6;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(59, 130, 246, 0.1);
    }
    .theory-box h4 {
        color: #1e40af;
        font-weight: 700;
        margin-bottom: 0.8rem;
    }
    .theory-box p {
        color: #1f2937;
        line-height: 1.8;
        font-size: 1.05rem;
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 700;
        padding: 0.75rem 2.5rem;
        border-radius: 12px;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_models():
    """Load all trained models"""
    try:
        models = {
            'classifier': joblib.load('models/random_forest_classifier.pkl'),
            'clusterer': joblib.load('models/kmeans_model.pkl')
        }
        return models
    except Exception as e:
        st.sidebar.error(f"⚠️ {str(e)}")
        return None

@st.cache_data
def load_data():
    """Load processed dataset"""
    try:
        return pd.read_csv('data/processed/final_data_with_mining_results.csv')
    except:
        try:
            return pd.read_csv('data/processed/processed_data.csv')
        except:
            return None

@st.cache_data
def load_metadata():
    """Load model metadata"""
    try:
        with open('models/model_metadata.json', 'r') as f:
            return json.load(f)
    except:
        return None

# Main app
def main():
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎓 Smart Resume Mining System</h1>
        <p>Advanced Data Mining Project</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load models and data
    models = load_models()
    df = load_data()
    metadata = load_metadata()
    
    # Sidebar
    st.sidebar.title("📊 Navigation")
    
    page = st.sidebar.radio(
        "Select Module",
        [
            "🏠 Project Overview",
            "📚 Data Mining Concepts",
            "📊 Data Exploration (ALL)",
            "🎯 Classification Results",
            "📈 Clustering Analysis",
            "🔗 Pattern Mining",
            "⚠️ Outlier Detection",
            "📈 Performance Metrics",
            "ℹ️ About"
        ]
    )
    
    # Model status - FIXED
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🤖 System Status")
    
    if models:
        st.sidebar.success("✅ Models Loaded")
    else:
        st.sidebar.error("❌ Models Not Found")
        st.sidebar.warning("Run the notebook first!")
    
    if df is not None:
        st.sidebar.success(f"✅ Data: {len(df):,} resumes")
    else:
        st.sidebar.error("❌ No dataset loaded")
    
    if metadata:
        real_acc = metadata['classification']['accuracy']
        st.sidebar.success(f"🎯 Accuracy: {real_acc:.1%}")
    else:
        st.sidebar.error("❌ No metadata")
        st.sidebar.warning("Run notebook to Cell 19!")
    
    # Route to pages
    if page == "🏠 Project Overview":
        show_overview(df, metadata)
    elif page == "📚 Data Mining Concepts":
        show_concepts()
    elif page == "📊 Data Exploration (ALL)":
        show_all_exploration()
    elif page == "🎯 Classification Results":
        show_classification()
    elif page == "📈 Clustering Analysis":
        show_clustering()
    elif page == "🔗 Pattern Mining":
        show_association()
    elif page == "⚠️ Outlier Detection":
        show_outliers()
    elif page == "📈 Performance Metrics":
        show_metrics(metadata)
    else:
        show_about()

def show_overview(df, metadata):
    """Project overview - FIXED: Only show real data"""
    st.markdown("## 🏠 Project Overview")
    
    st.markdown("""
    <div class="theory-box">
        <h4>📖 Project Objective</h4>
        <p><strong>Build an automated recruitment system</strong> that applies advanced Data Mining techniques 
        to discover hidden patterns, segment candidates, and detect anomalies in resume data.</p>
        <p>This project implements the complete <strong>KDD (Knowledge Discovery in Databases)</strong> process 
        using 4 core data mining algorithms on a real-world resume dataset.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Check if we have real data
    if not metadata:
        st.error("⚠️ **No model metadata found!** Please run the Jupyter notebook completely to generate `models/model_metadata.json`")
        st.info("After running the notebook, restart this app to see real performance metrics.")
        return
    
    if df is None:
        st.error("⚠️ **No dataset found!** Please run the Jupyter notebook to generate processed data.")
        return
    
    # ✅ FIXED: Only show REAL metrics from metadata
    st.markdown("### 📊 Real Performance Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.9rem; color: #666;">Total Resumes</div>
            <div class="metric-value">{metadata['dataset_size']:,}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        acc = metadata['classification']['accuracy']
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.9rem; color: #666;">Classification Accuracy</div>
            <div class="metric-value">{acc:.1%}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        clusters = metadata['clustering']['n_clusters']
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.9rem; color: #666;">Candidate Clusters</div>
            <div class="metric-value">{clusters}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        outliers = metadata['outliers']['num_outliers']
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.9rem; color: #666;">Outliers Detected</div>
            <div class="metric-value">{outliers}</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Additional metrics
    st.markdown("### 📈 Detailed Performance")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Precision", f"{metadata['classification']['precision']:.2%}")
    
    with col2:
        st.metric("Recall", f"{metadata['classification']['recall']:.2%}")
    
    with col3:
        st.metric("F1-Score", f"{metadata['classification']['f1_score']:.2%}")
    
    with col4:
        st.metric("Silhouette Score", f"{metadata['clustering']['silhouette_score']:.3f}")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # 4 Core Concepts
    st.markdown("### 🎯 Four Data Mining Tasks Implemented")
    
    col1, col2 = st.columns(2)
    
    with col1:
        real_acc = metadata['classification']['accuracy']
        st.markdown(f"""
        <div class="theory-box">
            <h4>1️⃣ Classification</h4>
            <p><strong>Algorithm:</strong> Random Forest Classifier</p>
            <p><strong>Purpose:</strong> Predict job roles based on resume features</p>
            <p><strong>Result:</strong> Automated screening with <strong>{real_acc:.1%}</strong> accuracy</p>
        </div>
        """, unsafe_allow_html=True)
        
        patterns = metadata['association']['num_patterns']
        rules = metadata['association']['num_rules']
        st.markdown(f"""
        <div class="theory-box">
            <h4>3️⃣ Association Mining</h4>
            <p><strong>Algorithm:</strong> Pattern Discovery / Apriori</p>
            <p><strong>Purpose:</strong> Find skill co-occurrence patterns</p>
            <p><strong>Result:</strong> Found <strong>{patterns}</strong> patterns and <strong>{rules}</strong> rules</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        clusters = metadata['clustering']['n_clusters']
        sil = metadata['clustering']['silhouette_score']
        st.markdown(f"""
        <div class="theory-box">
            <h4>2️⃣ Clustering</h4>
            <p><strong>Algorithm:</strong> K-Means Clustering</p>
            <p><strong>Purpose:</strong> Segment candidates into natural groups</p>
            <p><strong>Result:</strong> <strong>{clusters}</strong> clusters (Silhouette: {sil:.3f})</p>
        </div>
        """, unsafe_allow_html=True)
        
        outliers = metadata['outliers']['num_outliers']
        outlier_pct = (outliers / metadata['dataset_size']) * 100
        st.markdown(f"""
        <div class="theory-box">
            <h4>4️⃣ Outlier Detection</h4>
            <p><strong>Algorithm:</strong> Isolation Forest</p>
            <p><strong>Purpose:</strong> Detect fraudulent or anomalous resumes</p>
            <p><strong>Result:</strong> Flagged <strong>{outliers}</strong> resumes ({outlier_pct:.1f}%)</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    timestamp = datetime.fromisoformat(metadata['timestamp'])
    st.info(f"📅 **Models trained on:** {timestamp.strftime('%B %d, %Y at %H:%M')}")

def show_concepts():
    """Explain mining concepts"""
    st.markdown("## 📚 Data Mining Concepts")
    
    tabs = st.tabs(["Classification", "Clustering", "Association", "Outliers"])
    
    with tabs[0]:
        st.markdown("""
        ### Random Forest Classification
        
        **Concept:** Supervised Learning - Ensemble Method
        
        **How it works:**
        - Combines multiple decision trees
        - Each tree votes for a class
        - Final prediction = Majority vote
        
        **Formula:**
        ```
        Random Forest = Mode{Tree₁(x), Tree₂(x), ..., Treeₙ(x)}
        ```
        
        **Why it's good:**
        - High accuracy
        - Handles non-linear relationships
        - Provides feature importance
        - Reduces overfitting
        """)
    
    with tabs[1]:
        st.markdown("""
        ### K-Means Clustering
        
        **Concept:** Unsupervised Learning
        
        **Objective:**
        ```
        Minimize WCSS = Σᵢ₌₁ᵏ Σₓ∈Cᵢ ||x - μᵢ||²
        ```
        
        **How it works:**
        1. Initialize K random centroids
        2. Assign points to nearest centroid
        3. Recalculate centroids
        4. Repeat until convergence
        
        **Application:**
        - Segments candidates automatically
        - Discovers natural groupings
        - No labels required
        """)
    
    with tabs[2]:
        st.markdown("""
        ### Association Rule Mining
        
        **Concept:** Pattern Discovery
        
        **Key Metrics:**
        
        **Support:** How often pattern appears
        ```
        Support({A, B}) = Count(A ∩ B) / Total
        ```
        
        **Confidence:** Rule reliability
        ```
        Confidence(A → B) = Support({A,B}) / Support({A})
        ```
        
        **Lift:** Correlation strength
        ```
        Lift(A → B) = Confidence(A→B) / Support(B)
        ```
        
        **Example:**
        - Pattern: {Python, SQL} → {Data Science}
        - If someone has Python and SQL, likely Data Scientist
        """)
    
    with tabs[3]:
        st.markdown("""
        ### Outlier Detection
        
        **Concept:** Anomaly Detection
        
        **Algorithm:** Isolation Forest
        
        **How it works:**
        - Outliers are easier to isolate (fewer splits)
        - Build random trees
        - Shorter path = Outlier
        
        **Detects:**
        - Fraudulent resumes
        - Data entry errors
        - Unusual patterns
        - Suspicious experience claims
        """)

def show_all_exploration():
    """Show ALL EDA visualizations from Jupyter notebook"""
    st.markdown("## 📊 Complete Data Exploration")
    
    st.markdown("""
    <div class="theory-box">
        <h4>📖 All Visualizations from Jupyter Notebook</h4>
        <p>These are all the charts and graphs generated during the data exploration phase (Cells 4-9).</p>
    </div>
    """, unsafe_allow_html=True)
    
    visualizations = [
        ("🎯 Target Distribution", "01_target_distribution.png", "Distribution of job roles in the dataset"),
        ("📊 EDA Distributions", "02_eda_distributions.png", "Experience, Salary, AI Score, and Projects Count distributions"),
        ("💼 Skills Analysis", "03_skills_analysis.png", "Top 15 most common skills and word cloud"),
        ("🎓 Education & Certifications", "04_education_certifications.png", "Education levels and professional certifications"),
        ("✅ Recruiter Decisions", "05_recruiter_decision.png", "Hire vs Reject decisions by job role"),
        ("💰 Salary Analysis", "06_salary_analysis.png", "Salary distribution and averages by job role"),
    ]
    
    for title, filename, description in visualizations:
        path = f"visualizations/{filename}"
        st.markdown(f"### {title}")
        st.markdown(f"*{description}*")
        
        if os.path.exists(path):
            st.image(path, use_container_width=True)
        else:
            st.warning(f"⚠️ File not found: `{filename}`. Run the Jupyter notebook to generate it.")
        
        st.markdown("---")

def show_classification():
    """Classification results"""
    st.markdown("## 🎯 Classification Results")
    
    st.markdown("""
    <div class="theory-box">
        <h4>📖 Random Forest Classification</h4>
        <p>Predicting job roles using ensemble learning with 100 decision trees and 5-fold cross-validation.</p>
    </div>
    """, unsafe_allow_html=True)
    
    path = "visualizations/07_classification_results.png"
    
    if os.path.exists(path):
        st.image(path, use_container_width=True)
    else:
        st.warning("⚠️ Run the Jupyter notebook (Cell 12) to generate classification results")

def show_clustering():
    """Clustering results"""
    st.markdown("## 📈 Clustering Analysis")
    
    st.markdown("""
    <div class="theory-box">
        <h4>📖 K-Means Clustering</h4>
        <p>Automatic candidate segmentation using unsupervised learning to discover natural groupings.</p>
    </div>
    """, unsafe_allow_html=True)
    
    files = [
        ("Elbow Method", "08_elbow_method.png", "Finding optimal K using elbow curve and silhouette scores"),
        ("Clustering Visualization", "09_clustering_visualization.png", "2D PCA projection of clusters"),
        ("Cluster Analysis", "10_cluster_analysis.png", "Characteristics of each cluster")
    ]
    
    for title, file, desc in files:
        st.markdown(f"### {title}")
        st.markdown(f"*{desc}*")
        path = f"visualizations/{file}"
        if os.path.exists(path):
            st.image(path, use_container_width=True)
        else:
            st.warning(f"⚠️ Run the notebook to generate: {file}")

def show_association():
    """Association mining results"""
    st.markdown("## 🔗 Association Pattern Mining")
    
    st.markdown("""
    <div class="theory-box">
        <h4>📖 Skill Co-occurrence Patterns</h4>
        <p>Discovering which skills commonly appear together in resumes using association rule mining.</p>
    </div>
    """, unsafe_allow_html=True)
    
    path = "visualizations/11_skill_cooccurrence.png"
    if os.path.exists(path):
        st.image(path, use_container_width=True)
    else:
        st.warning("⚠️ Run the notebook (Cell 16) to generate skill co-occurrence matrix")

def show_outliers():
    """Outlier detection results"""
    st.markdown("## ⚠️ Outlier Detection")
    
    st.markdown("""
    <div class="theory-box">
        <h4>📖 Isolation Forest Anomaly Detection</h4>
        <p>Identifying suspicious or exceptional resumes that deviate significantly from normal patterns.</p>
    </div>
    """, unsafe_allow_html=True)
    
    path = "visualizations/12_outlier_detection.png"
    if os.path.exists(path):
        st.image(path, use_container_width=True)
    else:
        st.warning("⚠️ Run the notebook (Cell 18) to generate outlier visualization")

def show_metrics(metadata):
    """Show performance metrics"""
    st.markdown("## 📈 Performance Metrics")
    
    if metadata:
        st.markdown("### 🎯 Classification Metrics")
        col1, col2, col3, col4 = st.columns(4)
        
        metrics = metadata['classification']
        
        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        with col2:
            st.metric("Precision", f"{metrics['precision']:.2%}")
        with col3:
            st.metric("Recall", f"{metrics['recall']:.2%}")
        with col4:
            st.metric("F1-Score", f"{metrics['f1_score']:.2%}")
        
        st.markdown("### 📈 Clustering Metrics")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Number of Clusters", metadata['clustering']['n_clusters'])
        with col2:
            st.metric("Silhouette Score", f"{metadata['clustering']['silhouette_score']:.4f}")
        
        st.markdown("### ⚠️ Outlier Detection")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Outliers Detected", metadata['outliers']['num_outliers'])
        with col2:
            outlier_pct = (metadata['outliers']['num_outliers'] / metadata['dataset_size']) * 100
            st.metric("Outlier Rate", f"{outlier_pct:.1f}%")
    else:
        st.warning("⚠️ No metadata found. Run the notebook to generate model_metadata.json")

def show_about():
    """About page"""
    st.markdown("## ℹ️ About This Project")
    
    st.markdown("""
    ### 🎓 Smart Resume Mining & Analytics System
    
    **Course:** Data Mining & Warehousing  
    **Students:** Shozab and Shazii  
    **Date:** January 2026
    
    #### Implemented Techniques:
    1. **Classification** - Random Forest for job role prediction
    2. **Clustering** - K-Means for candidate segmentation
    3. **Association Mining** - Skill pattern discovery
    4. **Outlier Detection** - Anomaly detection with Isolation Forest
    
    #### Technology Stack:
    - Python 3.8+
    - Scikit-learn
    - Pandas, NumPy
    - Matplotlib, Seaborn, Plotly
    - Streamlit
    
    #### Project Structure:
    ```
    smart-resume-mining/
    ├── data/
    │   ├── raw/              # Original dataset
    │   └── processed/        # Cleaned data
    ├── models/               # Trained ML models
    ├── visualizations/       # All charts (12 images)
    ├── src/                  # Python modules
    ├── notebook.ipynb        # Main Jupyter notebook
    └── app.py               # This Streamlit dashboard
    ```
    
    #### Key Features:
    - Complete KDD Process (5 phases)
    - 4 Data Mining Algorithms
    - Interactive Dashboard
    - 12+ Visualizations
    - Model Performance Tracking
    """)

if __name__ == "__main__":
    main()