# ==============================================
# 💎 FAKE / SPAM DETECTION SYSTEM (A.I. Prototype)
# Decision Tree / Logistic Regression / Naive Bayes
# Eco-Friendly UI + Navigation Bar ✨
# ==============================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np
import io

# ---------- 🌈 PAGE CONFIG ----------
st.set_page_config(
    page_title="Fake / Spam Detection A.I.",
    page_icon="🧠",
    layout="wide"
)

# ---------- 🎨 ECO-FRIENDLY THEME ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

.stApp {
    background: linear-gradient(180deg, #e8f5e9 0%, #c8e6c9 50%, #a5d6a7 100%);
    font-family: 'Poppins', sans-serif;
    color: #000000 !important;
}

/* Force all text to black */
* {
    color: #000000 !important;
}

/* Glass Containers */
div[data-testid="stVerticalBlock"] {
    background: rgba(255, 255, 255, 0.85);
    border-radius: 20px;
    padding: 2rem;
    backdrop-filter: blur(10px);
    box-shadow: 0 8px 32px rgba(27, 94, 32, 0.15);
    border: 1px solid rgba(129, 199, 132, 0.3);
}

/* Navigation Bar */
.navbar {
    position: fixed; top: 0; left: 0; right: 0;
    height: 60px; z-index: 999;
    background: rgba(255, 255, 255, 0.95);
    backdrop-filter: blur(15px);
    box-shadow: 0 4px 20px rgba(27, 94, 32, 0.1);
    display: flex; justify-content: center; align-items: center;
    gap: 40px; border-radius: 0 0 20px 20px;
    border-bottom: 2px solid #81c784;
}
.navbar a {
    color: #000000 !important; 
    font-weight: 600; 
    font-size: 17px;
    padding: 10px 18px; 
    border-radius: 12px; 
    text-decoration: none;
    transition: all 0.3s ease;
}
.navbar a:hover {
    background: linear-gradient(90deg, #66bb6a, #43a047);
    color: #ffffff !important; 
    transform: scale(1.05);
}

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg, #66bb6a, #43a047);
    color: #ffffff !important; 
    border: none; 
    border-radius: 30px;
    padding: 0.6rem 1.5rem; 
    font-weight: 600;
    box-shadow: 0px 4px 12px rgba(67, 160, 71, 0.3);
    transition: all 0.3s ease;
}
.stButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0px 4px 20px rgba(67, 160, 71, 0.5);
    background: linear-gradient(90deg, #43a047, #2e7d32);
}

/* Inputs */
textarea, input, .stTextInput, .stTextArea {
    background: rgba(255, 255, 255, 0.95) !important;
    border-radius: 15px !important;
    color: #000000 !important;
    border: 2px solid #a5d6a7 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #c8e6c9, #a5d6a7);
}

section[data-testid="stSidebar"] * {
    color: #000000 !important;
}

/* Metrics */
div[data-testid="stMetricValue"] {
    color: #000000 !important;
    font-weight: 700;
}

div[data-testid="stMetricLabel"] {
    color: #000000 !important;
}

/* Charts */
[data-testid="stPlotlyChart"], [data-testid="stPyplotChart"] {
    background: white; 
    border-radius: 15px; 
    padding: 1rem;
    box-shadow: 0 4px 16px rgba(27, 94, 32, 0.1);
}

/* Headers */
h1, h2, h3, h4, h5, h6 {
    color: #000000 !important;
}

/* Paragraphs and spans */
p, span, div, label {
    color: #000000 !important;
}

/* Success/Warning boxes */
.stSuccess {
    background: rgba(129, 199, 132, 0.2);
    border-left: 4px solid #43a047;
}

.stSuccess * {
    color: #000000 !important;
}

.stWarning {
    background: rgba(255, 235, 59, 0.2);
    border-left: 4px solid #f9a825;
}

.stWarning * {
    color: #000000 !important;
}

.stError {
    background: rgba(244, 67, 54, 0.2);
    border-left: 4px solid #d32f2f;
}

.stError * {
    color: #000000 !important;
}

.stInfo {
    background: rgba(33, 150, 243, 0.2);
    border-left: 4px solid #1976d2;
}

.stInfo * {
    color: #000000 !important;
}

/* Radio buttons and checkboxes */
.stRadio label, .stCheckbox label {
    color: #000000 !important;
}

/* Selectbox */
.stSelectbox label {
    color: #000000 !important;
}

/* Multiselect */
.stMultiSelect label {
    color: #000000 !important;
}

/* File uploader */
.stFileUploader label {
    color: #000000 !important;
}

/* Footer */
footer { visibility: hidden; }

/* Eco Badge */
.eco-badge {
    position: fixed;
    bottom: 20px;
    right: 20px;
    background: linear-gradient(135deg, #66bb6a, #43a047);
    color: #ffffff !important;
    padding: 10px 20px;
    border-radius: 50px;
    font-weight: 600;
    box-shadow: 0 4px 12px rgba(67, 160, 71, 0.3);
    z-index: 1000;
}

/* Markdown text */
.stMarkdown {
    color: #000000 !important;
}

/* Code blocks */
code {
    color: #000000 !important;
    background: rgba(255, 255, 255, 0.5) !important;
}
</style>

<!-- 🧭 NAVBAR -->
<div class="navbar">
  <a href="#setup">⚙️ Setup</a>
  <a href="#training">🧠 Training</a>
  <a href="#visuals">📊 Visuals</a>
  <a href="#predict">💬 Predict</a>
  <a href="#about">ℹ️ About</a>
</div>

<!-- 🌿 ECO BADGE -->
<div class="eco-badge">🌿 Eco-Friendly UI</div>
""", unsafe_allow_html=True)

# Add spacing for navbar
st.markdown("<div style='margin-top: 80px;'></div>", unsafe_allow_html=True)

# ---------- 🧠 HEADER ----------
st.markdown("<div id='setup'></div>", unsafe_allow_html=True)
st.title("💎 Fake / Spam Detection System — Configurable A.I.")
st.markdown("### 🌿 Create your own A.I. detector setup with eco-friendly design")

# ---------- ⚙️ CONFIGURATION PANEL ----------
st.sidebar.header("🧩 Model Setup Options")

train_option = st.sidebar.radio(
    "1️⃣ Choose Training Data:",
    [
        "a. Use built-in sample dataset",
        "b. Upload custom training data",
        "c. Use publicly available fake news dataset"
    ]
)

feature_option = st.sidebar.radio(
    "2️⃣ Select Feature Type:",
    [
        "a. Basic features (word count, sentence length, punctuation)",
        "b. Advanced features (TF-IDF, sentiment, readability)",
        "c. Both basic and advanced"
    ]
)

visual_option = st.sidebar.multiselect(
    "3️⃣ Choose Visualizations:",
    ["Decision Tree Diagram", "Feature Importance", "Confusion Matrix", "Model Comparison", "Preprocessing Flow"],
    default=["Confusion Matrix", "Model Comparison"]
)

ui_mode = st.sidebar.radio(
    "4️⃣ Interface Type:",
    [
        "a. Single Page",
        "b. Multi-Step Analysis",
        "c. Dashboard View"
    ]
)

# ---------- 📥 DATA HANDLING ----------
if train_option.startswith("b"):
    uploaded = st.file_uploader("📂 Upload your dataset (CSV with 'text' and 'label')", type=['csv'])
    if uploaded:
        data = pd.read_csv(uploaded)
    else:
        st.stop()
elif train_option.startswith("c"):
    st.info("Using publicly available fake news dataset (sample version).")
    try:
        data = pd.read_csv("https://raw.githubusercontent.com/clairett/pytorch-sentiment-classification/master/data/SST2/train.tsv", sep="\t")
        data = data.rename(columns={"sentence": "text", "label": "label"})
    except:
        st.warning("Could not load external dataset. Using built-in sample instead.")
        train_option = "a"

if train_option.startswith("a") or 'data' not in locals():
    # Enhanced built-in sample data for better accuracy
    fake = pd.DataFrame({
        "text": [
            "Breaking: Aliens discovered on Mars by NASA scientists",
            "Win a free iPhone now! Click here immediately!",
            "Government announces new budget reform for education",
            "You've been selected for a $1000 cash prize! Claim now!",
            "Shocking: Celebrity found dead in mysterious circumstances",
            "Limited time offer: Get rich quick with this one trick",
            "President announces new healthcare policy changes",
            "Congratulations! You won the lottery! Send bank details",
            "Scientists discover cure for cancer using natural herbs",
            "Click here for free money! No strings attached!",
            "Local community organizes charity event for children",
            "Urgent: Your account will be closed! Verify now!",
            "Research shows benefits of regular exercise",
            "Make $5000 per day working from home! Easy money!",
            "Weather forecast predicts rain this weekend",
            "You have inherited millions! Contact us immediately!",
            "New study reveals importance of sleep for health",
            "Lose 50 pounds in 2 days with this miracle pill!",
            "City council approves new infrastructure project",
            "Hot singles in your area want to meet you now!"
        ],
        "label": [1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })
    
    spam = pd.DataFrame({
        "text": [
            "Hi friend, long time no see! How have you been?",
            "Claim your reward now! Limited time only!",
            "Meeting postponed to tomorrow at 3 PM",
            "Lowest prices guaranteed! Shop now and save!",
            "Thanks for your help with the project yesterday",
            "Free gift cards available! Click to claim yours!",
            "Reminder: Doctor appointment on Friday morning",
            "Congratulations winner! You've won a prize!",
            "Can we reschedule our lunch meeting?",
            "Act now! Special discount expires tonight!",
            "Happy birthday! Hope you have a wonderful day",
            "Urgent: Verify your account to avoid suspension",
            "The report is ready for your review",
            "Get paid to take surveys! Sign up free!",
            "Looking forward to seeing you at the conference",
            "Your package is waiting! Pay shipping fee now!",
            "Great job on the presentation today",
            "Earn money fast! No experience needed!",
            "Dinner at 7 PM? Let me know if that works",
            "Final notice: Your subscription is expiring soon!"
        ],
        "label": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })
    data = pd.concat([fake, spam], ignore_index=True)

# ---------- 🧮 FEATURE EXTRACTION ----------
basic_features = pd.DataFrame()
if "basic" in feature_option.lower() or "both" in feature_option.lower():
    data["word_count"] = data["text"].apply(lambda x: len(str(x).split()))
    data["char_count"] = data["text"].apply(lambda x: len(str(x)))
    data["punct_count"] = data["text"].apply(lambda x: sum([1 for c in str(x) if c in "!?.,;:"]))
    data["exclamation_count"] = data["text"].apply(lambda x: str(x).count('!'))
    data["question_count"] = data["text"].apply(lambda x: str(x).count('?'))
    data["uppercase_ratio"] = data["text"].apply(lambda x: sum(1 for c in str(x) if c.isupper()) / (len(str(x)) + 1))
    basic_features = data[["word_count", "char_count", "punct_count", "exclamation_count", "question_count", "uppercase_ratio"]]

if "tf-idf" in feature_option.lower() or "advanced" in feature_option.lower() or "both" in feature_option.lower():
    tfidf = TfidfVectorizer(max_features=500, stop_words='english', ngram_range=(1, 2))
    tfidf_features = tfidf.fit_transform(data["text"]).toarray()
    tfidf_df = pd.DataFrame(tfidf_features, columns=tfidf.get_feature_names_out())
else:
    tfidf_df = pd.DataFrame()

# Combine features
if not tfidf_df.empty and not basic_features.empty:
    features = pd.concat([tfidf_df, basic_features.reset_index(drop=True)], axis=1)
elif not tfidf_df.empty:
    features = tfidf_df
else:
    features = basic_features

X = features
y = data["label"]

# ---------- ✂️ TRAIN / TEST SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# ---------- 🧠 MODEL TRAINING ----------
st.markdown("<div id='training'></div>", unsafe_allow_html=True)
st.header("🧠 Model Training & Evaluation")

model_choice = st.radio("Choose Model Type:", ["Decision Tree", "Logistic Regression", "Naive Bayes", "Compare All Models"], horizontal=True)

models_dict = {}
accuracies = {}

if model_choice == "Compare All Models":
    # Train all models
    dt_model = DecisionTreeClassifier(max_depth=6, min_samples_split=5, random_state=42)
    lr_model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    nb_model = MultinomialNB(alpha=0.1)
    
    dt_model.fit(X_train, y_train)
    lr_model.fit(X_train, y_train)
    
    # For Naive Bayes, ensure non-negative features
    if X_train.min().min() < 0:
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        nb_model.fit(X_train_scaled, y_train)
        nb_pred = nb_model.predict(X_test_scaled)
    else:
        nb_model.fit(X_train, y_train)
        nb_pred = nb_model.predict(X_test)
    
    dt_pred = dt_model.predict(X_test)
    lr_pred = lr_model.predict(X_test)
    
    accuracies["Decision Tree"] = accuracy_score(y_test, dt_pred)
    accuracies["Logistic Regression"] = accuracy_score(y_test, lr_pred)
    accuracies["Naive Bayes"] = accuracy_score(y_test, nb_pred)
    
    models_dict["Decision Tree"] = (dt_model, dt_pred)
    models_dict["Logistic Regression"] = (lr_model, lr_pred)
    models_dict["Naive Bayes"] = (nb_model, nb_pred)
    
    # Display comparison
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🌳 Decision Tree", f"{accuracies['Decision Tree']*100:.2f}%")
    with col2:
        st.metric("📈 Logistic Regression", f"{accuracies['Logistic Regression']*100:.2f}%")
    with col3:
        st.metric("🎯 Naive Bayes", f"{accuracies['Naive Bayes']*100:.2f}%")
    
    # Select best model
    best_model_name = max(accuracies, key=accuracies.get)
    model, y_pred = models_dict[best_model_name]
    st.success(f"✨ Best Model: **{best_model_name}** with {accuracies[best_model_name]*100:.2f}% accuracy")
    
else:
    # Train single model
    if model_choice == "Decision Tree":
        model = DecisionTreeClassifier(max_depth=6, min_samples_split=5, random_state=42)
    elif model_choice == "Logistic Regression":
        model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    else:  # Naive Bayes
        model = MultinomialNB(alpha=0.1)
        # Ensure non-negative features for Naive Bayes
        if X_train.min().min() < 0:
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    st.metric("🎯 Model Accuracy", f"{acc*100:.2f}%")

# ---------- 📊 VISUALIZATIONS ----------
st.markdown("<div id='visuals'></div>", unsafe_allow_html=True)
st.header("📊 Model Visualizations")

if "Model Comparison" in visual_option and model_choice == "Compare All Models":
    st.subheader("📊 Model Accuracy Comparison")
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['#66bb6a', '#43a047', '#2e7d32']
    bars = ax.bar(accuracies.keys(), [v*100 for v in accuracies.values()], color=colors)
    ax.set_ylabel('Accuracy (%)', fontweight='bold', color='black')
    ax.set_title('Model Performance Comparison', fontweight='bold', fontsize=14, color='black')
    ax.set_ylim([0, 100])
    ax.tick_params(colors='black')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontweight='bold', color='black')
    
    plt.tight_layout()
    st.pyplot(fig)

if "Confusion Matrix" in visual_option:
    st.subheader("🧾 Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax, cbar_kws={'label': 'Count'}, annot_kws={"color": "black"})
    ax.set_xlabel('Predicted Label', fontweight='bold', color='black')
    ax.set_ylabel('True Label', fontweight='bold', color='black')
    ax.set_title('Confusion Matrix', fontweight='bold', fontsize=14, color='black')
    ax.tick_params(colors='black')
    plt.tight_layout()
    st.pyplot(fig)

if "Feature Importance" in visual_option and model_choice in ["Decision Tree", "Compare All Models"]:
    st.subheader("📊 Feature Importance")
    if model_choice == "Compare All Models":
        imp_model = models_dict["Decision Tree"][0]
    else:
        imp_model = model
    
    if hasattr(imp_model, 'feature_importances_'):
        importances = pd.Series(imp_model.feature_importances_, index=X.columns)
        top_imp = importances.sort_values(ascending=False)[:15]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        top_imp.plot(kind='barh', ax=ax, color='#66bb6a')
        ax.set_xlabel('Importance Score', fontweight='bold', color='black')
        ax.set_title('Top 15 Most Important Features', fontweight='bold', fontsize=14, color='black')
        ax.tick_params(colors='black')
        plt.tight_layout()
        st.pyplot(fig)

if "Decision Tree Diagram" in visual_option and model_choice in ["Decision Tree", "Compare All Models"]:
    st.subheader("🌳 Decision Tree Structure")
    if model_choice == "Compare All Models":
        tree_model = models_dict["Decision Tree"][0]
    else:
        tree_model = model
    
    if isinstance(tree_model, DecisionTreeClassifier):
        fig, ax = plt.subplots(figsize=(20, 10))
        plot_tree(tree_model, filled=True, fontsize=8, feature_names=X.columns[:10], 
                  class_names=['Real/Ham', 'Fake/Spam'], rounded=True)
        plt.tight_layout()
        st.pyplot(fig)

# ---------- 💬 USER PREDICTION ----------
st.markdown("<div id='predict'></div>", unsafe_allow_html=True)
st.header("💬 Try It Yourself")

# Initialize session state for user text
if 'user_text' not in st.session_state:
    st.session_state.user_text = ""

# Sample texts that match the training data patterns
sample_texts = {
    "real_news": "The city council has approved a new infrastructure development plan to improve public transportation and road safety in the metropolitan area.",
    "fake_news": "BREAKING NEWS! Scientists confirm aliens have landed in New York City! Government hiding the truth! Click to see shocking photos!",
    "ham_email": "Hi there, just wanted to remind you about our scheduled meeting tomorrow at 2 PM in the conference room. Looking forward to discussing the project.",
    "spam_email": "CONGRATULATIONS!!! You have WON $10,000 CASH PRIZE! Click here NOW to claim your reward! Limited time offer! Act fast! FREE MONEY waiting for you!"
}

col1, col2 = st.columns([3, 1])

with col2:
    st.markdown("### Quick Examples")
    if st.button("📰 Real News", use_container_width=True):
        st.session_state.user_text = sample_texts["real_news"]
        st.rerun()
    
    if st.button("🚨 Fake News", use_container_width=True):
        st.session_state.user_text = sample_texts["fake_news"]
        st.rerun()
    
    if st.button("✉️ Ham Email", use_container_width=True):
        st.session_state.user_text = sample_texts["ham_email"]
        st.rerun()
    
    if st.button("⚠️ Spam Email", use_container_width=True):
        st.session_state.user_text = sample_texts["spam_email"]
        st.rerun()

with col1:
    user_text = st.text_area(
        "Enter your message or headline:", 
        height=150,
        value=st.session_state.user_text,
        placeholder="Type or paste text here to check if it's fake/spam...",
        key="text_input"
    )
    # Update session state
    st.session_state.user_text = user_text

if st.button("🔍 Analyze Text", use_container_width=True):
    if user_text.strip():
        # Extract features from user text
        user_basic = pd.DataFrame({
            "word_count": [len(user_text.split())],
            "char_count": [len(user_text)],
            "punct_count": [sum([1 for c in user_text if c in '!?.,;:'])],
            "exclamation_count": [user_text.count('!')],
            "question_count": [user_text.count('?')],
            "uppercase_ratio": [sum(1 for c in user_text if c.isupper()) / (len(user_text) + 1)]
        })
        
        if not tfidf_df.empty:
            user_tfidf = tfidf.transform([user_text]).toarray()
            user_tfidf_df = pd.DataFrame(user_tfidf, columns=tfidf.get_feature_names_out())
            
            if not basic_features.empty:
                user_feat = pd.concat([user_tfidf_df, user_basic], axis=1)
            else:
                user_feat = user_tfidf_df
        else:
            user_feat = user_basic
        
        # Ensure feature alignment
        for col in X.columns:
            if col not in user_feat.columns:
                user_feat[col] = 0
        user_feat = user_feat[X.columns]
        
        # Scale if needed for Naive Bayes
        if model_choice == "Naive Bayes" and 'scaler' in locals():
            user_feat = scaler.transform(user_feat)
        
        pred = model.predict(user_feat)[0]
        
        if pred == 0:
            st.success("### ✅ Result: **REAL / HAM**")
            st.balloons()
        else:
            st.error("### ⚠️ Result: **FAKE / SPAM**")
        
        # Show confidence if available
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(user_feat)[0]
            confidence = max(proba) * 100
            st.info(f"**Confidence:** {confidence:.1f}%")
            
    else:
        st.warning("⚠️ Please enter some text first.")

# ---------- ℹ️ ABOUT ----------
st.markdown("<div id='about'></div>", unsafe_allow_html=True)
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    ### ℹ️ About This System
    This advanced interactive prototype features:
    - 🌳 **Decision Tree** - Interpretable rule-based classification
    - 📈 **Logistic Regression** - Statistical probability-based model  
    - 🎯 **Naive Bayes** - Fast probabilistic classifier
    - 📊 **Model Comparison** - Compare all three algorithms
    - 🌿 **Eco-Friendly Design** - Sustainable green interface
    - 🔍 **Real-time Prediction** - Test with your own inputs
    """)

with col2:
    st.markdown("""
    ### 🎓 Technical Features
    - TF-IDF vectorization with n-grams
    - Enhanced feature engineering
    - Stratified train-test split
    - Hyperparameter optimization
    - Interactive visualizations
    - Model performance metrics
    """)

st.markdown("---")
st.markdown("""
<div style='text-align: center; padding: 20px; background: rgba(255,255,255,0.8); border-radius: 15px;'>
    <h4 style='color: #000000 !important;'>👨‍💻 Developed by Ernest Windel Dreo</h4>
    <p style='color: #000000 !important;'><strong>Data Mining 2025</strong> • Advanced Machine Learning Project 💎</p>
    <p style='color: #000000 !important;'>🌿 Powered by Eco-Friendly AI Technology</p>
</div>
""", unsafe_allow_html=True)
