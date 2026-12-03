
import streamlit as st
import joblib
import re
import string


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SpamGuard AI | Text Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

    /* Main background */
    .stApp {
        background: #f4f7fc;
    }

    .block-container {
        max-width: 1250px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    /* Typography */
    h1, h2, h3 {
        color: #172554;
        font-weight: 700;
    }

    p {
        color: #64748b;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #101d35;
    }

    section[data-testid="stSidebar"] * {
        color: #e2e8f0;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e2e8f0;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
    }

    div[data-testid="stMetricLabel"] {
        color: #64748b;
    }

    div[data-testid="stMetricValue"] {
        color: #172554;
        font-weight: 750;
    }

    /* Containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: white;
        border-radius: 16px;
        border-color: #e2e8f0;
    }

    /* Input fields */
    div[data-testid="stTextArea"] textarea {
        background: #ffffff;
        border: 1px solid #dbe3ef;
        border-radius: 12px;
        color: #172554;
        font-size: 15px;
    }

    /* Buttons */
    div.stButton > button {
        border-radius: 10px;
        height: 46px;
        font-weight: 600;
        border: none;
        transition: 0.2s;
    }

    div.stButton > button[kind="primary"] {
        background: #2563eb;
        color: white;
    }

    div.stButton > button[kind="primary"]:hover {
        background: #1d4ed8;
    }

    /* Select boxes */
    div[data-baseweb="select"] {
        border-radius: 10px;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        font-weight: 600;
    }

    /* Divider */
    hr {
        border-color: #e2e8f0;
    }

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD MODEL AND VECTORIZER
# =====================================================

@st.cache_resource
def load_model():

    model = joblib.load("spam_model.pkl")

    tfidf = joblib.load("tfidf_vectorizer.pkl")

    return model, tfidf


try:

    model, tfidf = load_model()

except FileNotFoundError:

    st.error(
        "Model files not found. "
        "Please run preprocessing_model.py first."
    )

    st.stop()


# =====================================================
# 4. TEXT PREPROCESSING
# =====================================================

def clean_text(text):

    text = text.lower()

    text = re.sub(
        r"http\S+|www\S+",
        "",
        text
    )

    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    text = re.sub(
        r"\d+",
        "",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# =====================================================
# 5. SAMPLE MESSAGES
# =====================================================

examples = {

    "Select a sample message": "",

    "Normal - Meeting":
    "Hey, are we still meeting for lunch today? Let me know when you reach.",

    "Normal - Family":
    "Mom, I will be home by 8 pm. Please keep dinner ready.",

    "Normal - Office":
    "Hi team, the project review is scheduled for tomorrow morning.",

    "Spam - Prize":
    "Congratulations! You have won a free gift voucher. Click www.example.com to claim your prize now!",

    "Spam - Reward":
    "URGENT! You have been selected for a cash reward. Call now to claim your free prize!",

    "Spam - Lottery":
    "You have won a lottery worth 50000. Reply WIN to receive your cash prize."

}


# =====================================================
# 6. SAMPLE MESSAGE CALLBACK
# =====================================================

def update_sample():

    selected = st.session_state.sample_choice

    st.session_state.message_input = examples[selected]


if "message_input" not in st.session_state:
    st.session_state.message_input = ""

if "sample_choice" not in st.session_state:
    st.session_state.sample_choice = "Select a sample message"


# =====================================================
# 7. SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🛡️ SpamGuard AI")

    st.caption("TEXT INTELLIGENCE PLATFORM")

    st.divider()

    st.subheader("Project Overview")

    st.write("📌 SMS Spam Classification")

    st.write("🧠 Natural Language Processing")

    st.write("⚙️ Machine Learning")

    st.divider()

    st.subheader("Model Information")

    st.write("**Algorithm**")

    st.write("Multinomial Naive Bayes")

    st.write("**Feature Extraction**")

    st.write("TF-IDF Vectorization")

    st.write("**Dataset**")

    st.write("UCI SMS Spam Collection")

    st.divider()

    st.caption("Version 1.0 | NLP Project")

    st.caption("Built with Python & Streamlit")


# =====================================================
# 8. MAIN HEADER
# =====================================================

st.title("🛡️ SpamGuard AI")

st.subheader(
    "Intelligent SMS Classification Platform"
)

st.write(
    "Analyze messages, identify suspicious content, "
    "and understand text classification using NLP."
)

st.divider()


# =====================================================
# 9. DASHBOARD METRICS
# =====================================================

st.subheader("Platform Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "AI Technique",
        "TF-IDF",
        help="Converts text into numerical features."
    )

with col2:

    st.metric(
        "ML Algorithm",
        "Naive Bayes"
    )

with col3:

    st.metric(
        "Task",
        "Classification"
    )

with col4:

    st.metric(
        "Output Classes",
        "2 Classes"
    )


st.write("")


# =====================================================
# 10. MESSAGE ANALYSIS WORKSPACE
# =====================================================

st.subheader("Message Intelligence Workspace")

st.caption(
    "Enter a message or select a sample to start the analysis."
)

left, right = st.columns([1.5, 1])


# INPUT SECTION

with left:

    with st.container(border=True):

        st.markdown("### ✉️ Message Input")

        st.selectbox(
            "Choose a sample message",
            list(examples.keys()),
            key="sample_choice",
            on_change=update_sample
        )

        message = st.text_area(
            "Your Message",
            key="message_input",
            height=180,
            placeholder="Paste or type your SMS message here..."
        )

        st.caption(
            f"Characters entered: {len(message)}"
        )

        analyze = st.button(
            "🔍 Analyze Message",
            type="primary",
            use_container_width=True
        )


# INFORMATION SECTION

with right:

    with st.container(border=True):

        st.markdown("### ⚡ How It Works")

        st.write("**01. Text Preprocessing**")

        st.caption(
            "Cleaning and normalizing the input message."
        )

        st.write("**02. Feature Extraction**")

        st.caption(
            "Converting text into TF-IDF numerical features."
        )

        st.write("**03. Machine Learning**")

        st.caption(
            "Multinomial Naive Bayes predicts the message category."
        )

        st.write("**04. Prediction**")

        st.caption(
            "Displaying the predicted class and probability."
        )

    st.write("")

    with st.container(border=True):

        st.markdown("### 💡 Quick Tip")

        st.info(
            "Try both normal and spam examples to understand "
            "how the model classifies different messages."
        )


# =====================================================
# 11. MODEL PREDICTION
# =====================================================

if analyze:

    if not message.strip():

        st.warning("Please enter a message before analyzing.")

    else:

        # Preprocess input
        cleaned_message = clean_text(message)

        # Convert text to TF-IDF features
        message_vector = tfidf.transform(
            [cleaned_message]
        )

        # Predict class
        prediction = model.predict(
            message_vector
        )[0]

        # Calculate probabilities
        probabilities = model.predict_proba(
            message_vector
        )[0]

        ham_probability = float(probabilities[0]) * 100

        spam_probability = float(probabilities[1]) * 100

        confidence = max(
            ham_probability,
            spam_probability
        )


        # =================================================
        # 12. PREDICTION RESULT
        # =================================================

        st.divider()

        st.subheader("📊 Analysis Results")

        result_col, confidence_col = st.columns([1.2, 1])

        with result_col:

            with st.container(border=True):

                st.markdown("### Classification Result")

                if prediction == 1:

                    st.error("🚨 SPAM DETECTED")

                    st.write(
                        "This message has been classified as Spam."
                    )

                else:

                    st.success("✅ LEGITIMATE MESSAGE")

                    st.write(
                        "This message has been classified as Ham."
                    )

        with confidence_col:

            with st.container(border=True):

                st.markdown("### Model Confidence")

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                st.progress(
                    confidence / 100
                )

                st.caption(
                    "Estimated probability of the predicted class."
                )


        # =================================================
        # 13. PROBABILITY ANALYSIS
        # =================================================

        st.write("")

        st.subheader("Class Probability Distribution")

        probability_col1, probability_col2 = st.columns(2)

        with probability_col1:

            with st.container(border=True):

                st.markdown("### 🟢 Ham")

                st.metric(
                    "Probability",
                    f"{ham_probability:.2f}%"
                )

                st.progress(
                    ham_probability / 100
                )

        with probability_col2:

            with st.container(border=True):

                st.markdown("### 🔴 Spam")

                st.metric(
                    "Probability",
                    f"{spam_probability:.2f}%"
                )

                st.progress(
                    spam_probability / 100
                )


        # =================================================
        # 14. TEXT ANALYSIS
        # =================================================

        st.write("")

        st.subheader("Text Preprocessing Analysis")

        tab1, tab2, tab3 = st.tabs([
            "Original Message",
            "Cleaned Message",
            "Model Information"
        ])

        with tab1:

            st.markdown("**Original Input Text**")

            st.info(message)

        with tab2:

            st.markdown("**Preprocessed Text**")

            st.code(cleaned_message)

            st.caption(
                "Lowercasing, URL removal, punctuation removal, "
                "number removal and whitespace normalization."
            )

        with tab3:

            st.write("**Feature Extraction:** TF-IDF")

            st.write("**Classification Algorithm:** Multinomial Naive Bayes")

            st.write(
                "**Predicted Category:**",
                "Spam" if prediction == 1 else "Ham"
            )

            st.write(
                "**Input Feature Shape:**",
                message_vector.shape
            )


        # =================================================
        # 15. DISCLAIMER
        # =================================================

        st.warning(
            "Educational demonstration: model confidence is not "
            "a guarantee that a message is safe or harmful."
        )


# =====================================================
# 16. FOOTER
# =====================================================

st.divider()

footer_col1, footer_col2 = st.columns(2)

with footer_col1:

    st.caption(
        "🛡️ SpamGuard AI | NLP Text Classification"
    )

with footer_col2:

    st.caption(
        "Python • Scikit-learn • TF-IDF • Streamlit"
    )
