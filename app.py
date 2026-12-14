
from pathlib import Path

import joblib
import streamlit as st


import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "spam_detector.joblib"

DATA_PATH = BASE_DIR / "data" / "SMSSpamCollection"

df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

df = df.dropna()

df = df.drop_duplicates(
    subset=["label", "message"]
)

st.subheader("📊 Dataset Overview")

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Total Messages",
        len(df)
    )

with col2:

    st.metric(
        "Spam Messages",
        int((df["label"] == "spam").sum())
    )

st.bar_chart(
    df["label"].value_counts()
)
st.set_page_config(
    page_title="AI Spam Detector",
    page_icon="📩",
    layout="centered"
)


st.title("📩 AI Spam Message Detector")

st.write(
    "Enter an SMS or short email message "
    "to check whether it is spam or legitimate."
)


@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():

    st.error(
        "Trained model not found. "
        "Run python train_model.py first."
    )

    st.stop()


model = load_model()


st.subheader("Message Analyzer")


message = st.text_area(
    "Enter your message here:",
    height=160,
    placeholder="Type or paste your message..."
)


if st.button("Check Message", type="primary"):

    if not message.strip():

        st.warning("Please enter a message first.")

    else:

        prediction = model.predict([message])[0]

        probabilities = model.predict_proba([message])[0]

        classes = list(model.classes_)

        spam_probability = probabilities[
            classes.index("spam")
        ]

        ham_probability = probabilities[
            classes.index("ham")
        ]


        st.divider()

        st.subheader("Prediction Result")


        if prediction == "spam":

            st.error("🚨 This message is classified as SPAM.")

        else:

            st.success("✅ This message is classified as HAM (Legitimate).")


        col1, col2 = st.columns(2)


        with col1:

            st.metric(
                "Spam Score",
                f"{spam_probability * 100:.2f}%"
            )


        with col2:

            st.metric(
                "Ham Score",
                f"{ham_probability * 100:.2f}%"
            )


        st.caption(
            "Scores are model probability estimates, "
            "not guaranteed real-world probabilities."
        )


st.divider()


st.subheader("How does this application work?")

st.write(
    "The application uses TF-IDF to convert text "
    "into numerical features and Logistic Regression "
    "to classify messages."
)


st.info(
    "This model was trained on an English SMS dataset. "
    "It may make mistakes, particularly on unfamiliar "
    "messages, new scam patterns or other languages."
)


st.caption(
    "Built with Python, NLP, Scikit-learn and Streamlit."
)
