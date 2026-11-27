"""
Beyond Words: English Student Feedback Sentiment Analyzer
CBSE Class X Artificial Intelligence Project

Run:
  pip install pandas scikit-learn matplotlib streamlit
  streamlit run sentiment_app.py

This is an educational prototype. It uses a small, synthetic sample dataset.
Do not use it to make decisions about individual students or staff.
"""
from pathlib import Path
import re
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

DATA_FILE = Path(__file__).with_name("student_feedback_dataset.csv")
LABELS = ["negative", "neutral", "positive"]

# Simple, transparent keyword groups for a supplementary emotion hint.
# This is NOT a separately trained emotion-recognition model.
EMOTION_WORDS = {
    "joy / satisfaction": {"enjoy", "excellent", "helpful", "favourite", "interesting", "good", "motivated", "comfortable"},
    "frustration": {"difficult", "unclear", "noisy", "late", "damaged", "frequently", "problem", "cannot"},
    "concern": {"needs", "not", " 부족", "lack", "enough", "attention", "poor", "untidy"},
    "confidence": {"confidence", "improve", "encourages", "opportunities", "learn"}
}

ASPECTS = {
    "teaching and learning": ["teacher", "teachers", "lesson", "teaching", "homework", "feedback", "class"],
    "library and reading": ["library", "book", "books", "reading"],
    "technology": ["computer", "projector", "website", "online", "digital"],
    "facilities and cleanliness": ["classroom", "washroom", "water", "fan", "light", "seating", "clean"],
    "sports and activities": ["sports", "activity", "club", "assembly", "competition", "art", "music"],
    "transport and scheduling": ["bus", "timetable", "notice", "schedule", "queue"]
}

SUGGESTIONS = {
    "teaching and learning": "Review lesson instructions and provide clear, accessible support and feedback.",
    "library and reading": "Review book availability, opening arrangements and student reading needs.",
    "technology": "Check equipment regularly and record faults for timely maintenance.",
    "facilities and cleanliness": "Inspect the relevant facility and plan routine maintenance or cleaning.",
    "sports and activities": "Review equipment condition and make activity opportunities accessible.",
    "transport and scheduling": "Review communication of schedules and monitor recurring delays."
}

@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")
    df = pd.read_csv(DATA_FILE)
    df = df.dropna(subset=["text", "sentiment"])
    df["text"] = df["text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
    df = df[df["sentiment"].isin(LABELS)]
    return df

@st.cache_resource
def train_model():
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["sentiment"], test_size=0.25,
        random_state=42, stratify=df["sentiment"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, stop_words="english",
            ngram_range=(1, 2), max_features=3000
        )),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision_macro": precision_score(y_test, predictions, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, predictions, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, predictions, average="macro", zero_division=0),
        "report": classification_report(y_test, predictions, labels=LABELS, zero_division=0),
        "matrix": confusion_matrix(y_test, predictions, labels=LABELS),
        "y_test": y_test,
        "predictions": predictions,
        "test_size": len(y_test),
        "train_size": len(y_train)
    }
    return model, df, metrics

def clean_text(text):
    """Basic text cleaning: remove URLs, punctuation and extra spaces."""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def emotion_hint(text):
    words = set(re.findall(r"[a-z']+", text.lower()))
    scores = {name: len(words.intersection(vocab)) for name, vocab in EMOTION_WORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "no clear keyword-based hint"

def find_aspects(text):
    words = set(re.findall(r"[a-z']+", text.lower()))
    found = []
    for aspect, keywords in ASPECTS.items():
        if words.intersection(keywords):
            found.append(aspect)
    return found

def make_suggestions(text, sentiment):
    aspects = find_aspects(text)
    if sentiment != "negative":
        return ["Continue collecting balanced feedback and review recurring themes."]
    if not aspects:
        return ["Review the comment manually; the system could not identify a clear topic."]
    return [SUGGESTIONS[a] for a in aspects]

st.set_page_config(page_title="Beyond Words | Sentiment Analyzer", page_icon="💬", layout="wide")
st.title("💬 Beyond Words")
st.subheader("AI-powered English student-feedback sentiment analysis")
st.caption("Class X AI project prototype • TF-IDF + Logistic Regression • Educational sample dataset")

try:
    model, df, metrics = train_model()
except Exception as exc:
    st.error(f"Could not load/train the model: {exc}")
    st.stop()

with st.sidebar:
    st.header("Project information")
    st.write("**Classes:** Positive, Neutral, Negative")
    st.write("**Model:** TF-IDF + Logistic Regression")
    st.write(f"**Dataset rows:** {len(df)}")
    st.info("The dataset contains invented example feedback, not real student records.")

tab1, tab2, tab3, tab4 = st.tabs(["Analyse feedback", "Dataset overview", "Model evaluation", "About & limitations"])

with tab1:
    st.markdown("### Enter one feedback comment")
    user_text = st.text_area(
        "Feedback text",
        value="The teachers explain lessons clearly, but the library needs more books.",
        height=120,
        placeholder="Type an English feedback sentence..."
    )
    if st.button("Analyse sentiment", type="primary"):
        if len(user_text.strip()) < 3:
            st.warning("Please enter a longer comment.")
        else:
            prediction = model.predict([user_text])[0]
            probabilities = model.predict_proba([user_text])[0]
            confidence = float(max(probabilities))
            emotion = emotion_hint(user_text)
            aspects = find_aspects(user_text)
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted sentiment", prediction.title())
            c2.metric("Model confidence", f"{confidence:.1%}")
            c3.metric("Keyword emotion hint", emotion.title())
            st.write("**Possible feedback topics:**", ", ".join(aspects) if aspects else "No topic keyword detected")
            st.write("**Suggested next step:**")
            for suggestion in make_suggestions(user_text, prediction):
                st.write("•", suggestion)
            st.caption("Confidence is the model's estimated class probability, not a guarantee that the answer is correct.")
            st.write("**Class probabilities**")
            prob_df = pd.DataFrame({"Sentiment": LABELS, "Probability": probabilities})
            st.bar_chart(prob_df.set_index("Sentiment"))

with tab2:
    st.markdown("### Dataset overview")
    st.write("The project uses a small, balanced, synthetic dataset created for demonstration.")
    counts = df["sentiment"].value_counts().reindex(LABELS, fill_value=0)
    st.bar_chart(counts)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption("Do not describe these invented examples as a survey of actual students.")

with tab3:
    st.markdown("### Evaluation on a held-out test set")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    b.metric("Macro precision", f"{metrics['precision_macro']:.1%}")
    c.metric("Macro recall", f"{metrics['recall_macro']:.1%}")
    d.metric("Macro F1-score", f"{metrics['f1_macro']:.1%}")
    st.write(f"Training examples: **{metrics['train_size']}** | Test examples: **{metrics['test_size']}**")
    st.text("Classification report\n" + metrics["report"])
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(
        confusion_matrix=metrics["matrix"], display_labels=[x.title() for x in LABELS]
    ).plot(ax=ax, colorbar=False)
    ax.set_title("Confusion Matrix")
    st.pyplot(fig)
    plt.close(fig)
    st.warning("A single split on a small synthetic dataset is only a classroom demonstration. It does not establish real-world performance.")

with tab4:
    st.markdown("### How the system works")
    st.write("1. The text is converted into numerical TF-IDF features.")
    st.write("2. Logistic Regression learns patterns associated with the three sentiment labels.")
    st.write("3. The trained model predicts the most likely sentiment for new text.")
    st.write("4. Separate keyword rules provide a rough emotion hint and identify feedback topics.")
    st.markdown("### Limitations")
    st.write("- Sarcasm, jokes, mixed opinions and context can confuse the classifier.")
    st.write("- Emotion and topic hints are keyword-based, not advanced emotion models.")
    st.write("- English-only prototype; it does not analyse Bengali or Hindi.")
    st.write("- Synthetic data may not represent the language used by real students.")
    st.write("- Do not use predictions to grade, discipline or profile people.")
    st.markdown("### Responsible use")
    st.write("Use voluntary, anonymous feedback; remove names and personal details; obtain permission before collecting real data; and let a human review any suggested action.")
