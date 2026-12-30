import re
import joblib
import streamlit as st

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

NEWS_SAMPLE = (
    "WASHINGTON - The U.S. Senate voted on Tuesday to approve a $1.2 trillion spending bill, "
    "sending the measure to the president's desk hours before a government shutdown deadline, "
    "officials said. The vote was 68-32. A spokesman for the Senate majority leader said the "
    "chamber would take up a separate defense measure on Thursday. Republican lawmakers had "
    "sought deeper cuts, but Democratic leaders said the compromise protected funding for health "
    "programs, according to a statement released after the vote. The White House did not "
    "immediately respond to a request for comment."
)
BLOG_SAMPLE = (
    "WATCH: You won't believe what this politician just did on live video! Featured image via "
    "Getty Images. Read more and share this with your friends. Like and follow us for more. "
    "pic.twitter.com"
)

CSS = """
<style>
#MainMenu, footer { visibility: hidden; }
[data-testid="stHeader"] { background: transparent; }

.stApp {
    background: linear-gradient(160deg, #0B3D91 0%, #1565C0 50%, #1E88E5 100%);
    background-attachment: fixed;
}

.block-container {
    background: #FFFFFF;
    border-radius: 24px;
    padding: 2.5rem 2.5rem 2rem 2.5rem !important;
    margin-top: 2rem;
    max-width: 820px;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.30);
}

[data-testid="stSidebar"] { background: #0A2A66; }
[data-testid="stSidebar"] * { color: #FFFFFF !important; }

.hero-title { font-size: 2.4rem; font-weight: 800; color: #0B3D91; margin: 0; line-height: 1.15; }
.hero-title span { color: #1E88E5; }
.hero-sub { color: #44566C; margin: 0.5rem 0 1rem 0; font-size: 1.02rem; }
.badges { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 1.2rem; }
.badge {
    background: #EAF2FF; color: #0B3D91; border-radius: 999px;
    padding: 0.28rem 0.85rem; font-size: 0.82rem; font-weight: 600;
}

.stTextArea textarea {
    background: #F6FAFF;
    color: #0D1B2A;
    border: 1.5px solid #B7D0F5;
    border-radius: 14px;
}
.stTextArea textarea:focus { border-color: #1565C0; }

.stButton > button[kind="primary"],
[data-testid="stBaseButton-primary"] {
    background: linear-gradient(90deg, #1565C0, #1E88E5);
    border: none; border-radius: 999px; padding: 0.65rem 2.2rem; font-weight: 700;
}
.stButton > button[kind="primary"] p,
[data-testid="stBaseButton-primary"] p { color: #FFFFFF; }

.stButton > button[kind="secondary"],
[data-testid="stBaseButton-secondary"] {
    background: #FFFFFF; border: 1.5px solid #1565C0; border-radius: 999px;
}
.stButton > button[kind="secondary"] p,
[data-testid="stBaseButton-secondary"] p { color: #1565C0; font-weight: 600; }

.result-box {
    border-radius: 14px; padding: 1.1rem 1.3rem; margin-top: 1.2rem;
    font-size: 1.2rem; font-weight: 700;
}
.result-real { background: #E6F6EC; color: #11693A; border: 1.5px solid #8FD3AB; }
.result-fake { background: #FDECEC; color: #A61B1B; border: 1.5px solid #F2A3A3; }
.note { color: #6B7C93; font-size: 0.85rem; margin-top: 1.8rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer


def clean_text(text):
    text = text.lower()
    text = re.sub(r"\(reuters\)\s*-?\s*", "", text)
    text = re.sub(r"\breuters\b", "", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


model, vectorizer = load_model()


def known_word_stats(text):
    analyzer = vectorizer.build_analyzer()
    tokens = analyzer(clean_text(text))
    known = [t for t in tokens if t in vectorizer.vocabulary_]
    ratio = len(known) / len(tokens) if tokens else 0
    return len(known), ratio


def set_sample(value):
    st.session_state["article"] = value


if "article" not in st.session_state:
    st.session_state["article"] = ""

# ---------- Sidebar ----------
st.sidebar.title("📰 Fake News Detector")
page = st.sidebar.radio("Navigation", ["Home", "How It Works", "About"])
st.sidebar.caption("Built with NLP + Machine Learning")

# ---------- Home ----------
if page == "Home":
    st.markdown(
        """
        <p class="hero-title">Fake News <span>Detector</span></p>
        <p class="hero-sub">Paste a news article and the model predicts whether it is
        <b>Real</b> or <b>Fake</b> from its writing style and word patterns.</p>
        <div class="badges">
            <span class="badge">NLP + ML</span>
            <span class="badge">TF-IDF</span>
            <span class="badge">Logistic Regression</span>
            <span class="badge">~98% test accuracy</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    c1.button("Try a news-style sample", on_click=set_sample, args=(NEWS_SAMPLE,), use_container_width=True)
    c2.button("Try a blog-style sample", on_click=set_sample, args=(BLOG_SAMPLE,), use_container_width=True)

    text = st.text_area(
        "Article text", key="article", height=240,
        placeholder="Paste a full news article here...",
    )

    if st.button("Check", type="primary"):
        if not text.strip():
            st.warning("Please paste some text first.")
        else:
            known_count, known_ratio = known_word_stats(text)

            if known_count < 5 or known_ratio < 0.5:
                st.warning(
                    "This text does not look like an English news article, so the model "
                    "cannot give a reliable answer. Please paste a full news article."
                )
            else:
                if len(text.split()) < 50:
                    st.info("Short text detected. Results are more reliable with full articles (50+ words).")

                vec = vectorizer.transform([clean_text(text)])
                pred = model.predict(vec)[0]
                prob = float(model.predict_proba(vec)[0].max() * 100)

                if pred == 1:
                    st.markdown(
                        f'<div class="result-box result-real">✔ Real News ({prob:.1f}% confidence)</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="result-box result-fake">✖ Fake News ({prob:.1f}% confidence)</div>',
                        unsafe_allow_html=True,
                    )
                st.progress(min(prob / 100, 1.0))

    st.markdown(
        '<div class="note">Note: This model does not fact-check. It detects writing style and '
        "word patterns learned from the ISOT dataset (English, US political news).</div>",
        unsafe_allow_html=True,
    )

# ---------- How It Works ----------
elif page == "How It Works":
    st.markdown('<p class="hero-title">How It <span>Works</span></p>', unsafe_allow_html=True)
    st.markdown(
        """
1. **Cleaning:** the text is converted to lowercase and extra noise is removed.
2. **TF-IDF:** the text is converted into numbers. Words that are rare across articles get higher scores.
3. **Logistic Regression:** the model gives each word a weight and combines them into a Real/Fake prediction.
4. **Confidence:** shows how closely the text matches the writing style of the training data. It does not mean the story is true.
"""
    )

# ---------- About ----------
else:
    st.markdown('<p class="hero-title">About <span>the Project</span></p>', unsafe_allow_html=True)
    st.markdown(
        """
- **Dataset:** ISOT Fake and Real News Dataset (Kaggle), about 44,000 articles.
- **Model:** TF-IDF + Logistic Regression.
- **Test accuracy:** about 98%.
- **Limitation:** trained on English US political news. It does not verify facts and may be unreliable on other types of text.
"""
    )