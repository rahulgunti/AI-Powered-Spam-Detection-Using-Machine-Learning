import streamlit as st
import joblib
import re
from nltk.corpus import stopwords
import nltk

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Load saved MultinomialNB model and TF-IDF vectorizer
model = joblib.load("spam_model.pkl")
tfidf = joblib.load("vectorizer.pkl")

# ✅ Same clean_text as spam_classifier.py (must match exactly)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', ' url ', text)      # replace URLs
    text = re.sub(r'\S+@\S+', ' email ', text)    # replace emails
    text = re.sub(r'\d+', ' number ', text)        # replace numbers
    text = re.sub(r'[^\w\s]', ' ', text)           # remove punctuation
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# ---- Streamlit UI ----
st.set_page_config(page_title="Spam Detector", page_icon="📩")
st.title("📩 Email Spam Detector")
st.markdown("Powered by **Multinomial Naive Bayes** + TF-IDF")

message = st.text_area("Enter Email Content", height=200, placeholder="Paste your email here...")

if st.button("🔍 Check Spam"):
    if message.strip() == "":
        st.warning("⚠️ Please enter a message.")
    else:
        cleaned = clean_text(message)
        vector = tfidf.transform([cleaned])   # sparse matrix — no .toarray() needed

        prob = model.predict_proba(vector)[0][1]  # spam probability

        # Progress bar to visualize spam confidence
        st.markdown("### Spam Probability")
        st.progress(float(prob))

        if prob > 0.6:   # tuned threshold for MultinomialNB (lower = more aggressive)
            st.error(f"🚨 Spam Detected! (Confidence: {prob:.2%})")
        else:
            st.success(f"✅ Not Spam (Confidence: {(1 - prob):.2%})")

        # Show cleaned text for debugging (optional)
        with st.expander("🔎 See cleaned text"):
            st.write(cleaned)


# import streamlit as st
# import joblib
# import re
# from nltk.corpus import stopwords
# import nltk

# nltk.download('stopwords')
# stop_words = set(stopwords.words('english'))

# model = joblib.load("spam_model.pkl")
# tfidf = joblib.load("vectorizer.pkl")

# def clean_text(text):
#     text = str(text).lower()
#     text = re.sub(r'http\S+', ' url ', text)
#     text = re.sub(r'\S+@\S+', ' email ', text)
#     text = re.sub(r'\d+', ' number ', text)
#     text = re.sub(r'[^\w\s]', ' ', text)
#     words = text.split()
#     words = [w for w in words if w not in stop_words]
#     return " ".join(words)

# st.title("📩 Advanced Email Spam Detector")

# message = st.text_area("Enter Email Content")

# if st.button("Check"):
#     if message.strip() == "":
#         st.warning("Please enter a message.")
#     else:
#         cleaned = clean_text(message)
#         vector = tfidf.transform([cleaned])

#         prob = model.predict_proba(vector)[0][1]  # spam probability

#         if prob > 0.55:   # 🔥 tuned threshold
#             st.error(f"🚨 Spam Detected! (Confidence: {prob:.2f})")
#         else:
#             st.success(f"✅ Not Spam (Confidence: {1-prob:.2f})")