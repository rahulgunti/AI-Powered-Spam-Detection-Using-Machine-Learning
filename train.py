import pandas as pd
import re
import nltk
import joblib
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# ────────────────────────────────────────────────
# Load the correct Enron Spam dataset
# Path: adjust if your folder structure is different (e.g. just "enron_spam_data.csv")
file_path = "enron_spam_data/enron_spam_data.csv"   # or "enron_spam_data.csv" if unzipped directly

data = pd.read_csv(file_path, encoding="utf-8")     # UTF-8 usually works here; fallback to latin1 if needed

# Select and rename columns to match your downstream code
data = data[['Spam/Ham', 'Message']].copy()
data = data.rename(columns={
    'Spam/Ham': 'label',
    'Message': 'message'
})

# Map string labels → numeric (0 = ham, 1 = spam)
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Optional: drop any rows with missing message or label
data = data.dropna(subset=['message', 'label'])

print("Dataset loaded successfully!")
print(data.head(3))                  # quick sanity check
print(data['label'].value_counts())  # check class balance (~50/50 expected)
# ────────────────────────────────────────────────

# Better cleaning for email data
def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'http\S+', ' url ', text)          # URLs
    text = re.sub(r'\S+@\S+', ' email ', text)        # emails
    text = re.sub(r'\d+', ' number ', text)           # numbers
    text = re.sub(r'[^\w\s]', ' ', text)              # punctuation → space
    text = re.sub(r'\s+', ' ', text).strip()          # normalize spaces
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

data['clean_message'] = data['message'].apply(clean_text)

# Stronger TF-IDF (good choices already)
tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 3),     # unigrams + bigrams + trigrams → catches phrases
    min_df=2
)

X = tfidf.fit_transform(data['clean_message'])

# Labels already numeric
y = data['label'].values   # no need for LabelEncoder anymore

# Stratified split (keeps class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Logistic Regression with balanced weights (good for ~balanced data)
model = LogisticRegression(
    max_iter=3000,
    class_weight='balanced',
    solver='lbfgs'          # default, but explicit is fine
)

model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# Save model + vectorizer (important for inference!)
joblib.dump(model, "spam_model.pkl")
joblib.dump(tfidf, "vectorizer.pkl")

print("Model & vectorizer saved successfully ✅")