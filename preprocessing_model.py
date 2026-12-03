import pandas as pd
import re
import string
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# 1. LOAD DATASET
# Download and extract the UCI dataset, then place SMSSpamCollection
# in the same folder as this Python file.

df = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    names=["label", "message"]
)

print(df.head())
print("Dataset shape:", df.shape)
print(df.info())


# 2. DATA CLEANING
print("\nMissing values:")
print(df.isnull().sum())

df.drop_duplicates(inplace=True)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

print("\nClass distribution:")
print(df["label"].value_counts())


# 3. TEXT PREPROCESSING
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


df["clean_message"] = df["message"].apply(clean_text)

print("\nOriginal and cleaned messages:")
print(df[["message", "clean_message"]].head())


# 4. ENCODE TARGET VARIABLE
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})


# 5. SEPARATE FEATURES AND TARGET
X = df["clean_message"]
y = df["label"]


# 6. TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 7. TF-IDF VECTORIZATION
tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_train = tfidf.fit_transform(X_train)
X_test = tfidf.transform(X_test)


# 8. MODEL BUILDING
model = MultinomialNB()
model.fit(X_train, y_train)


# 9. MODEL PREDICTION
y_pred = model.predict(X_test)


# 10. MODEL EVALUATION
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# 11. SAVE MODEL AND VECTORIZER
joblib.dump(model, "spam_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")
