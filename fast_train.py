import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
print("Loading dataset...")
df = pd.read_csv("data/spam.csv")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["spam"], test_size=0.2, random_state=42
)

# TF-IDF Vectorization
print("Vectorizing text...")
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train model
print("Training model...")
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Evaluate
print("Evaluating...")
y_pred = model.predict(X_test_tfidf)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

import joblib

# Save model
joblib.dump(model, "spam_model.pkl")

# Save vectorizer
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model saved successfully!")
