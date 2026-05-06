import pandas as pd
from sklearn.model_selection import train_test_split
from src.preprocess import clean_text

print("Loading dataset...")

df = pd.read_csv("data/spam.csv", encoding="latin-1")

# Clean text
df['clean_text'] = df['text'].apply(clean_text)

print("Splitting dataset...")

X = df['clean_text']
y = df['spam']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Split completed!")

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nSpam distribution in training:")
print(y_train.value_counts())
