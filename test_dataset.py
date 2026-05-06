import pandas as pd

print("Loading full dataset...")

df = pd.read_csv("data/spam.csv", encoding="latin-1")

print("Dataset loaded")

print("\nLabel counts:")
print(df['spam'].value_counts())

print("\nLast 5 rows:")
print(df.tail())
