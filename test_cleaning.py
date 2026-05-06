import pandas as pd
from src.preprocess import clean_text

print("Loading sample data...")

df = pd.read_csv("data/spam.csv", encoding="latin-1", nrows=50)

print("Cleaning started...")

df['clean_text'] = df['text'].apply(clean_text)

print("Cleaning finished!")

print(df[['text', 'clean_text']].head())
