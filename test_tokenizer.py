import pandas as pd
from transformers import DistilBertTokenizer
from src.preprocess import clean_text

print("Loading dataset...")

df = pd.read_csv("data/spam.csv", encoding="latin-1")

# Clean text
df['clean_text'] = df['text'].apply(clean_text)

print("Loading tokenizer...")

tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

sample_text = df['clean_text'].iloc[0]

print("\nOriginal Text:\n")
print(sample_text[:200])

print("\nTokenizing...")

encoding = tokenizer(
    sample_text,
    padding="max_length",
    truncation=True,
    max_length=64,
    return_tensors="pt"
)

print("\nInput IDs:\n", encoding["input_ids"])
print("\nAttention Mask:\n", encoding["attention_mask"])
