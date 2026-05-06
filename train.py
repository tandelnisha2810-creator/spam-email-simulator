import pandas as pd
import torch
import re
from bs4 import BeautifulSoup

from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizer
from transformers import DistilBertForSequenceClassification
from transformers import Trainer, TrainingArguments


# =============================
# 1. HTML CLEANING FUNCTION
# =============================
def clean_text(text):
    # Remove HTML tags
    soup = BeautifulSoup(text, "html.parser")
    text = soup.get_text()

    # Remove special characters
    text = re.sub(r'[^a-zA-Z ]', ' ', text)

    # Lowercase
    text = text.lower()

    return text


# =============================
# 2. Load Dataset
# =============================
df = pd.read_csv("data/spam.csv", encoding="latin-1")

df = df[['text', 'spam']]
df = df.dropna()

df['text'] = df['text'].astype(str)
df['spam'] = df['spam'].astype(int)

# 🔥 CLEAN HTML HERE
df['text'] = df['text'].apply(clean_text)

# 🔥 SPEED: Use only 2000 samples
df = df.sample(2000, random_state=42).reset_index(drop=True)

df['label'] = df['spam']

print("Total Rows Used:", len(df))


# =============================
# 3. Split Data
# =============================
X = df['text'].tolist()
y = df['label'].tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =============================
# 4. Load Tokenizer
# =============================
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")


def tokenize(texts):
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=128
    )


train_enc = tokenize(X_train)
test_enc = tokenize(X_test)


# =============================
# 5. Dataset Class
# =============================
class SpamDataset(torch.utils.data.Dataset):

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


train_data = SpamDataset(train_enc, y_train)
test_data = SpamDataset(test_enc, y_test)


# =============================
# 6. Load Model
# =============================
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)


# =============================
# 7. Training Settings
# =============================
training_args = TrainingArguments(
    output_dir="./result",
    num_train_epochs=1,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_dir="./logs",
    logging_steps=50,
    learning_rate=2e-5,
    save_total_limit=1,
    report_to="none"
)


# =============================
# 8. Trainer
# =============================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=test_data
)


# =============================
# 9. Train
# =============================
print("\n🔥 Fast Training Started...\n")
trainer.train()


# =============================
# 10. Save Model
# =============================
model.save_pretrained("spam_model")
tokenizer.save_pretrained("spam_model")

print("\nTraining Completed ✅")
print("Model saved in folder: spam_model/")
