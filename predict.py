import pickle
import re
from bs4 import BeautifulSoup

# Load saved model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))


def clean_email(raw_email):

    # Remove headers
    parts = raw_email.split("\n\n", 1)
    if len(parts) > 1:
        body = parts[1]
    else:
        body = raw_email

    # Remove HTML
    soup = BeautifulSoup(body, "html.parser")

    for tag in soup(["script", "style"]):
        tag.decompose()

    text = soup.get_text(separator=" ")

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove emails
    text = re.sub(r"\S+@\S+", "", text)

    # Remove special characters
    text = re.sub(r"[^a-zA-Z ]", " ", text)

    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Paste your full raw email here
raw_email = """PASTE YOUR EMAIL HERE"""

cleaned = clean_email(raw_email)

vectorized = vectorizer.transform([cleaned])
prediction = model.predict(vectorized)

if prediction[0] == 1:
    print("Spam")
else:
    print("Not Spam")
