import re
from bs4 import BeautifulSoup

def clean_email(text):
    # Remove HTML
    soup = BeautifulSoup(text, "html.parser")
    text = soup.get_text()

    # Remove email headers
    text = re.sub(r"From:.*", "", text)
    text = re.sub(r"Subject:.*", "", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove special characters
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)

    return text.lower()