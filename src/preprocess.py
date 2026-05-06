import re

def clean_text(text):
    # 1. lowercase
    text = text.lower()

    # 2. remove 'subject'
    text = re.sub(r"subject:", "", text)

    # 3. remove urls
    text = re.sub(r"http\S+", "", text)

    # 4. remove special characters
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # 5. remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text
