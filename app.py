from flask import Flask, render_template, request, redirect, url_for, session
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import sqlite3
from bs4 import BeautifulSoup
import re
import base64
import os
import requests

# Gmail API
from googleapiclient.discovery import build
from google_auth_oauthlib.flow import InstalledAppFlow
from google.oauth2.credentials import Credentials

app = Flask(__name__)
app.secret_key = "secret123"

# ================= DATABASE =================

def init_db():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        password TEXT,
        role TEXT
    )
    """)

    c.execute("SELECT * FROM users WHERE username='admin'")
    if not c.fetchone():
        c.execute("INSERT INTO users VALUES (NULL,'admin','1234','admin')")

    conn.commit()
    conn.close()

init_db()

# ================= MODEL =================

tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

model.load_state_dict(torch.load("distilbert_spam_model.pth", map_location="cpu"))
model.eval()

# ================= CLEAN =================

def clean_email(text):
    soup = BeautifulSoup(text, "html.parser")
    text = soup.get_text()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ================= PREDICT =================

def predict_spam(text):
    text = clean_email(text)

    inputs = tokenizer(text, padding=True, truncation=True,
                       max_length=128, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    return torch.argmax(outputs.logits).item()

# ================= WEBSITE FETCH =================

def fetch_website_text(url):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=5)

        soup = BeautifulSoup(response.text, "html.parser")

        for script in soup(["script", "style"]):
            script.extract()

        text = soup.get_text()
        text = re.sub(r'\s+', ' ', text).strip()

        return text[:1500]

    except:
        return ""

# ================= GMAIL =================

SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']

def get_gmail_service():
    creds = None

    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)

    if not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(
            "credentials.json", SCOPES
        )
        creds = flow.run_local_server(port=0)

        with open("token.json", "w") as token:
            token.write(creds.to_json())

    return build('gmail', 'v1', credentials=creds)

def get_multiple_emails(n=10):
    service = get_gmail_service()

    results = service.users().messages().list(userId='me', maxResults=n).execute()
    messages = results.get('messages', [])

    email_list = []

    for msg_data in messages:
        msg = service.users().messages().get(userId='me', id=msg_data['id']).execute()

        payload = msg['payload']
        parts = payload.get('parts')

        data = ""

        if parts:
            for part in parts:
                if part['mimeType'] == 'text/plain':
                    data = part['body']['data']
                    break
        else:
            data = payload['body']['data']

        decoded = base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
        decoded = BeautifulSoup(decoded, "html.parser").get_text()
        decoded = re.sub(r'\s+', ' ', decoded).strip()

        pred = predict_spam(decoded)
        result = "SPAM 🚨" if pred == 1 else "NOT SPAM ✅"

        email_list.append({
            "text": decoded[:200],
            "result": result
        })

    return email_list

# ================= HOME (🔥 FIXED BOTH WORK) =================

@app.route("/home", methods=["GET", "POST"])
def home():
    if "user" not in session:
        return redirect(url_for("login"))

    result = None
    url_result = None

    if request.method == "POST":

        # 🔹 EMAIL (ALWAYS RUN)
        text = request.form.get("email_text")

        if text and text.strip() != "":
            pred = predict_spam(text)
            result = "SPAM 🚨" if pred == 1 else "NOT SPAM ✅"

        # 🔹 URL (ALWAYS RUN)
        url = request.form.get("url")

        if url and url.strip() != "":
            content = fetch_website_text(url)

            suspicious_domains = [".xyz", ".tk", ".ml", ".ga", "free", "money", "win"]

            if any(x in url.lower() for x in suspicious_domains):
                url_result = "SPAM 🚨"

            elif not content or len(content) < 100:
                url_result = "SPAM 🚨"

            elif any(site in url.lower() for site in [
                "wikipedia.org", "google.com", "github.com", "stackoverflow.com"
            ]):
                url_result = "NOT SPAM ✅"

            else:
                spam_keywords = [
                    "win", "free", "money", "click", "offer",
                    "urgent", "lottery", "prize", "credit card",
                    "login now", "verify account", "password"
                ]

                score = sum(1 for word in spam_keywords if word in content.lower())

                if score >= 2:
                    url_result = "SPAM 🚨"
                else:
                    pred = predict_spam(content)
                    url_result = "SPAM 🚨" if pred == 1 else "NOT SPAM ✅"

    return render_template("index.html", result=result, url_result=url_result)

# ================= GMAIL =================

@app.route("/gmail-check")
def gmail_check():
    if "user" not in session:
        return redirect(url_for("login"))

    emails = get_multiple_emails(10)
    return render_template("gmail.html", emails=emails)

# ================= LOGIN =================

@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = sqlite3.connect("database.db")
        c = conn.cursor()

        c.execute("SELECT * FROM users WHERE username=? AND password=?",
                  (username, password))
        user = c.fetchone()

        conn.close()

        if user:
            session["user"] = username
            return redirect(url_for("home"))

    return render_template("login.html")

# ================= LOGOUT =================

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ================= RUN =================

if __name__ == "__main__":
    app.run(debug=True)
    