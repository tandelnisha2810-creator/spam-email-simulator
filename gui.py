import tkinter as tk
from tkinter import messagebox
import joblib

# Load saved model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Prediction function
def check_spam():
    email_text = text_box.get("1.0", tk.END).strip()
    
    if not email_text:
        messagebox.showwarning("Warning", "Please enter email text!")
        return

    text_vector = vectorizer.transform([email_text])
    prediction = model.predict(text_vector)

    if prediction[0] == 1:
        result_label.config(text="Result: SPAM ❌", fg="red")
    else:
        result_label.config(text="Result: NOT SPAM ✅", fg="green")


# Create main window
root = tk.Tk()
root.title("Spam Email Detection Simulator")
root.geometry("600x400")

# Title label
title_label = tk.Label(root, text="Spam Email Detection System", font=("Arial", 16, "bold"))
title_label.pack(pady=10)

# Text box
text_box = tk.Text(root, height=10, width=60)
text_box.pack(pady=10)

# Predict button
check_button = tk.Button(root, text="Check Email", command=check_spam)
check_button.pack(pady=5)

# Result label
result_label = tk.Label(root, text="", font=("Arial", 14))
result_label.pack(pady=10)

# Run GUI
root.mainloop()
