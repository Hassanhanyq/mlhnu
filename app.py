from pathlib import Path
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk

import joblib

MODEL_FILENAME = "best_classic.joblib"


def model_path():
    return Path(__file__).resolve().parent / MODEL_FILENAME


def load_pipeline():
    path = model_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path}\n\n"
            "Place best_classic.joblib in the same folder as app.py. "
            "The model artifact is distributed separately and is not committed to Git."
        )
    return joblib.load(path)


def predict_sentiment(model, text):
    probabilities = model.predict_proba([text])[0]
    classes = [str(label) for label in model.classes_]
    positive_idx = classes.index("positive")
    negative_idx = classes.index("negative")
    p_positive = float(probabilities[positive_idx])
    p_negative = float(probabilities[negative_idx])
    label = "POSITIVE" if p_positive >= p_negative else "NEGATIVE"
    return label, p_positive, p_negative


class SentimentApp:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.root.title("Review Sentiment Classifier")
        self.root.geometry("700x560")
        self.root.minsize(600, 480)

        main = ttk.Frame(root, padding=16)
        main.pack(fill="both", expand=True)

        ttk.Label(
            main,
            text="Product Review Sentiment Classifier",
            font=("TkDefaultFont", 16, "bold"),
        ).pack(anchor="w")

        ttk.Label(
            main,
            text=(
                "Paste a product review below and the model predicts whether "
                "it is positive or negative."
            ),
            wraplength=640,
        ).pack(anchor="w", pady=(4, 10))

        ttk.Label(main, text="Review text").pack(anchor="w")
        self.text_box = scrolledtext.ScrolledText(
            main,
            height=12,
            wrap="word",
            font=("TkDefaultFont", 11),
        )
        self.text_box.pack(fill="both", expand=True, pady=(4, 10))

        button_row = ttk.Frame(main)
        button_row.pack(fill="x", pady=(0, 10))
        ttk.Button(button_row, text="Predict", command=self.predict).pack(side="left")
        ttk.Button(button_row, text="Clear", command=self.clear).pack(side="left", padx=(8, 0))

        self.result_var = tk.StringVar(value="Enter a review to get a prediction.")
        self.result_label = ttk.Label(
            main,
            textvariable=self.result_var,
            font=("TkDefaultFont", 13, "bold"),
        )
        self.result_label.pack(anchor="w", pady=(0, 4))

        self.probability_var = tk.StringVar(value="")
        ttk.Label(main, textvariable=self.probability_var).pack(anchor="w")

        ttk.Label(
            main,
            text=(
                "Model: Logistic Regression over TF-IDF | "
                "Test F1 0.921, ROC-AUC 0.954 | "
                "507,426 leak-free cleaned Amazon appliance reviews"
            ),
            foreground="#555555",
            font=("TkDefaultFont", 9),
        ).pack(side="bottom", anchor="w", pady=(8, 0))

        self.text_box.focus_set()

    def predict(self):
        text = self.text_box.get("1.0", "end-1c").strip()
        if not text:
            messagebox.showwarning("Empty review", "Please enter a review first.")
            self.result_var.set("Please enter a review first.")
            self.probability_var.set("")
            self.result_label.configure(foreground="black")
            return

        try:
            label, p_positive, p_negative = predict_sentiment(self.model, text)
        except Exception as error:
            messagebox.showerror("Prediction error", f"Could not score this review:\n{error}")
            return

        if label == "POSITIVE":
            self.result_var.set("POSITIVE - the model reads this review as positive.")
            self.result_label.configure(foreground="#1b7f2a")
        else:
            self.result_var.set("NEGATIVE - the model reads this review as negative.")
            self.result_label.configure(foreground="#b3261e")

        self.probability_var.set(
            f"P(positive): {p_positive:.1%}    |    P(negative): {p_negative:.1%}"
        )

    def clear(self):
        self.text_box.delete("1.0", "end")
        self.result_var.set("Enter a review to get a prediction.")
        self.probability_var.set("")
        self.result_label.configure(foreground="black")
        self.text_box.focus_set()


def main():
    root = tk.Tk()
    try:
        model = load_pipeline()
    except FileNotFoundError as error:
        root.withdraw()
        messagebox.showerror("Model file missing", str(error))
        root.destroy()
        return
    SentimentApp(root, model)
    root.mainloop()


if __name__ == "__main__":
    main()
