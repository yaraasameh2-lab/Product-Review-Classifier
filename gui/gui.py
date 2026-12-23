
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
import joblib

# ==========================================
# 1. LOAD TRAINED MACHINE LEARNING MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "Models" / "final_review_pipeline.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found:\n{MODEL_PATH}\n\n"
        "Please run the Jupyter Notebook first."
    )

model = joblib.load(MODEL_PATH)


# ==========================================
# 2. SENTIMENT SETTINGS
# ==========================================

SENTIMENT_STYLES = {
    "positive": {
        "color": "#15803D",
        "emoji": "😊"
    },
    "neutral": {
        "color": "#B45309",
        "emoji": "😐"
    },
    "negative": {
        "color": "#B91C1C",
        "emoji": "😞"
    }
}


# ==========================================
# 3. ANALYZE REVIEW FUNCTION
# ==========================================

def analyze_review():

    review = review_input.get("1.0", "end").strip()

    if not review:
        messagebox.showwarning(
            "Missing Review",
            "Please enter a product review first."
        )
        return

    try:

        # Predict sentiment using the trained model
        prediction = str(model.predict([review])[0])

        sentiment_key = prediction.strip().lower()

        style = SENTIMENT_STYLES.get(
            sentiment_key,
            {
                "color": "#1D4ED8",
                "emoji": "🔎"
            }
        )

        # Display prediction
        result_label.config(
            text=f"{prediction} {style['emoji']}",
            fg=style["color"]
        )

        # Display confidence only if supported
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba([review])[0]

            confidence = max(probabilities) * 100

            confidence_label.config(
                text=f"Model Confidence: {confidence:.1f}%"
            )

        else:

            confidence_label.config(
                text="Confidence score is not available for this model."
            )

    except Exception as error:

        messagebox.showerror(
            "Prediction Error",
            str(error)
        )


# ==========================================
# 4. CLEAR FUNCTION
# ==========================================

def clear_review():

    review_input.delete("1.0", "end")

    result_label.config(
        text="Waiting for review...",
        fg="#334155"
    )

    confidence_label.config(text="")


# ==========================================
# 5. MAIN WINDOW
# ==========================================

root = tk.Tk()

root.title("Product Review Classifier")

root.geometry("820x650")

root.minsize(700, 580)

root.configure(bg="#F1F5F9")


# ==========================================
# 6. BUTTON STYLES
# ==========================================

style = ttk.Style()

style.theme_use("clam")

style.configure(
    "Primary.TButton",
    font=("Segoe UI", 11, "bold"),
    padding=(18, 12),
    background="#2563EB",
    foreground="white"
)

style.map(
    "Primary.TButton",
    background=[("active", "#1D4ED8")]
)

style.configure(
    "Secondary.TButton",
    font=("Segoe UI", 11),
    padding=(18, 12)
)


# ==========================================
# 7. HEADER SECTION
# ==========================================

header = tk.Frame(
    root,
    bg="#172554",
    height=145
)

header.pack(fill="x")

header.pack_propagate(False)


tk.Label(
    header,
    text="Product Review Classifier",
    font=("Segoe UI", 25, "bold"),
    fg="white",
    bg="#172554"
).pack(pady=(28, 5))


tk.Label(
    header,
    text="Customer Sentiment Analysis powered by Machine Learning",
    font=("Segoe UI", 11),
    fg="#BFDBFE",
    bg="#172554"
).pack()


# ==========================================
# 8. MAIN CONTENT
# ==========================================

main = tk.Frame(
    root,
    bg="#F1F5F9",
    padx=42,
    pady=30
)

main.pack(fill="both", expand=True)


tk.Label(
    main,
    text="Enter a Product Review",
    font=("Segoe UI", 15, "bold"),
    fg="#172554",
    bg="#F1F5F9"
).pack(anchor="w", pady=(0, 10))


# ==========================================
# 9. REVIEW INPUT BOX
# ==========================================

review_input = tk.Text(
    main,
    height=8,
    font=("Segoe UI", 12),
    wrap="word",
    relief="solid",
    bd=1,
    padx=14,
    pady=12,
    bg="white",
    fg="#0F172A",
    insertbackground="#0F172A"
)

review_input.pack(fill="x")


tk.Label(
    main,
    text="Enter your review in English, then click Analyze Review.",
    font=("Segoe UI", 9),
    fg="#64748B",
    bg="#F1F5F9"
).pack(anchor="w", pady=(7, 18))


# ==========================================
# 10. RESULT SECTION
# ==========================================

result_frame = tk.Frame(
    main,
    bg="white",
    padx=22,
    pady=20,
    highlightbackground="#CBD5E1",
    highlightthickness=1
)

result_frame.pack(fill="x", pady=(0, 20))


tk.Label(
    result_frame,
    text="PREDICTED SENTIMENT",
    font=("Segoe UI", 10, "bold"),
    fg="#64748B",
    bg="white"
).pack()


result_label = tk.Label(
    result_frame,
    text="Waiting for review...",
    font=("Segoe UI", 23, "bold"),
    fg="#334155",
    bg="white"
)

result_label.pack(pady=(10, 5))


confidence_label = tk.Label(
    result_frame,
    text="",
    font=("Segoe UI", 10),
    fg="#64748B",
    bg="white"
)

confidence_label.pack()


# ==========================================
# 11. BUTTONS
# ==========================================

button_frame = tk.Frame(
    main,
    bg="#F1F5F9"
)

button_frame.pack(fill="x")


analyze_button = ttk.Button(
    button_frame,
    text="Analyze Review",
    style="Primary.TButton",
    command=analyze_review
)

analyze_button.pack(
    side="left",
    expand=True,
    fill="x",
    padx=(0, 8)
)


clear_button = ttk.Button(
    button_frame,
    text="Clear",
    style="Secondary.TButton",
    command=clear_review
)

clear_button.pack(
    side="left",
    expand=True,
    fill="x",
    padx=(8, 0)
)


# ==========================================
# 12. FOOTER
# ==========================================

tk.Label(
    main,
    text="Machine Learning Model: Linear SVM | 3 Sentiment Classes",
    font=("Segoe UI", 9),
    fg="#64748B",
    bg="#F1F5F9"
).pack(pady=(22, 0))


# ==========================================
# 13. RUN APPLICATION
# ==========================================

root.mainloop()
