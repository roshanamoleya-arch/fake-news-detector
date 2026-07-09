from flask import Flask, render_template, request
import os
import joblib
import PyPDF2

from src.data_preprocessing import clean_text

app = Flask(__name__)

# ---------------------------------------
# Project Directory
# ---------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------
# Load Trained Model & Vectorizer
# ---------------------------------------
model = joblib.load(
    os.path.join(BASE_DIR, "models", "fake_news_model.pkl")
)

vectorizer = joblib.load(
    os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")
)

# ---------------------------------------
# Home Page
# ---------------------------------------
@app.route("/")
def home():
    return render_template("index.html")


# ---------------------------------------
# Predict News
# ---------------------------------------
@app.route("/predict", methods=["POST"])
def predict():

    news = ""

    title = ""
    content = ""

    # Check uploaded file
    uploaded_file = request.files.get("newsfile")

    if uploaded_file and uploaded_file.filename != "":

        # Read TXT file
        if uploaded_file.filename.endswith(".txt"):

            news = uploaded_file.read().decode("utf-8")

        # Read PDF file
        elif uploaded_file.filename.endswith(".pdf"):

            pdf = PyPDF2.PdfReader(uploaded_file)

            for page in pdf.pages:

                text = page.extract_text()

                if text:
                    news += text

        else:
            news = ""

    else:

        # Read from text boxes
        title = request.form.get("title", "")
        content = request.form.get("content", "")

        news = title + " " + content

    # Clean Text
    news = clean_text(news)

    # Convert to TF-IDF
    news_vector = vectorizer.transform([news])

    # Predict
    prediction = model.predict(news_vector)

    if prediction[0] == 1:
        result = "✅ REAL NEWS"
    else:
        result = "❌ FAKE NEWS"

    return render_template(
        "index.html",
        prediction=result,
        title=title,
        content=content
    )


# ---------------------------------------
# Run Flask App
# ---------------------------------------
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)