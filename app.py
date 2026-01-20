from flask import Flask, render_template, request
import numpy as np
import pickle
import os

app = Flask(__name__)

# Load trained model safely
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")

with open(model_path, "rb") as file:
    model = pickle.load(file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        experience = float(request.form["experience"])
        prediction = model.predict([[experience]])
        salary = round(prediction[0], 2)

        return render_template(
            "index.html",
            prediction_text=f"Estimated Salary: ${salary}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text="Error: Please enter a valid number"
        )


if __name__ == "__main__":
    app.run(debug=True)
