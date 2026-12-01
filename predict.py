from pathlib import Path

import joblib


model_path = (
    Path(__file__).resolve().parent
    / "models"
    / "sentiment_model.joblib"
)

model = joblib.load(model_path)

labels = {
    0: "negative",
    1: "positive",
}

print("Enter a English product review: ")
print("Type 'exit' to quit.")

while True:
    review = input("\nReview: ").strip()

    if review.lower() == "exit":
        break

    if not review:
        print("Please enter a review.")
        continue

    prediction = model.predict([review])[0]
    print("Predicted sentiment:", labels[prediction])
