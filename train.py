import csv
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

import joblib

# Find the dataset relative to this script.
dataset_path = (
    Path(__file__).resolve().parent
    / "data"
    / "amazon_reviews.tsv"
)

# Load the dataset into a pandas DataFrame
df = pd.read_csv(
    dataset_path,
    sep="\t",
    names=["review", "label"],
    quoting=csv.QUOTE_NONE
    )

# Display the first few rows of the DataFrame to verify it loaded correctly
print(df.head())

# Display total number of reviews in the dataset
print("\nTotal reviews:", len(df))

print("\nLabel counts (0 = negative, 1 = positive):")
print(df['label'].value_counts())

# Display missing values in the dataset
print("\nMissing values:")
print(df.isnull().sum())

# Normalize text only to identify duplicates.
df["review_key"] = (
    df["review"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Remove empty reviews.
df = df[df["review_key"] != ""].copy()
# or this code
#df = df[df["review_key"].ne("")].copy()

# Remove sentences that have conflicting labels.
label_counts = df.groupby("review_key")["label"].nunique()
conflicting_reviews = label_counts[label_counts > 1].index
df = df[~df["review_key"].isin(conflicting_reviews)]

# Keep one copy of each review.
df = df.drop_duplicates(subset="review_key").copy()

print("\nReviews after cleaning:", len(df))

# Reserve 20% for the final test.
development, test = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["label"],
)

# Create training and validation sets from the remaining 80%.
train, validation = train_test_split(
    development,
    test_size=0.25,  # 0.25 x 0.8 = 0.2 of the total dataset
    random_state=42,
    stratify=development["label"],
)

print("Training reviews:", len(train))
print("Validation reviews:", len(validation))
print("Test reviews:", len(test))

# Convert review text into numbers, then learn sentiment patterns.

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", LogisticRegression(max_iter=1000)),
])

# Learn only from the training set.
model.fit(train["review"], train["label"])

# Predict labels for reviews the model did not train on.
predictions = model.predict(validation["review"])

print("\nValidation accuracy:")
print(f"{accuracy_score(validation['label'], predictions):.2%}")

# report for the validation set 
print("\nClassification report:")
print(classification_report(
    validation["label"],
    predictions,
    labels=[0, 1],
    target_names=["negative", "positive"],
    zero_division=0,
))

# print confusion matrix for the validation set
print("\nConfusion matrix:")
print(confusion_matrix(
    validation["label"],
    predictions,
    labels=[0, 1],
))

# Compare actual labels with model predictions.
results = validation[["review", "label"]].copy()
results["predicted"] = predictions

mistakes = results[results["label"] != results["predicted"]]

print("\nFirst 10 incorrect predictions:")

for row in mistakes.head(10).itertuples(index=False):
    actual = "positive" if row.label == 1 else "negative"
    predicted = "positive" if row.predicted == 1 else "negative"

    print(f"Review: {row.review}")
    print(f"Actual: {actual}, Predicted: {predicted}\n")


# Try individual words versus words + two-word phrases,
# and three strengths of regularization.
parameters = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "classifier__C": [0.1, 1.0, 10.0],
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

search = GridSearchCV(
    estimator=model,
    param_grid=parameters,
    cv=cv,
    scoring="f1_macro",
    n_jobs=1,
)

# Search using training data only.
search.fit(train["review"], train["label"])

print("\nBest settings:", search.best_params_)
print(f"Best average CV F1: {search.best_score_:.3f}")

# GridSearchCV automatically refits the winning model
# on all the training data.
best_model = search.best_estimator_

best_predictions = best_model.predict(validation["review"])

print("\nSelected model — validation results:")
print(classification_report(
    validation["label"],
    best_predictions,
    labels=[0, 1],
    target_names=["negative", "positive"],
    zero_division=0,
))

#
print("Confusion matrix:")
print(confusion_matrix(
    validation["label"],
    best_predictions,
    labels=[0, 1],
))

# Refit the selected configuration using training + validation data.
# The test set remains excluded.
final_model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            ngram_range=search.best_params_["tfidf__ngram_range"]
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            C=search.best_params_["classifier__C"],
            max_iter=1000,
        ),
    ),
])

final_model.fit(
    development["review"],
    development["label"],
)

# Final evaluation on the untouched test set.
test_predictions = final_model.predict(test["review"])

print("\nFINAL TEST RESULTS")
print(
    "Accuracy:",
    f"{accuracy_score(test['label'], test_predictions):.2%}",
)

print(classification_report(
    test["label"],
    test_predictions,
    labels=[0, 1],
    target_names=["negative", "positive"],
    zero_division=0,
))

print("Confusion matrix:")
print(confusion_matrix(
    test["label"],
    test_predictions,
    labels=[0, 1],
))


# Save both the text processing and classifier together.

model_dir = Path(__file__).resolve().parent / "models"
model_dir.mkdir(exist_ok=True)

model_path = model_dir / "sentiment_model.joblib"
joblib.dump(final_model, model_path)

print(f"\nSaved model to: {model_path}")