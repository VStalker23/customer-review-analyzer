# Customer Review Analyzer

A full-stack application that classifies English product reviews
as positive or negative using a trained machine-learning model.

## Features

- Analyze a single review.
- Upload a CSV containing multiple reviews.
- View positive and negative totals.
- Download predictions as CSV.
- Validate blank reviews and invalid uploads.
- Display loading states and API connection errors.

## Technology

- Frontend: React, Vite, CSS
- Backend: Python, FastAPI
- Machine learning: scikit-learn, TF-IDF, logistic regression
- Data processing: pandas
- Model storage: joblib

## Screenshots

### Single review analysis

![Single review prediction](screenshots/single-review.png)

### CSV analysis

![CSV sentiment results](screenshots/csv-results.png)

## Dataset

This project uses the Amazon subset of UCI's
Sentiment Labelled Sentences dataset.

- Original data: 1,000 labeled sentences.
- Labels: 0 = negative, 1 = positive.
- After duplicate and conflicting-label cleanup: 987 sentences.
- Training: 591 sentences.
- Validation: 198 sentences.
- Test: 198 sentences.

Source:
https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences

Attribution:
Kotzias, D. (2015). Sentiment Labelled Sentences [Dataset].
UCI Machine Learning Repository.
https://doi.org/10.24432/C57604

License: Creative Commons Attribution 4.0.

## Model and Evaluation

The model combines TF-IDF text features with logistic regression.

Five-fold cross-validation on the training set selected:

- Word unigrams: ngram_range=(1, 1)
- Logistic regression C=10.0
- Mean cross-validation macro F1: 0.810

After choosing the settings, the final model was trained on
training and validation data together. The test set remained
excluded until final evaluation.

Final test results:

- Accuracy: 80.30%
- Macro F1: approximately 0.80
- Test sentences: 198

Confusion matrix, with negative then positive class order:

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 80 | 20 |
| Positive | 19 | 79 |

## Run Locally on Windows

Install Python and Node.js LTS first.

### Backend

From the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The backend expects the trained model at:

```text
models/sentiment_model.joblib
```

If you need to generate it, place the Amazon dataset in `data/`
using the filename expected by Save the dataset as data/amazon_reviews.tsv., then run:

```powershell
.\.venv\Scripts\python.exe train.py
```

Start the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --reload
```

API documentation: http://127.0.0.1:8000/docs

### Frontend

In a separate terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.
Keep the backend running while using the frontend.

## CSV Format

The upload must include a column named `review`:

```csv
review
"The headphones sound great."
"The charger stopped working."
```

Limits:

- Maximum file size: 2 MB.
- Maximum reviews: 1,000.
- Maximum review length: 5,000 characters.
- Encoding: UTF-8.
- Blank review values are rejected.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Check API status |
| POST | /predict | Analyze one review |
| POST | /predict-csv | Analyze an uploaded CSV |

## Limitations

- Predicts positive or negative only; there is no neutral class.
- Trained on a small dataset of English product-review sentences.
- Can misinterpret negation, mixed opinions, and unfamiliar wording.
- Test results do not establish performance across other domains.
