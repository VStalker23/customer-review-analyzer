import csv
from io import StringIO

import pandas as pd
from fastapi import File, HTTPException, UploadFile

from pathlib import Path

#from httpcore2 import request
import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

app = FastAPI(title="Customer Review Analyzer")


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)

# Load the trained model once when the application starts.

model_path = (
    Path(__file__).resolve().parent
    / "models"
    / "sentiment_model.joblib"
)

model = joblib.load(model_path)

# class review request

class ReviewRequest(BaseModel):
    review: str = Field(min_length=1, max_length=5000)

    @field_validator("review")
    @classmethod
    def validate_review(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Review cannot be blank.")
        return value

class PredictionResponse(BaseModel):
    review: str
    sentiment: str


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: ReviewRequest):
    prediction = int(model.predict([request.review])[0])

    return PredictionResponse(
        review=request.review,
        sentiment="positive" if prediction == 1 else "negative",
    )

@app.post("/predict-csv")
async def predict_csv(file: UploadFile = File(...)):
    # Limit uploads to 2 MB.
    max_bytes = 2 * 1024 * 1024
    content = await file.read(max_bytes + 1)
    await file.close()

    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail="File must be 2 MB or smaller.",
        )

    try:
        # utf-8-sig also handles UTF-8 files saved with a BOM.
        text = content.decode("utf-8-sig")
        df = pd.read_csv(
            StringIO(text),
            dtype=str,
            keep_default_na=False,
            on_bad_lines="error",
            quoting=csv.QUOTE_MINIMAL,
        )
    except (UnicodeDecodeError, pd.errors.ParserError,
            pd.errors.EmptyDataError):
        raise HTTPException(
            status_code=400,
            detail="Upload a valid UTF-8 CSV file.",
        )

    if "review" not in df.columns:
        raise HTTPException(
            status_code=400,
            detail="CSV must contain a column named 'review'.",
        )

    if len(df) > 1000:
        raise HTTPException(
            status_code=400,
            detail="Upload at most 1,000 reviews at a time.",
        )

    reviews = df["review"].str.strip()

    if reviews.empty or reviews.eq("").any():
        raise HTTPException(
            status_code=400,
            detail="CSV must contain reviews with no blank review values.",
        )

    if reviews.str.len().gt(5000).any():
        raise HTTPException(
            status_code=400,
            detail="Each review must be 5,000 characters or fewer.",
        )

    # Predict all reviews in one call.
    predictions = model.predict(reviews.tolist())

    results = [
        {
            "review": review,
            "sentiment": "positive" if int(label) == 1 else "negative",
        }
        for review, label in zip(reviews, predictions)
    ]

    positive = sum(
        result["sentiment"] == "positive"
        for result in results
    )

    return {
        "total": len(results),
        "positive": positive,
        "negative": len(results) - positive,
        "results": results,
    }

