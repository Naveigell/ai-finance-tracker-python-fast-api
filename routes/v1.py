import os
import pickle
import re
from typing import List, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from core.parsers.token import TokenParser, MONEY_PATTERN, DATE_PATTERN, RELATIVE_DATE_PATTERN

router = APIRouter()

MODEL_PATH = os.path.join("models", "svm", "LinearSVC_model.pkl")


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    prediction: str
    confidence_scores: dict
    extracted_money: List[str]
    extracted_dates: List[str]
    processed_text: str


class ClassesResponse(BaseModel):
    pengeluaran: List[str]
    pemasukan: List[str]


def load_model():
    """Load the trained SVM model from disk."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    return model


# Initialize model and token parser
model = load_model()
token_parser = TokenParser(masking=['<DATE>', '<AMOUNT>'])


def extract_money(text: str) -> List[str]:
    """Extract money amounts from text using the MONEY_PATTERN."""
    matches = MONEY_PATTERN.findall(text)
    return matches


def extract_dates(text: str) -> List[str]:
    """Extract dates from text using DATE_PATTERN and RELATIVE_DATE_PATTERN."""
    date_matches = DATE_PATTERN.findall(text)
    relative_matches = RELATIVE_DATE_PATTERN.findall(text)
    return date_matches + relative_matches


def get_confidence_scores(model, text: str) -> dict:
    """Get confidence scores for each class using decision function."""
    decision_scores = model.decision_function([text])[0]
    classes = model.classes_

    # Convert decision scores to pseudo-probabilities using sigmoid
    import numpy as np
    probabilities = 1 / (1 + np.exp(-decision_scores))

    # Normalize to sum to 1
    probabilities = probabilities / probabilities.sum()

    scores = {str(cls): float(prob) for cls, prob in zip(classes, probabilities)}
    return scores


@router.get("/classes", response_model=ClassesResponse)
async def get_classes():
    """
    Get the list of classes/categories the model can predict, grouped by type.

    Returns:
        ClassesResponse with classes grouped into pengeluaran and pemasukan
    """
    try:
        classes = model.classes_.tolist()

        pengeluaran = []
        pemasukan = []

        for cls in classes:
            cls_lower = cls.lower()
            if "income" in cls_lower or "pemasukan" in cls_lower or "masuk" in cls_lower:
                # Remove prefix
                clean_name = cls.split(",")[-1] if "," in cls else cls
                pemasukan.append(clean_name)
            else:
                # Remove prefix
                clean_name = cls.split(",")[-1] if "," in cls else cls
                pengeluaran.append(clean_name)

        return ClassesResponse(
            pengeluaran=pengeluaran,
            pemasukan=pemasukan
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get classes: {str(e)}")


@router.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Predict the category of a financial transaction text.

    Args:
        request: PredictRequest with 'text' field containing the transaction description

    Returns:
        PredictResponse with prediction, confidence scores, extracted money, dates, and processed text
    """
    try:
        # Extract money amounts from original text
        extracted_money = extract_money(request.text)

        # Extract dates from original text
        extracted_dates = extract_dates(request.text)

        # Preprocess the text using TokenParser
        processed_text = token_parser.parse(request.text)

        # Make prediction
        prediction = model.predict([processed_text])[0]

        # Get confidence scores
        confidence_scores = get_confidence_scores(model, processed_text)

        return PredictResponse(
            prediction=str(prediction),
            confidence_scores=confidence_scores,
            extracted_money=extracted_money,
            extracted_dates=extracted_dates,
            processed_text=processed_text
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
