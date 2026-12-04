import os
import pickle
import uuid
from datetime import datetime
from io import BytesIO

from typing import List, Literal, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from starlette.responses import FileResponse, StreamingResponse

from core.parsers.date import DateParser
from core.parsers.text import TextParser
from core.parsers.token import TokenParser
from core.database import insert_mobile_data, get_all_mobile_data, get_mobile_data_by_uuid

router = APIRouter()

MODEL_PATH_PKL = os.path.join("models", "svm", "LinearSVC_model.pkl")
MODEL_PATH_JSON = os.path.join("models", "svm", "LinearSVC_model.json")

class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    prediction: str
    confidence_scores: dict
    extracted_money: List[object]
    extracted_dates: List[object]
    processed_text: str


class ClassesResponse(BaseModel):
    pengeluaran: List[str]
    pemasukan: List[str]


class MobileDataRequest(BaseModel):
    text: str
    prediction: str
    created_at: Optional[str] = None
    input_uuid: Optional[str] = None


class MobileDataBulkRequest(BaseModel):
    data: List[MobileDataRequest]


class MobileDataResponse(BaseModel):
    id: int
    uuid: str
    text: str
    prediction: str
    created_at: str


class MobileDataBulkResponse(BaseModel):
    uuids: List[str]
    count: int
    message: str


def load_model():
    """Load the trained SVM model from disk."""
    if not os.path.exists(MODEL_PATH_PKL):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH_PKL}")

    with open(MODEL_PATH_PKL, "rb") as f:
        model = pickle.load(f)

    return model


# Initialize model and token parser
model = load_model()
token_parser = TokenParser(masking=['<DATE>', '<AMOUNT>'])
text_parser = TextParser()
date_parser = DateParser()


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
        extracted_money = text_parser.extract_money(request.text)

        # Extract dates from original text
        extracted_dates = date_parser.extract_dates(request.text)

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


@router.get("/model/download")
async def model_download(type: Literal["pkl", "json"] = "pkl"):
    """
    Download the trained model file.

    Args:
        type: The format format to return ("pkl" for direct file download, "json" for a base64 encoded model wrapper)
    """
    if not os.path.exists(MODEL_PATH_PKL):
        raise HTTPException(status_code=404, detail="Model file not found on server.")

    try:
        if type == "pkl":
            return FileResponse(
                path=MODEL_PATH_PKL,
                filename="LinearSVC_model.pkl",
                media_type="application/octet-stream"
            )


        elif type == "json":
            if not os.path.exists(MODEL_PATH_JSON):
                raise HTTPException(status_code=404, detail="JSON model file not found.")

            with open(MODEL_PATH_JSON, "r", encoding="utf-8") as f:
                json_content = f.read()

            buffer = BytesIO(json_content.encode("utf-8"))

            return StreamingResponse(
                buffer,
                media_type="application/json",
                headers={
                    "Content-Disposition": "attachment; filename=LinearSVC_model.json"
                }
            )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process download: {str(e)}")


@router.post("/mobile-data", response_model=dict)
async def save_mobile_data(request: MobileDataRequest):
    """
    Save mobile input data to SQLite database for later retraining.

    Args:
        request: MobileDataRequest with text and prediction

    Returns:
        Dictionary with the uuid of the saved record
    """
    try:
        created_at = request.created_at if request.created_at else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        input_uuid = request.input_uuid if request.input_uuid else str(uuid.uuid4())

        unique_uuid = insert_mobile_data(
            text=request.text,
            prediction=request.prediction,
            input_uuid=input_uuid,
            created_at=created_at
        )
        
        return {"uuid": unique_uuid, "message": "Data saved successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save mobile data: {str(e)}")


@router.post("/mobile-data/bulk", response_model=MobileDataBulkResponse)
async def save_mobile_data_bulk(request: MobileDataBulkRequest):
    """
    Save multiple mobile input data records to SQLite database for later retraining.

    Args:
        request: MobileDataBulkRequest with list of MobileDataRequest objects

    Returns:
        MobileDataBulkResponse with list of uuids and count of inserted records
    """
    data_list = [{
        "text": item.text,
        "prediction": item.prediction,
        "uuid": item.input_uuid if item.input_uuid else str(uuid.uuid4()),
        "created_at": item.created_at if item.created_at else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    } for item in request.data]

    uuids: List[str] = []

    for data in data_list:
        try:
            input_uuid = insert_mobile_data(
                text=data["text"],
                prediction=data["prediction"],
                input_uuid=data["uuid"],
                created_at=data["created_at"]
            )

            uuids.append(input_uuid)
        except Exception as e:
            pass

    return MobileDataBulkResponse(
        uuids=uuids,
        count=len(uuids),
        message=f"Successfully saved {len(uuids)} records"
    )


@router.get("/mobile-data", response_model=List[MobileDataResponse])
async def get_mobile_data():
    """
    Retrieve all mobile data from the database for retraining.

    Returns:
        List of MobileDataResponse with all stored mobile data records
    """
    try:
        data = get_all_mobile_data()
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve mobile data: {str(e)}")


@router.get("/mobile-data/{uuid}", response_model=MobileDataResponse)
async def get_mobile_data_by_uuid_endpoint(uuid: str):
    """
    Retrieve a specific mobile data record by UUID.

    Args:
        uuid: The unique identifier of the record

    Returns:
        MobileDataResponse with the requested record
    """
    try:
        data = get_mobile_data_by_uuid(uuid)
        if not data:
            raise HTTPException(status_code=404, detail="Mobile data not found")
        return data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve mobile data: {str(e)}")


# @router.delete("/mobile-data/{uuid}")
# async def delete_mobile_data_endpoint(uuid: str):
#     """
#     Delete a mobile data record by UUID.
#
#     Args:
#         uuid: The unique identifier of the record to delete
#
#     Returns:
#         Dictionary with deletion status
#     """
#     try:
#         deleted = delete_mobile_data(uuid)
#         if not deleted:
#             raise HTTPException(status_code=404, detail="Mobile data not found")
#         return {"message": "Data deleted successfully"}
#     except HTTPException:
#         raise
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Failed to delete mobile data: {str(e)}")
