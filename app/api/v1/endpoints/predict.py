from fastapi import APIRouter, HTTPException
from app.schemas.predict import (
    PredictRequest, PredictResponse,
    PredictBatchRequest, PredictBatchResponse,
)
from app.services.ml_service import predict as ml_predict

router = APIRouter()


@router.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    try:
        return PredictResponse(**ml_predict(request.text))
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediksi gagal: {str(e)}")


@router.post("/predict/batch", response_model=PredictBatchResponse)
def predict_batch(request: PredictBatchRequest):
    try:
        results = [PredictResponse(**ml_predict(t)) for t in request.texts]
        return PredictBatchResponse(results=results, total=len(results))
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediksi batch gagal: {str(e)}")
