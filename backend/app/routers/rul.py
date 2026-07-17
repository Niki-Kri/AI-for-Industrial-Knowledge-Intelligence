"""
RUL (Remaining Useful Life) prediction endpoints.

Exposes the trained Random Forest model (notebooks/cmapss_fd001_rf_baseline.py)
over HTTP, so the frontend (or any other client) can request predictions
without needing Python or the model file locally.

ENDPOINTS
---------
POST /api/rul/predict         — single engine, one sensor reading in, one prediction out
POST /api/rul/predict/batch   — multiple engines at once
GET  /api/rul/model-info      — metadata about the currently loaded model

All routes are registered under the "/api/rul" prefix from app/main.py.
"""

from fastapi import APIRouter, Depends, HTTPException

from app.models.rul_schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from app.services.rul_service import ModelNotFoundError, RULPredictionService, get_rul_service

router = APIRouter()


def _load_service_or_503() -> RULPredictionService:
    """Shared dependency: load the model service, converting a missing
    model file into a clean HTTP 503 (Service Unavailable) instead of an
    unhandled exception. Keeps the "model not trained yet" case a normal,
    documented API response rather than a crash."""
    try:
        return get_rul_service()
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/predict", response_model=PredictResponse, tags=["RUL Prediction"])
def predict_rul(request: PredictRequest, service: RULPredictionService = Depends(_load_service_or_503)) -> PredictResponse:
    """
    Predict Remaining Useful Life for a single engine.

    Send the 3 operational settings and 21 sensor readings for one engine
    at one point in time; get back a predicted RUL in cycles.

    Example (curl):
        curl -X POST http://localhost:8000/api/rul/predict \\
          -H "Content-Type: application/json" \\
          -d '{"engine_id": "P-7002", "readings": {"op_setting_1": 0.0023, ...}}'

    See /docs for the full example payload (click "Try it out").
    """
    return service.predict_one(request)


@router.post("/predict/batch", response_model=BatchPredictResponse, tags=["RUL Prediction"])
def predict_rul_batch(
    request: BatchPredictRequest, service: RULPredictionService = Depends(_load_service_or_503)
) -> BatchPredictResponse:
    """
    Predict Remaining Useful Life for multiple engines in one call.

    More efficient than calling /predict repeatedly when scoring many
    engines at once (e.g. refreshing a fleet-wide dashboard) — the model
    runs one batched prediction instead of one per engine.
    """
    results = service.predict_batch(request.items)
    return BatchPredictResponse(results=results)


@router.get("/model-info", response_model=ModelInfoResponse, tags=["RUL Prediction"])
def get_model_info(service: RULPredictionService = Depends(_load_service_or_503)) -> ModelInfoResponse:
    """
    Return metadata about the currently loaded RUL model: which file it
    was loaded from, what features it expects, and its performance on the
    held-out test set at training time (useful for sanity-checking that
    the right model version is live).
    """
    return ModelInfoResponse(
        model_path=str(service.model_path),
        feature_columns=service.feature_cols,
        rul_cap=service.rul_cap,
        test_mae=service.test_mae,
        test_rmse=service.test_rmse,
        test_nasa_score=service.test_nasa_score,
    )