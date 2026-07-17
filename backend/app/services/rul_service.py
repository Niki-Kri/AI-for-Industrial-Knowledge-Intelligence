"""
RUL prediction service — loads the trained Random Forest model (produced by
notebooks/cmapss_fd001_rf_baseline.py) and runs predictions against it.

Kept separate from the router (app/routers/rul.py) so the model-loading and
prediction logic can be tested or reused independently of the HTTP layer.

MODEL LOADING STRATEGY
------------------------
The model is loaded once, lazily, on first use, and cached in memory for
the lifetime of the server process (see @lru_cache on get_rul_service).
This avoids re-reading the ~MB-sized pickle file from disk on every single
API request, which would add unnecessary latency.

If the model file is missing (e.g. the training script hasn't been run
yet), a clear error is raised at load time rather than the API silently
returning nonsense predictions.
"""

from functools import lru_cache
from pathlib import Path
from typing import List

import pandas as pd

from app.core.config import get_settings
from app.models.rul_schemas import PredictRequest, PredictResponse


class ModelNotFoundError(RuntimeError):
    """Raised when the expected model .pkl file doesn't exist on disk."""


class RULPredictionService:
    """Wraps a loaded Random Forest RUL model and exposes simple predict
    methods. One instance is created per model file and reused across
    requests (see get_rul_service below)."""

    def __init__(self, model_path: Path):
        if not model_path.exists():
            raise ModelNotFoundError(
                f"Model file not found at {model_path}\n"
                f"Run notebooks/cmapss_fd001_rf_baseline.py first to train "
                f"and save the model, then restart the API server."
            )

        # Import pickle here (not at module top) so the API can still start
        # up and report a clear "model not found" error even if, for some
        # reason, the pickle contents are incompatible with the installed
        # scikit-learn version — the failure surfaces on first predict call
        # instead of blocking server startup entirely.
        import pickle

        with open(model_path, "rb") as f:
            bundle = pickle.load(f)

        self.model_path = model_path
        self.model = bundle["model"]
        self.feature_cols: List[str] = bundle["feature_cols"]
        self.rul_cap: float = bundle["rul_cap"]
        self.flat_sensors_dropped: List[str] = bundle.get("flat_sensors_dropped", [])
        self.test_mae = bundle.get("test_mae")
        self.test_rmse = bundle.get("test_rmse")
        self.test_nasa_score = bundle.get("test_nasa_score")

    def _to_feature_row(self, reading: PredictRequest) -> pd.DataFrame:
        """Convert one validated request into a single-row DataFrame with
        exactly the columns the model was trained on, in the right order.
        Any sensor the model dropped during training (near-constant
        sensors) is simply ignored here — the caller can still send it,
        it's just not used."""
        full_row = reading.readings.model_dump()
        selected = {col: full_row[col] for col in self.feature_cols}
        return pd.DataFrame([selected])

    def predict_one(self, request: PredictRequest) -> PredictResponse:
        row = self._to_feature_row(request)
        prediction = float(self.model.predict(row)[0])
        return PredictResponse(
            engine_id=request.engine_id,
            predicted_rul=round(prediction, 2),
            rul_cap=self.rul_cap,
        )

    def predict_batch(self, requests: List[PredictRequest]) -> List[PredictResponse]:
        # Built as a single batched DataFrame + one model.predict() call
        # rather than looping predict_one() per item — this is significantly
        # faster for Random Forest, which vectorizes well across rows.
        rows = [{**r.readings.model_dump()} for r in requests]
        df = pd.DataFrame(rows)[self.feature_cols]
        predictions = self.model.predict(df)
        return [
            PredictResponse(
                engine_id=req.engine_id,
                predicted_rul=round(float(pred), 2),
                rul_cap=self.rul_cap,
            )
            for req, pred in zip(requests, predictions)
        ]


@lru_cache
def get_rul_service() -> RULPredictionService:
    """Return a cached RULPredictionService, loading the model from disk
    only on the first call. FastAPI route handlers depend on this via
    `Depends(get_rul_service)` (see app/routers/rul.py)."""
    settings = get_settings()
    model_path = settings.models_dir / "cmapss_fd001_rf_baseline.pkl"
    return RULPredictionService(model_path)