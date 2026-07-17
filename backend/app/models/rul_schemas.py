"""
Request/response schemas for the RUL (Remaining Useful Life) prediction API.

These define exactly what shape of JSON the /predict endpoints expect and
return. FastAPI uses these for automatic validation (bad requests get a
clear 422 error instead of a confusing crash) and to generate the
interactive docs at /docs.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class SensorReading(BaseModel):
    """
    One row of CMAPSS-style input: the 3 operational settings plus 21
    sensor readings for a single engine at a single point in time.

    Field names match the training data exactly (op_setting_1..3,
    sensor_1..21) so a row can be sent to the API with no renaming.
    """

    op_setting_1: float
    op_setting_2: float
    op_setting_3: float
    sensor_1: float
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_5: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_10: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_16: float
    sensor_17: float
    sensor_18: float
    sensor_19: float
    sensor_20: float
    sensor_21: float

    model_config = {
        "json_schema_extra": {
            "example": {
                "op_setting_1": 0.0023,
                "op_setting_2": 0.0003,
                "op_setting_3": 100.0,
                "sensor_1": 518.67,
                "sensor_2": 642.13,
                "sensor_3": 1591.82,
                "sensor_4": 1400.6,
                "sensor_5": 14.62,
                "sensor_6": 21.61,
                "sensor_7": 553.36,
                "sensor_8": 2388.06,
                "sensor_9": 9046.19,
                "sensor_10": 1.3,
                "sensor_11": 47.47,
                "sensor_12": 521.66,
                "sensor_13": 2388.02,
                "sensor_14": 8138.62,
                "sensor_15": 8.4195,
                "sensor_16": 0.03,
                "sensor_17": 392.0,
                "sensor_18": 2388.0,
                "sensor_19": 100.0,
                "sensor_20": 39.06,
                "sensor_21": 23.419,
            }
        }
    }


class PredictRequest(BaseModel):
    """Request body for single-engine prediction: one sensor reading, with
    an optional identifier so the caller can match the response back to a
    specific engine/asset in their own system."""

    engine_id: Optional[str] = Field(
        default=None,
        description="Optional caller-supplied identifier (e.g. asset tag), echoed back in the response.",
    )
    readings: SensorReading


class PredictResponse(BaseModel):
    """Response for a single prediction."""

    engine_id: Optional[str] = None
    predicted_rul: float = Field(description="Predicted Remaining Useful Life, in cycles.")
    rul_cap: float = Field(description="The RUL cap used during model training; predictions are bounded by this value.")


class BatchPredictRequest(BaseModel):
    """Request body for batch prediction: a list of sensor readings, each
    optionally tagged with an engine_id."""

    items: List[PredictRequest] = Field(
        description="List of engines to predict RUL for.",
        min_length=1,
    )


class BatchPredictResponse(BaseModel):
    """Response for a batch prediction: one result per input item, in the
    same order as the request."""

    results: List[PredictResponse]


class ModelInfoResponse(BaseModel):
    """Metadata about the currently loaded model, useful for confirming
    which model version is live and how it was evaluated."""

    model_path: str
    feature_columns: List[str]
    rul_cap: float
    test_mae: Optional[float] = None
    test_rmse: Optional[float] = None
    test_nasa_score: Optional[float] = None