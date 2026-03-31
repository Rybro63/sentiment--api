from pydantic import BaseModel, Field
from typing import Literal


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, example="This movie was absolutely fantastic!")


class PredictResponse(BaseModel):
    sentiment: Literal["positive", "negative", "uncertain"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    label: int  # raw label: 1 = positive, 0 = negative

    model_config = {"json_schema_extra": {"example": {"sentiment": "positive", "confidence": 0.94, "label": 1}}}


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, example=["Great film!", "Terrible waste of time."])


class BatchResponse(BaseModel):
    results: list[PredictResponse]
