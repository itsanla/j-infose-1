from pydantic import BaseModel, Field
from typing import Dict, List


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, example="halo bang, menu nya ada apa aja?")


class PredictResponse(BaseModel):
    text:          str
    label:         str
    confidence:    float
    probabilities: Dict[str, float]


class PredictBatchRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, example=[
        "halo bang, menu nya ada apa aja?",
        "batalin aja pesanan saya, keburu kenyang",
        "makanannya enak banget, bakal order lagi!",
    ])


class PredictBatchResponse(BaseModel):
    results: List[PredictResponse]
    total:   int
