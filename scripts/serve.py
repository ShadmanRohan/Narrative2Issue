#!/usr/bin/env python3
"""FastAPI service for issue routing (optional deployment layer)."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI(
    title="Narrative2Issue",
    description="Bangla labour-law issue mapping from intake narratives",
    version="0.1.0",
)

_mapper = None


class PredictRequest(BaseModel):
    text: str = Field(..., description="Worker intake narrative")
    model: str = Field(default="text_embedding_3_large")


class PredictResponse(BaseModel):
    decision: str
    top3: list[dict]
    max_similarity: float
    margin: float
    abstain_reason: str = ""


def get_mapper(model: str):
    global _mapper
    from narrative2issue.inference import IssueMapper

    if _mapper is None:
        _mapper = IssueMapper.from_config(model_key=model)
    return _mapper


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    try:
        mapper = get_mapper(request.model)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Training data not available. See data/README.md.",
        )

    result = mapper.map_narrative(request.text)
    return PredictResponse(
        decision=result.decision,
        top3=result.top3,
        max_similarity=result.max_similarity,
        margin=result.margin,
        abstain_reason=result.abstain_reason,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
