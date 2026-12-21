"""FastAPI inference microservice for employee attrition predictions.

Run locally:
    uvicorn api:app --reload --port 8000

Interactive OpenAPI docs:
    http://localhost:8000/docs
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import AttritionPredictor, InputValidationError, ModelLoadError, PredictionError

app = FastAPI(
    title="Employee Attrition Predictor API",
    description="REST inference service for attrition risk scoring, risk banding, and model metadata.",
    version="1.0.0",
)


class EmployeeFeatures(BaseModel):
    Age: int = Field(..., ge=18, le=70, examples=[29])
    Department: Literal["Sales", "Engineering", "HR", "Marketing", "Finance"] = Field(..., examples=["Sales"])
    MonthlyIncome: float = Field(..., gt=0, examples=[42000])
    YearsAtCompany: float = Field(..., ge=0, examples=[1])
    JobSatisfaction: int = Field(..., ge=1, le=5, examples=[2])
    WorkLifeBalance: int = Field(..., ge=1, le=5, examples=[2])
    PerformanceRating: int = Field(..., ge=1, le=5, examples=[3])
    OverTime: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    DistanceFromHome: float = Field(..., ge=0, examples=[25])


class PredictionResponse(BaseModel):
    prediction: Literal["Yes", "No"]
    probability: float
    risk_level: Literal["Low", "Medium", "High"]
    model_name: str
    threshold: float


class BatchPredictionRequest(BaseModel):
    employees: list[EmployeeFeatures] = Field(..., min_length=1, max_length=500)


@lru_cache(maxsize=1)
def get_predictor() -> AttritionPredictor:
    return AttritionPredictor()


@app.get("/health")
def health() -> dict[str, str]:
    try:
        predictor = get_predictor()
        return {"status": "ok", "model": str(predictor.bundle.get("model_name", "unknown"))}
    except ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/model/info")
def model_info() -> dict:
    try:
        bundle = get_predictor().bundle
        return {
            "model_name": bundle.get("model_name"),
            "threshold": bundle.get("threshold", 0.5),
            "imbalance_strategy": bundle.get("imbalance_strategy"),
            "calibrated": bundle.get("calibrated", False),
            "trained_at": bundle.get("trained_at"),
            "test_metrics": bundle.get("test_metrics"),
        }
    except ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict", response_model=PredictionResponse)
def predict(employee: EmployeeFeatures) -> PredictionResponse:
    try:
        result = get_predictor().predict(employee.model_dump())
        return PredictionResponse(**result.to_dict())
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc
    except (ModelLoadError, PredictionError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(payload: BatchPredictionRequest) -> list[PredictionResponse]:
    try:
        predictor = get_predictor()
        return [PredictionResponse(**predictor.predict(emp.model_dump()).to_dict()) for emp in payload.employees]
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors) from exc
    except (ModelLoadError, PredictionError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
