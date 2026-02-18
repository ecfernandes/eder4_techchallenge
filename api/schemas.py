"""
Schemas Pydantic para validação de dados da API.
"""
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class PredictionInput(BaseModel):
    """Schema para entrada de predição."""
    
    prices: List[float] = Field(
        ...,
        description="Lista de preços históricos (últimos 60 dias)",
        min_items=60,
        max_items=60
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "prices": [150.0, 151.2, 149.8, 152.5] + [150.0] * 56
            }
        }


class PredictionOutput(BaseModel):
    """Schema para saída de predição."""
    
    predicted_price: float = Field(..., description="Preço predito para o próximo dia")
    confidence_interval: Optional[dict] = Field(None, description="Intervalo de confiança")
    timestamp: datetime = Field(default_factory=datetime.now, description="Timestamp da predição")
    
    class Config:
        json_schema_extra = {
            "example": {
                "predicted_price": 153.75,
                "confidence_interval": {
                    "lower": 151.20,
                    "upper": 156.30
                },
                "timestamp": "2026-02-04T10:30:00"
            }
        }


class HealthResponse(BaseModel):
    """Schema para resposta de health check."""
    
    status: str = Field(..., description="Status da API")
    model_loaded: bool = Field(..., description="Se o modelo está carregado")
    version: str = Field(..., description="Versão da API")
    timestamp: datetime = Field(default_factory=datetime.now)


class MetricsResponse(BaseModel):
    """Schema para resposta de métricas do modelo."""
    
    mae: float = Field(..., description="Mean Absolute Error")
    rmse: float = Field(..., description="Root Mean Squared Error")
    mape: float = Field(..., description="Mean Absolute Percentage Error")
    model_info: dict = Field(..., description="Informações do modelo")


class BatchPredictionInput(BaseModel):
    """Schema para predição em batch."""
    
    sequences: List[List[float]] = Field(
        ...,
        description="Lista de sequências de preços"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "sequences": [
                    [150.0, 151.2, 149.8] + [150.0] * 57,
                    [152.0, 153.1, 151.5] + [152.0] * 57
                ]
            }
        }


class BatchPredictionOutput(BaseModel):
    """Schema para saída de predição em batch."""
    
    predictions: List[float] = Field(..., description="Lista de preços preditos")
    count: int = Field(..., description="Número de predições")
    timestamp: datetime = Field(default_factory=datetime.now)
