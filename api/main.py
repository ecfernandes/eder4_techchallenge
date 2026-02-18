"""
API FastAPI para servir o modelo LSTM de predição de preços de ações.
"""
from fastapi import FastAPI, HTTPException, status, Request
from fastapi.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import joblib
from tensorflow import keras
import os
import sys
from datetime import datetime
import logging
import time

# Tentar importar psutil para monitoramento de recursos
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    logging.warning("psutil não disponível. Métricas de sistema limitadas.")

# Adicionar src ao path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from .schemas import (
    PredictionInput, 
    PredictionOutput, 
    HealthResponse,
    MetricsResponse,
    BatchPredictionInput,
    BatchPredictionOutput
)

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Criar aplicação FastAPI
app = FastAPI(
    title="LSTM Stock Price Predictor API",
    description="API para predição de preços de ações usando modelo LSTM",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# ============================================================================
# MIDDLEWARE DE MONITORAMENTO
# ============================================================================

@app.middleware("http")
async def monitor_performance(request: Request, call_next):
    """
    Middleware para monitorar tempo de resposta e adicionar headers de performance.
    
    Mede:
    - Tempo total de processamento da requisição
    - Adiciona header X-Process-Time com o tempo em segundos
    - Faz log de todas as requisições com tempo de resposta
    """
    start_time = time.time()
    
    # Processar a requisição
    response = await call_next(request)
    
    # Calcular tempo de processamento
    process_time = time.time() - start_time
    
    # Adicionar header HTTP com tempo de resposta
    response.headers["X-Process-Time"] = f"{process_time:.3f}"
    
    # Log formatado com informações da requisição
    logger.info(
        f"{request.method} {request.url.path} | "
        f"Status: {response.status_code} | "
        f"Time: {process_time:.3f}s"
    )
    
    return response

# ============================================================================
# CONFIGURAÇÃO DE CORS
# ============================================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# VARIÁVEIS GLOBAIS
# ============================================================================

# Variáveis globais para modelo e scaler
model = None
scaler = None
model_metrics = {}


def load_model_and_scaler():
    """Carrega o modelo e o scaler ao iniciar a API."""
    global model, scaler, model_metrics
    
    try:
        # Caminhos dos arquivos
        base_path = os.path.join(os.path.dirname(__file__), '..')
        model_path = os.path.join(base_path, 'models', 'lstm_model.keras')
        scaler_path = os.path.join(base_path, 'models', 'scaler.pkl')
        metrics_path = os.path.join(base_path, 'models', 'metrics.txt')
        
        # Carregar modelo
        if os.path.exists(model_path):
            model = keras.models.load_model(model_path)
            logger.info(f"✓ Modelo carregado de: {model_path}")
        else:
            logger.warning(f"⚠ Modelo não encontrado em: {model_path}")
            logger.warning("Execute o treinamento primeiro: python src/train.py")
        
        # Carregar scaler
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            logger.info(f"✓ Scaler carregado de: {scaler_path}")
        else:
            logger.warning(f"⚠ Scaler não encontrado em: {scaler_path}")
        
        # Carregar métricas
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                content = f.read()
                # Parse simples das métricas
                for line in content.split('\n'):
                    if 'MAE' in line and ':' in line:
                        model_metrics['mae'] = float(line.split(':')[1].strip())
                    elif 'RMSE' in line and ':' in line:
                        model_metrics['rmse'] = float(line.split(':')[1].strip())
                    elif 'MAPE' in line and ':' in line:
                        model_metrics['mape'] = float(line.split(':')[1].replace('%', '').strip())
            logger.info("✓ Métricas carregadas")
        
    except Exception as e:
        logger.error(f"✗ Erro ao carregar modelo/scaler: {str(e)}")


# Carregar modelo ao iniciar
@app.on_event("startup")
async def startup_event():
    """Evento executado ao iniciar a API."""
    logger.info("="*60)
    logger.info("Iniciando API LSTM Stock Predictor")
    logger.info("="*60)
    load_model_and_scaler()
    logger.info("="*60)


@app.get("/", include_in_schema=False)
async def root():
    """Redireciona automaticamente para a documentação Swagger."""
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Verifica o status da API e se o modelo está carregado."""
    return HealthResponse(
        status="healthy" if model is not None else "model_not_loaded",
        model_loaded=model is not None,
        version="1.0.0"
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["Metrics"])
async def get_metrics():
    """Retorna as métricas de desempenho do modelo."""
    if not model_metrics:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Métricas não disponíveis. Execute o treinamento primeiro."
        )
    
    return MetricsResponse(
        mae=model_metrics.get('mae', 0.0),
        rmse=model_metrics.get('rmse', 0.0),
        mape=model_metrics.get('mape', 0.0),
        model_info={
            "architecture": "LSTM",
            "sequence_length": 60,
            "features": 1
        }
    )


@app.get("/system/metrics", tags=["Monitoring"])
async def get_system_metrics():
    """
    Retorna métricas de utilização de recursos do sistema.
    
    Requer: psutil instalado (pip install psutil)
    
    Retorna:
    - CPU: Uso de CPU em porcentagem
    - Memória: Uso de RAM em MB e porcentagem
    - Threads: Número de threads ativas
    - Uptime: Tempo desde que a API foi iniciada
    """
    if not PSUTIL_AVAILABLE:
        return {
            "status": "limited",
            "message": "psutil não disponível. Instale com: pip install psutil",
            "timestamp": datetime.now().isoformat()
        }
    
    try:
        process = psutil.Process(os.getpid())
        
        # Métricas do processo
        memory_info = process.memory_info()
        memory_mb = memory_info.rss / 1024 / 1024
        
        # Métricas do sistema
        cpu_percent = psutil.cpu_percent(interval=0.1)
        system_memory = psutil.virtual_memory()
        
        return {
            "process": {
                "cpu_percent": process.cpu_percent(),
                "memory_mb": round(memory_mb, 2),
                "memory_percent": round(process.memory_percent(), 2),
                "threads": process.num_threads(),
                "status": process.status()
            },
            "system": {
                "cpu_percent": cpu_percent,
                "cpu_count": psutil.cpu_count(),
                "memory_total_gb": round(system_memory.total / (1024**3), 2),
                "memory_available_gb": round(system_memory.available / (1024**3), 2),
                "memory_used_percent": system_memory.percent
            },
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Erro ao coletar métricas do sistema: {str(e)}")
        return {
            "status": "error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }


@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"])
async def predict(input_data: PredictionInput):
    """
    Faz predição do próximo preço de fechamento.
    
    Requer uma sequência de 60 preços históricos.
    """
    if model is None or scaler is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modelo não está disponível. Execute o treinamento primeiro."
        )
    
    try:
        # Preparar dados
        prices = np.array(input_data.prices).reshape(-1, 1)
        
        # Normalizar
        prices_scaled = scaler.transform(prices)
        
        # Reshape para formato esperado pelo modelo [samples, timesteps, features]
        X = prices_scaled.reshape(1, 60, 1)
        
        # Fazer predição
        prediction_scaled = model.predict(X, verbose=0)
        
        # Inverter normalização
        prediction = scaler.inverse_transform(prediction_scaled)[0][0]
        
        # Calcular intervalo de confiança aproximado (±2%)
        confidence_interval = {
            "lower": float(prediction * 0.98),
            "upper": float(prediction * 1.02)
        }
        
        logger.info(f"Predição realizada: {prediction:.2f}")
        
        return PredictionOutput(
            predicted_price=float(prediction),
            confidence_interval=confidence_interval
        )
        
    except Exception as e:
        logger.error(f"Erro na predição: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erro ao fazer predição: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchPredictionOutput, tags=["Prediction"])
async def predict_batch(input_data: BatchPredictionInput):
    """
    Faz predições para múltiplas sequências.
    
    Útil para processar várias predições de uma vez.
    """
    if model is None or scaler is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modelo não está disponível. Execute o treinamento primeiro."
        )
    
    try:
        predictions = []
        
        for sequence in input_data.sequences:
            if len(sequence) != 60:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Cada sequência deve ter exatamente 60 preços"
                )
            
            # Preparar dados
            prices = np.array(sequence).reshape(-1, 1)
            prices_scaled = scaler.transform(prices)
            X = prices_scaled.reshape(1, 60, 1)
            
            # Fazer predição
            prediction_scaled = model.predict(X, verbose=0)
            prediction = scaler.inverse_transform(prediction_scaled)[0][0]
            predictions.append(float(prediction))
        
        logger.info(f"Batch de {len(predictions)} predições realizado")
        
        return BatchPredictionOutput(
            predictions=predictions,
            count=len(predictions)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Erro na predição batch: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erro ao fazer predição batch: {str(e)}"
        )


@app.post("/reload", tags=["Admin"])
async def reload_model():
    """Recarrega o modelo e scaler (útil após retreinamento)."""
    try:
        load_model_and_scaler()
        return {
            "status": "success",
            "message": "Modelo e scaler recarregados com sucesso",
            "model_loaded": model is not None,
            "scaler_loaded": scaler is not None
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erro ao recarregar modelo: {str(e)}"
        )


# Tratamento de erros
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Handler global para exceções."""
    logger.error(f"Erro não tratado: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Erro interno do servidor"}
    )


if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*70)
    print(" "*15 + "LSTM STOCK PREDICTOR API")
    print("="*70)
    print("\nIniciando servidor...")
    print("\nDocumentação interativa disponível em:")
    print("  → http://localhost:8000/docs (Swagger)")
    print("  → http://localhost:8000/redoc (ReDoc)")
    print("\n" + "="*70 + "\n")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
