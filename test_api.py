"""
Script de exemplo para testar a API localmente.
"""
import requests
import json


# URL base da API
BASE_URL = "http://localhost:8000"


def test_health():
    """Testa o endpoint de health check."""
    print("\n" + "="*60)
    print("Testando Health Check")
    print("="*60)
    
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


def test_metrics():
    """Testa o endpoint de métricas."""
    print("\n" + "="*60)
    print("Testando Métricas")
    print("="*60)
    
    response = requests.get(f"{BASE_URL}/metrics")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


def test_prediction():
    """Testa o endpoint de predição."""
    print("\n" + "="*60)
    print("Testando Predição")
    print("="*60)
    
    # Exemplo de dados (60 preços)
    # Em um cenário real, você usaria preços históricos reais
    test_prices = [150.0 + i * 0.5 for i in range(60)]
    
    payload = {
        "prices": test_prices
    }
    
    response = requests.post(
        f"{BASE_URL}/predict",
        json=payload
    )
    
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


def test_batch_prediction():
    """Testa o endpoint de predição em batch."""
    print("\n" + "="*60)
    print("Testando Predição em Batch")
    print("="*60)
    
    # Criar 3 sequências de teste
    sequences = [
        [150.0 + i * 0.5 for i in range(60)],
        [155.0 + i * 0.3 for i in range(60)],
        [148.0 + i * 0.7 for i in range(60)]
    ]
    
    payload = {
        "sequences": sequences
    }
    
    response = requests.post(
        f"{BASE_URL}/predict/batch",
        json=payload
    )
    
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


def main():
    """Executa todos os testes."""
    print("\n" + "="*70)
    print(" "*20 + "TESTE DA API LSTM")
    print("="*70)
    
    try:
        # Testar health
        test_health()
        
        # Testar métricas
        try:
            test_metrics()
        except Exception as e:
            print(f"Aviso: {e}")
        
        # Testar predição simples
        test_prediction()
        
        # Testar predição em batch
        test_batch_prediction()
        
        print("\n" + "="*70)
        print(" "*20 + "TESTES CONCLUÍDOS")
        print("="*70 + "\n")
        
    except requests.exceptions.ConnectionError:
        print("\n✗ Erro: Não foi possível conectar à API")
        print("Certifique-se de que a API está rodando:")
        print("  python api/main.py")
        print("ou")
        print("  uvicorn api.main:app --reload\n")
    except Exception as e:
        print(f"\n✗ Erro: {str(e)}\n")


if __name__ == "__main__":
    main()
