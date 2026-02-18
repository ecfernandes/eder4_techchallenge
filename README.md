# Tech Challenge 4 - Predição de Preços de Ações com LSTM

##  Descrição do Projeto

Este projeto implementa um modelo de Deep Learning utilizando redes neurais LSTM (Long Short Term Memory) para predição de preços de fechamento de ações da bolsa de valores. O projeto inclui toda a pipeline de desenvolvimento, desde a coleta de dados até o deploy de uma API REST.

##  Objetivos

- Coletar dados históricos de ações usando Yahoo Finance
- Implementar modelo LSTM para séries temporais
- Treinar e avaliar o modelo com métricas apropriadas (MAE, RMSE, MAPE)
- Criar API REST para servir o modelo
- Deploy e monitoramento da solução

##  Estrutura do Projeto

```
techchallenge_eder4/
│
├── api/                    # API FastAPI
│   ├── main.py            # Aplicação principal da API
│   └── schemas.py         # Schemas Pydantic
│
├── src/                   # Código fonte
│   ├── data_collector.py  # Coleta de dados do Yahoo Finance
│   ├── preprocessor.py    # Pré-processamento dos dados
│   ├── model.py           # Definição do modelo LSTM
│   └── train.py           # Script de treinamento
│
├── models/                # Modelos treinados salvos
│
├── data/                  # Dados brutos e processados
│
├── notebooks/             # Jupyter Notebooks para exploração
│
├── Dockerfile            # Container Docker
├── requirements.txt      # Dependências do projeto
└── README.md            # Este arquivo
```

##  Como Começar

### 1. Configuração do Ambiente

```bash
# O ambiente virtual já está criado em .venv
# Ativar o ambiente virtual (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Instalar dependências
pip install -r requirements.txt
```

### 2. Coleta de Dados

```python
# Execute o script de coleta de dados
python src/data_collector.py
```

### 3. Treinamento do Modelo

```python
# Execute o script de treinamento
python src/train.py
```

### 4. Executar a API

```bash
# Rodar localmente
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Testar a API

Acesse a documentação interativa em: `http://localhost:8000/docs`

## Modelo LSTM

### Arquitetura
- Camadas LSTM para captura de dependências temporais
- Dropout para regularização
- Dense layer para output
- Otimizador: Adam
- Loss: Mean Squared Error

### Métricas de Avaliação
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Square Error)
- **MAPE** (Mean Absolute Percentage Error)

##  Tecnologias Utilizadas

- **Python 3.13**
- **TensorFlow/Keras** - Deep Learning
- **yfinance** - Coleta de dados
- **FastAPI** - API REST
- **Docker** - Containerização
- **Pandas/NumPy** - Manipulação de dados
- **Matplotlib/Seaborn** - Visualização

##  Deploy

### Docker

```bash
# Build da imagem
docker build -t lstm-stock-predictor .

# Executar container
docker run -p 8000:8000 lstm-stock-predictor
```

##  Endpoints da API

- `GET /` - Health check
- `POST /predict` - Fazer predição
- `GET /metrics` - Métricas do modelo
- `GET /health` - Status da API

##  Autores

David Araujo de Moraes

david.a.moraes@hotmail.com
Ibni Borges dos Santos

ibni.borges@gmail.com
Ederson Carvalhar Fernandes

ederson.fernandes@gmail.com
Filipe Ferreira

filipeferreira359@gmail.com
Fernando Henrique Francesco de Oliveira

fernandohenriquefh@hotmail.com

- GitHub: [@ecfernandes](https://github.com/ecfernandes)
- Repositório: [eder4_techchallenge](https://github.com/ecfernandes/eder4_techchallenge)

##  Licença

Este projeto foi desenvolvido como parte do Tech Challenge da Pós-Graduação FIAP/Alura - Machine Learning Engineering.

##  Instituição

**FIAP/Alura - Pós-Graduação em Machine Learning Engineering**
- Fase 4: Deep Learning e IA
- Data: Fevereiro 2026
