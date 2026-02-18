"""
Script principal para treinamento do modelo LSTM.
Este script executa toda a pipeline: coleta, preprocessamento e treinamento.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from data_collector import StockDataCollector
from preprocessor import StockDataPreprocessor
from model import LSTMStockPredictor


# Configurações de visualização
sns.set_style('darkgrid')
plt.rcParams['figure.figsize'] = (15, 8)


def plot_training_history(history, save_path='models/training_history.png'):
    """Plota o histórico de treinamento."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss
    ax1.plot(history.history['loss'], label='Treino', linewidth=2)
    ax1.plot(history.history['val_loss'], label='Validação', linewidth=2)
    ax1.set_title('Loss Durante Treinamento', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Loss (MSE)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # MAE
    ax2.plot(history.history['mae'], label='Treino', linewidth=2)
    ax2.plot(history.history['val_mae'], label='Validação', linewidth=2)
    ax2.set_title('MAE Durante Treinamento', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('MAE')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Gráfico de treinamento salvo em: {save_path}")
    plt.close()


def plot_predictions(y_true, y_pred, scaler, save_path='models/predictions.png'):
    """Plota as predições vs valores reais."""
    # Inverter normalização
    y_true_scaled = scaler.inverse_transform(y_true.reshape(-1, 1))
    y_pred_scaled = scaler.inverse_transform(y_pred.reshape(-1, 1))
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
    
    # Série temporal completa
    ax1.plot(y_true_scaled, label='Valor Real', linewidth=2, alpha=0.7)
    ax1.plot(y_pred_scaled, label='Predição', linewidth=2, alpha=0.7)
    ax1.set_title('Predições vs Valores Reais - Série Completa', 
                  fontsize=14, fontweight='bold')
    ax1.set_xlabel('Dias')
    ax1.set_ylabel('Preço de Fechamento ($)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Zoom nos últimos 100 dias
    zoom_days = min(100, len(y_true_scaled))
    ax2.plot(y_true_scaled[-zoom_days:], label='Valor Real', 
             linewidth=2, alpha=0.7, marker='o', markersize=3)
    ax2.plot(y_pred_scaled[-zoom_days:], label='Predição', 
             linewidth=2, alpha=0.7, marker='s', markersize=3)
    ax2.set_title(f'Zoom - Últimos {zoom_days} Dias', 
                  fontsize=14, fontweight='bold')
    ax2.set_xlabel('Dias')
    ax2.set_ylabel('Preço de Fechamento ($)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Gráfico de predições salvo em: {save_path}")
    plt.close()


def save_metrics(metrics, model_info, save_path='models/metrics.txt'):
    """Salva as métricas em arquivo."""
    with open(save_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("MÉTRICAS DO MODELO LSTM - PREDIÇÃO DE AÇÕES\n")
        f.write("="*60 + "\n\n")
        
        f.write("Informações do Modelo:\n")
        f.write(f"Data/Hora: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Símbolo: {model_info['symbol']}\n")
        f.write(f"Período: {model_info['period']}\n")
        f.write(f"Sequência: {model_info['sequence_length']} dias\n")
        f.write(f"Épocas treinadas: {model_info['epochs']}\n\n")
        
        f.write("Métricas de Desempenho:\n")
        f.write("-"*60 + "\n")
        f.write(f"Loss (MSE): {metrics['loss']:.6f}\n")
        f.write(f"MAE (Mean Absolute Error): {metrics['mae']:.6f}\n")
        f.write(f"MSE (Mean Squared Error): {metrics['mse']:.6f}\n")
        f.write(f"RMSE (Root Mean Squared Error): {metrics['rmse']:.6f}\n")
        f.write(f"MAPE (Mean Absolute Percentage Error): {metrics['mape']:.2f}%\n")
        f.write("="*60 + "\n")
    
    print(f"✓ Métricas salvas em: {save_path}")


def main():
    """Função principal de treinamento."""
    
    print("\n" + "="*70)
    print(" "*15 + "TECH CHALLENGE 4 - LSTM STOCK PREDICTION")
    print("="*70 + "\n")
    
    # ========================================================================
    # CONFIGURAÇÕES - AJUSTE AQUI CONFORME NECESSÁRIO
    # ========================================================================
    
    SYMBOL = 'AAPL'  # Símbolo da ação
    START_DATE = '2018-01-01'
    END_DATE = '2024-12-31'
    SEQUENCE_LENGTH = 60  # Janela temporal (60 dias)
    
    # Hiperparâmetros do modelo
    LSTM_UNITS = [50, 50]  # Duas camadas LSTM com 50 unidades cada
    DROPOUT_RATE = 0.2
    LEARNING_RATE = 0.001
    EPOCHS = 30  # Reduzido para acelerar treinamento
    BATCH_SIZE = 32
    
    # Divisão treino/validação/teste
    TRAIN_SIZE = 0.7
    VAL_SIZE = 0.15
    # TEST_SIZE = 0.15 (implícito)
    
    # ========================================================================
    # ETAPA 1: COLETA DE DADOS
    # ========================================================================
    
    print("\n[1/5] COLETANDO DADOS...")
    print("-" * 70)
    
    collector = StockDataCollector(
        symbol=SYMBOL,
        start_date=START_DATE,
        end_date=END_DATE
    )
    
    collector.get_info()
    data = collector.download_data()
    collector.save_data()
    
    # ========================================================================
    # ETAPA 2: PRÉ-PROCESSAMENTO
    # ========================================================================
    
    print("\n[2/5] PRÉ-PROCESSANDO DADOS...")
    print("-" * 70)
    
    preprocessor = StockDataPreprocessor(data, sequence_length=SEQUENCE_LENGTH)
    
    preprocessor.clean_data()
    preprocessor.add_features()
    
    # Normalizar (usando apenas Close para simplificar)
    scaled_data = preprocessor.scale_data(features=['Close'])
    
    # Criar sequências
    X, y = preprocessor.create_sequences()
    
    # Dividir dados: treino, validação, teste
    train_idx = int(len(X) * TRAIN_SIZE)
    val_idx = int(len(X) * (TRAIN_SIZE + VAL_SIZE))
    
    X_train = X[:train_idx]
    y_train = y[:train_idx]
    
    X_val = X[train_idx:val_idx]
    y_val = y[train_idx:val_idx]
    
    X_test = X[val_idx:]
    y_test = y[val_idx:]
    
    print(f"\nDivisão dos dados:")
    print(f"Treino: {len(X_train)} ({TRAIN_SIZE*100:.0f}%)")
    print(f"Validação: {len(X_val)} ({VAL_SIZE*100:.0f}%)")
    print(f"Teste: {len(X_test)} ({(1-TRAIN_SIZE-VAL_SIZE)*100:.0f}%)")
    
    # Salvar scaler
    preprocessor.save_scaler()
    
    # ========================================================================
    # ETAPA 3: CONSTRUÇÃO DO MODELO
    # ========================================================================
    
    print("\n[3/5] CONSTRUINDO MODELO...")
    print("-" * 70)
    
    predictor = LSTMStockPredictor(
        sequence_length=SEQUENCE_LENGTH,
        n_features=X_train.shape[2]
    )
    
    predictor.build_model(
        lstm_units=LSTM_UNITS,
        dropout_rate=DROPOUT_RATE,
        learning_rate=LEARNING_RATE
    )
    
    # ========================================================================
    # ETAPA 4: TREINAMENTO
    # ========================================================================
    
    print("\n[4/5] TREINANDO MODELO...")
    print("-" * 70)
    
    history = predictor.train(
        X_train, y_train,
        X_val, y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )
    
    # Plotar histórico de treinamento
    plot_training_history(history)
    
    # ========================================================================
    # ETAPA 5: AVALIAÇÃO E SALVAMENTO
    # ========================================================================
    
    print("\n[5/5] AVALIANDO MODELO...")
    print("-" * 70)
    
    # Avaliar no conjunto de teste
    metrics = predictor.evaluate(X_test, y_test)
    
    # Fazer predições no conjunto de teste
    y_pred = predictor.predict(X_test)
    
    # Plotar predições
    plot_predictions(y_test, y_pred, preprocessor.scaler)
    
    # Salvar modelo
    predictor.save_model('models/lstm_model.keras')
    
    # Salvar métricas
    model_info = {
        'symbol': SYMBOL,
        'period': f'{START_DATE} a {END_DATE}',
        'sequence_length': SEQUENCE_LENGTH,
        'epochs': len(history.history['loss'])
    }
    save_metrics(metrics, model_info)
    
    # ========================================================================
    # RESUMO FINAL
    # ========================================================================
    
    print("\n" + "="*70)
    print(" "*20 + "TREINAMENTO FINALIZADO COM SUCESSO!")
    print("="*70)
    print("\nArquivos gerados:")
    print("  ✓ models/lstm_model.keras - Modelo treinado")
    print("  ✓ models/best_model.keras - Melhor modelo (checkpoint)")
    print("  ✓ models/scaler.pkl - Scaler para normalização")
    print("  ✓ models/training_history.png - Gráfico de treinamento")
    print("  ✓ models/predictions.png - Gráfico de predições")
    print("  ✓ models/metrics.txt - Métricas detalhadas")
    print("\nPróximos passos:")
    print("  1. Revisar as métricas e gráficos")
    print("  2. Ajustar hiperparâmetros se necessário")
    print("  3. Executar a API: python api/main.py")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
