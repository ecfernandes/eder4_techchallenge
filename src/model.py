"""
Módulo para definição e criação do modelo LSTM para predição de preços de ações.
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers, models, callbacks
import os


class LSTMStockPredictor:
    """Classe para criar e gerenciar modelo LSTM."""
    
    def __init__(self, sequence_length: int = 60, n_features: int = 1):
        """
        Inicializa o modelo.
        
        Args:
            sequence_length: Comprimento da sequência de entrada
            n_features: Número de features de entrada
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        self.history = None
        
    def build_model(self, lstm_units: list = [50, 50], 
                   dropout_rate: float = 0.2,
                   learning_rate: float = 0.001) -> keras.Model:
        """
        Constrói a arquitetura do modelo LSTM.
        
        Args:
            lstm_units: Lista com número de unidades para cada camada LSTM
            dropout_rate: Taxa de dropout para regularização
            learning_rate: Taxa de aprendizado do otimizador
            
        Returns:
            Modelo compilado
        """
        print("\n" + "="*60)
        print("Construindo Modelo LSTM")
        print("="*60)
        
        model = models.Sequential(name='LSTM_Stock_Predictor')
        
        # Primeira camada LSTM
        model.add(layers.LSTM(
            units=lstm_units[0],
            return_sequences=True if len(lstm_units) > 1 else False,
            input_shape=(self.sequence_length, self.n_features),
            name='lstm_1'
        ))
        model.add(layers.Dropout(dropout_rate, name='dropout_1'))
        
        # Camadas LSTM adicionais
        for i, units in enumerate(lstm_units[1:], start=2):
            return_seq = i < len(lstm_units)
            model.add(layers.LSTM(
                units=units,
                return_sequences=return_seq,
                name=f'lstm_{i}'
            ))
            model.add(layers.Dropout(dropout_rate, name=f'dropout_{i}'))
        
        # Camada de saída
        model.add(layers.Dense(units=1, name='output'))
        
        # Compilar modelo
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='mean_squared_error',
            metrics=['mae', 'mse']
        )
        
        self.model = model
        
        # Exibir resumo
        print("\nArquitetura do Modelo:")
        model.summary()
        print("="*60 + "\n")
        
        return model
    
    def get_callbacks(self, model_path: str = 'models/best_model.keras',
                     patience: int = 5) -> list:
        """
        Cria callbacks para treinamento.
        
        Args:
            model_path: Caminho para salvar o melhor modelo
            patience: Paciência para early stopping
            
        Returns:
            Lista de callbacks
        """
        # Criar diretório se não existir
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        callback_list = [
            # Salvar melhor modelo
            callbacks.ModelCheckpoint(
                filepath=model_path,
                monitor='val_loss',
                save_best_only=True,
                mode='min',
                verbose=1
            ),
            
            # Early stopping
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Reduzir learning rate quando necessário
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,  # Reduzido para acelerar
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # TensorBoard desabilitado devido a problemas com caminho acentuado
        # Para habilitar, use: tensorboard --logdir=logs
        
        return callback_list
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
             X_val: np.ndarray, y_val: np.ndarray,
             epochs: int = 100, batch_size: int = 32) -> keras.callbacks.History:
        """
        Treina o modelo.
        
        Args:
            X_train: Dados de treino
            y_train: Targets de treino
            X_val: Dados de validação
            y_val: Targets de validação
            epochs: Número de épocas
            batch_size: Tamanho do batch
            
        Returns:
            Histórico de treinamento
        """
        if self.model is None:
            raise ValueError("Modelo não foi construído. Execute build_model() primeiro!")
        
        print("\n" + "="*60)
        print("Iniciando Treinamento")
        print("="*60)
        print(f"Épocas: {epochs}")
        print(f"Batch size: {batch_size}")
        print(f"Amostras de treino: {len(X_train)}")
        print(f"Amostras de validação: {len(X_val)}")
        print("="*60 + "\n")
        
        # Obter callbacks
        callback_list = self.get_callbacks()
        
        # Treinar modelo
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callback_list,
            verbose=1
        )
        
        print("\n✓ Treinamento finalizado!")
        
        return self.history
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Avalia o modelo no conjunto de teste.
        
        Args:
            X_test: Dados de teste
            y_test: Targets de teste
            
        Returns:
            Dicionário com métricas
        """
        if self.model is None:
            raise ValueError("Modelo não existe!")
        
        print("\n" + "="*60)
        print("Avaliação no Conjunto de Teste")
        print("="*60)
        
        # Avaliar
        results = self.model.evaluate(X_test, y_test, verbose=0)
        
        # Fazer predições
        predictions = self.model.predict(X_test, verbose=0)
        
        # Calcular métricas adicionais
        mae = np.mean(np.abs(predictions - y_test))
        mse = np.mean((predictions - y_test) ** 2)
        rmse = np.sqrt(mse)
        
        # MAPE (Mean Absolute Percentage Error)
        # Evitar divisão por zero
        mask = y_test != 0
        mape = np.mean(np.abs((y_test[mask] - predictions[mask]) / y_test[mask])) * 100
        
        metrics = {
            'loss': results[0],
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'mape': mape
        }
        
        print(f"Loss: {metrics['loss']:.6f}")
        print(f"MAE: {metrics['mae']:.6f}")
        print(f"MSE: {metrics['mse']:.6f}")
        print(f"RMSE: {metrics['rmse']:.6f}")
        print(f"MAPE: {metrics['mape']:.2f}%")
        print("="*60 + "\n")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Faz predições.
        
        Args:
            X: Dados de entrada
            
        Returns:
            Predições
        """
        if self.model is None:
            raise ValueError("Modelo não existe!")
        
        return self.model.predict(X, verbose=0)
    
    def save_model(self, path: str = 'models/lstm_model.keras'):
        """Salva o modelo."""
        if self.model is None:
            raise ValueError("Modelo não existe!")
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        print(f"✓ Modelo salvo em: {path}")
    
    def load_model(self, path: str = 'models/lstm_model.keras'):
        """Carrega um modelo salvo."""
        self.model = keras.models.load_model(path)
        print(f"✓ Modelo carregado de: {path}")
        return self.model


def main():
    """Função principal para teste do modelo."""
    
    print("Criando modelo LSTM de exemplo...")
    
    # Criar modelo
    predictor = LSTMStockPredictor(sequence_length=60, n_features=1)
    
    # Construir arquitetura
    model = predictor.build_model(
        lstm_units=[50, 50],
        dropout_rate=0.2,
        learning_rate=0.001
    )
    
    print("\n✓ Modelo criado com sucesso!")
    print("Use o script train.py para treinar o modelo com dados reais.")


if __name__ == "__main__":
    main()
