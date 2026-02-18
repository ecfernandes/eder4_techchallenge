"""
Módulo para pré-processamento dos dados de ações.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import os


class StockDataPreprocessor:
    """Classe para pré-processar dados de ações para modelo LSTM."""
    
    def __init__(self, data: pd.DataFrame, sequence_length: int = 60):
        """
        Inicializa o preprocessador.
        
        Args:
            data: DataFrame com dados históricos
            sequence_length: Número de dias para usar como entrada (janela temporal)
        """
        self.data = data.copy()
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.scaled_data = None
        
    def clean_data(self) -> pd.DataFrame:
        """
        Limpa os dados removendo valores ausentes.
        
        Returns:
            DataFrame limpo
        """
        print("Limpando dados...")
        print(f"Shape original: {self.data.shape}")
        print(f"Valores ausentes por coluna:\n{self.data.isnull().sum()}")
        
        # Remover linhas com valores ausentes
        self.data = self.data.dropna()
        
        print(f"Shape após limpeza: {self.data.shape}")
        
        return self.data
    
    def add_features(self) -> pd.DataFrame:
        """
        Adiciona features técnicas aos dados.
        
        Returns:
            DataFrame com novas features
        """
        print("\nAdicionando features técnicas...")
        
        # Médias móveis
        self.data['MA_7'] = self.data['Close'].rolling(window=7).mean()
        self.data['MA_21'] = self.data['Close'].rolling(window=21).mean()
        self.data['MA_50'] = self.data['Close'].rolling(window=50).mean()
        
        # Volatilidade (desvio padrão móvel)
        self.data['Volatility'] = self.data['Close'].rolling(window=21).std()
        
        # Retorno diário
        self.data['Daily_Return'] = self.data['Close'].pct_change()
        
        # Volume médio
        self.data['Volume_MA_7'] = self.data['Volume'].rolling(window=7).mean()
        
        # Remover NaN gerados pelos cálculos de rolling
        self.data = self.data.dropna()
        
        print(f"Features adicionadas. Shape: {self.data.shape}")
        print(f"Colunas: {list(self.data.columns)}")
        
        return self.data
    
    def scale_data(self, features: list = None) -> np.ndarray:
        """
        Normaliza os dados usando MinMaxScaler.
        
        Args:
            features: Lista de colunas para usar. Se None, usa apenas 'Close'
            
        Returns:
            Array numpy com dados normalizados
        """
        if features is None:
            features = ['Close']
        
        print(f"\nNormalizando dados usando features: {features}")
        
        # Selecionar features
        data_to_scale = self.data[features].values
        
        # Normalizar
        self.scaled_data = self.scaler.fit_transform(data_to_scale)
        
        print(f"Dados normalizados. Shape: {self.scaled_data.shape}")
        print(f"Range: [{self.scaled_data.min():.4f}, {self.scaled_data.max():.4f}]")
        
        return self.scaled_data
    
    def create_sequences(self, scaled_data: np.ndarray = None, 
                        target_column: int = 0) -> tuple:
        """
        Cria sequências temporais para o modelo LSTM.
        
        Args:
            scaled_data: Dados normalizados. Se None, usa self.scaled_data
            target_column: Índice da coluna target (padrão: 0 para 'Close')
            
        Returns:
            Tupla (X, y) com sequências de entrada e saída
        """
        if scaled_data is None:
            scaled_data = self.scaled_data
            
        if scaled_data is None:
            raise ValueError("Execute scale_data() primeiro!")
        
        print(f"\nCriando sequências temporais...")
        print(f"Tamanho da janela temporal: {self.sequence_length} dias")
        
        X, y = [], []
        
        for i in range(self.sequence_length, len(scaled_data)):
            X.append(scaled_data[i-self.sequence_length:i])
            y.append(scaled_data[i, target_column])
        
        X, y = np.array(X), np.array(y)
        
        print(f"✓ Sequências criadas!")
        print(f"Shape X (entrada): {X.shape}")
        print(f"Shape y (saída): {y.shape}")
        
        return X, y
    
    def train_test_split(self, X: np.ndarray, y: np.ndarray, 
                        train_size: float = 0.8) -> tuple:
        """
        Divide os dados em treino e teste.
        
        Args:
            X: Features
            y: Target
            train_size: Proporção de dados para treino
            
        Returns:
            Tupla (X_train, X_test, y_train, y_test)
        """
        split_idx = int(len(X) * train_size)
        
        X_train = X[:split_idx]
        X_test = X[split_idx:]
        y_train = y[:split_idx]
        y_test = y[split_idx:]
        
        print(f"\n{'='*60}")
        print("Divisão Treino/Teste")
        print(f"{'='*60}")
        print(f"Treino: {len(X_train)} amostras ({train_size*100:.0f}%)")
        print(f"Teste: {len(X_test)} amostras ({(1-train_size)*100:.0f}%)")
        print(f"{'='*60}\n")
        
        return X_train, X_test, y_train, y_test
    
    def save_scaler(self, output_path: str = 'models/scaler.pkl'):
        """Salva o scaler treinado."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        joblib.dump(self.scaler, output_path)
        print(f"✓ Scaler salvo em: {output_path}")
    
    def save_processed_data(self, X: np.ndarray, y: np.ndarray, 
                           output_path: str = 'data/processed_data.npz'):
        """Salva os dados processados."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        np.savez(output_path, X=X, y=y)
        print(f"✓ Dados processados salvos em: {output_path}")


def main():
    """Função principal para execução do script."""
    
    # Carregar dados
    print("Carregando dados...")
    data = pd.read_csv('data/raw_stock_data.csv', index_col=0, parse_dates=True)
    
    # Criar preprocessador
    preprocessor = StockDataPreprocessor(data, sequence_length=60)
    
    # Pipeline de preprocessamento
    preprocessor.clean_data()
    preprocessor.add_features()
    
    # Usar apenas Close para predição (simplificado)
    # Você pode adicionar mais features: ['Close', 'Volume', 'MA_7', etc]
    scaled_data = preprocessor.scale_data(features=['Close'])
    
    # Criar sequências
    X, y = preprocessor.create_sequences()
    
    # Dividir em treino/teste
    X_train, X_test, y_train, y_test = preprocessor.train_test_split(X, y, train_size=0.8)
    
    # Salvar scaler e dados
    preprocessor.save_scaler()
    preprocessor.save_processed_data(X, y)
    
    print("\n✓ Preprocessamento finalizado com sucesso!")


if __name__ == "__main__":
    main()
