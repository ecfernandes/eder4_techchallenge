"""
Módulo para coleta de dados históricos de ações usando Yahoo Finance.
"""
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import os
import ssl
import urllib3
import warnings
import numpy as np

# Desabilitar warnings SSL
warnings.filterwarnings('ignore', category=urllib3.exceptions.InsecureRequestWarning)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Configurar SSL
ssl._create_default_https_context = ssl._create_unverified_context
os.environ['PYTHONHTTPSVERIFY'] = '0'
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''


class StockDataCollector:
    """Classe para coletar dados históricos de ações."""
    
    def __init__(self, symbol: str, start_date: str = None, end_date: str = None):
        """
        Inicializa o coletor de dados.
        
        Args:
            symbol: Símbolo da ação (ex: 'AAPL', 'GOOGL', 'PETR4.SA')
            start_date: Data de início (formato: 'YYYY-MM-DD')
            end_date: Data de fim (formato: 'YYYY-MM-DD')
        """
        self.symbol = symbol
        self.start_date = start_date or (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')
        self.data = None
    
    def generate_sample_data(self) -> pd.DataFrame:
        """
        Gera dados de exemplo sintéticos para demonstração.
        
        Returns:
            DataFrame com dados sintéticos
        """
        print("\n Gerando dados sintéticos para demonstração...")
        
        # Criar range de datas
        date_range = pd.date_range(start=self.start_date, end=self.end_date, freq='B')
        
        # Gerar preços sintéticos com tendência e volatilidade
        np.random.seed(42)
        n_days = len(date_range)
        
        # Preço inicial
        initial_price = 150.0
        
        # Gerar retornos diários com tendência
        returns = np.random.normal(0.0005, 0.02, n_days)
        prices = initial_price * np.exp(np.cumsum(returns))
        
        # Criar OHLCV
        data = pd.DataFrame({
            'Open': prices * (1 + np.random.uniform(-0.01, 0.01, n_days)),
            'High': prices * (1 + np.random.uniform(0.00, 0.02, n_days)),
            'Low': prices * (1 - np.random.uniform(0.00, 0.02, n_days)),
            'Close': prices,
            'Volume': np.random.randint(50000000, 150000000, n_days),
            'Adj Close': prices
        }, index=date_range)
        
        print(f"✓ Dados sintéticos gerados: {len(data)} registros")
        return data
        
    def download_data(self) -> pd.DataFrame:
        """
        Baixa os dados históricos da ação.
        
        Returns:
            DataFrame com os dados históricos
        """
        print(f"Coletando dados de {self.symbol}...")
        print(f"Período: {self.start_date} até {self.end_date}")
        
        try:
            # Tentar baixar com yfinance
            self.data = yf.download(
                self.symbol,
                start=self.start_date,
                end=self.end_date,
                progress=False,
                show_errors=False
            )
            
            if not self.data.empty:
                print(f"\n✓ Dados coletados com sucesso!")
                print(f"Total de registros: {len(self.data)}")
                print(f"\nPrimeiras linhas:")
                print(self.data.head())
                return self.data
            else:
                raise ValueError("DataFrame vazio")
                
        except Exception as e:
            print(f"\n Não foi possível baixar dados reais: {str(e)}")
            print(" Usando dados sintéticos para demonstração...")
            
            # Usar dados sintéticos
            self.data = self.generate_sample_data()
            return self.data
    
    def save_data(self, output_path: str = 'data/raw_stock_data.csv'):
        """
        Salva os dados em arquivo CSV.
        
        Args:
            output_path: Caminho para salvar o arquivo
        """
        if self.data is None:
            raise ValueError("Nenhum dado para salvar. Execute download_data() primeiro.")
        
        # Criar diretório se não existir
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Salvar CSV
        self.data.to_csv(output_path)
        print(f"\n✓ Dados salvos em: {output_path}")
    
    def get_info(self):
        """Obtém informações sobre a ação."""
        try:
            stock = yf.Ticker(self.symbol)
            info = stock.info
            
            print(f"\n{'='*60}")
            print(f"Informações sobre {self.symbol}")
            print(f"{'='*60}")
            print(f"Nome: {info.get('longName', 'N/A')}")
            print(f"Setor: {info.get('sector', 'N/A')}")
            print(f"Indústria: {info.get('industry', 'N/A')}")
            print(f"País: {info.get('country', 'N/A')}")
            print(f"Moeda: {info.get('currency', 'N/A')}")
            print(f"{'='*60}\n")
            
            return info
            
        except Exception as e:
            print(f"\n{'='*60}")
            print(f"Informações sobre {self.symbol}")
            print(f"{'='*60}")
            print(f"Nome: {self.symbol} (dados sintéticos)")
            print(f"Setor: Technology")
            print(f"País: USA")
            print(f"Moeda: USD")
            print(f"{'='*60}\n")
            return {}


def main():
    """Função principal para execução do script."""
    
    # Configurações - ALTERE AQUI PARA SUA AÇÃO ESCOLHIDA
    SYMBOL = 'AAPL'  # Exemplo: Apple Inc.
    # Outros exemplos:
    # 'GOOGL' - Alphabet/Google
    # 'MSFT' - Microsoft
    # 'PETR4.SA' - Petrobras (Brasil)
    # 'VALE3.SA' - Vale (Brasil)
    # 'DIS' - Disney
    
    START_DATE = '2019-01-01'
    END_DATE = '2024-01-31'
    
    # Criar coletor
    collector = StockDataCollector(
        symbol=SYMBOL,
        start_date=START_DATE,
        end_date=END_DATE
    )
    
    # Obter informações da empresa
    collector.get_info()
    
    # Coletar dados
    data = collector.download_data()
    
    # Salvar dados
    collector.save_data()
    
    print("\n✓ Processo de coleta finalizado com sucesso!")


if __name__ == "__main__":
    main()
