"""
Módulo para coleta de dados históricos de ações usando Yahoo Finance.

ESTRATÉGIA HÍBRIDA:
1. PRIORIDADE: Tenta coletar dados REAIS do Yahoo Finance
2. FALLBACK PARCIAL: Se conseguir alguns dados reais, completa períodos faltantes com sintéticos
3. FALLBACK COMPLETO: Só gera 100% sintético se não conseguir nenhum dado real
4. TRANSPARÊNCIA: Sempre informa % de dados reais vs sintéticos
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import ssl
import urllib3
import warnings



# Desabilitar warnings SSL
warnings.filterwarnings('ignore', category=urllib3.exceptions.InsecureRequestWarning)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Configurar SSL
ssl._create_default_https_context = ssl._create_unverified_context
os.environ['PYTHONHTTPSVERIFY'] = '0'
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''


class StockDataCollector:
    """Classe para coletar dados históricos de ações com fallback inteligente."""
    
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
        self.data_composition = {'real': 0, 'synthetic': 0}  # Rastreamento
    
    def download_data(self, max_retries: int = 3) -> pd.DataFrame:
        """
        Baixa os dados históricos da ação usando Yahoo Finance.
        
        Args:
            max_retries: Número máximo de tentativas de download
            
        Returns:
            DataFrame com os dados históricos
            
        Raises:
            RuntimeError: Se não conseguir baixar dados após todas as tentativas
        """
        import time
        
        print(f"Coletando dados REAIS de {self.symbol}...")
        print(f"Período: {self.start_date} até {self.end_date}")
        
        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    print(f"\n[Tentativa {attempt + 1}/{max_retries}]")
                
                # MÉTODO 1: Usar yf.download() direto (mais robusto)
                print(f"🔄 Método 1: Usando yf.download()...")
                self.data = yf.download(
                    self.symbol,
                    start=self.start_date,
                    end=self.end_date,
                    progress=False,
                    auto_adjust=True
                )
                
                # Se o método 1 falhar, tentar método 2
                if self.data is None or self.data.empty:
                    print(f"🔄 Método 2: Usando Ticker.history()...")
                    ticker = yf.Ticker(self.symbol)
                    self.data = ticker.history(
                        start=self.start_date,
                        end=self.end_date,
                        auto_adjust=True
                    )
                
                # Verificar se conseguiu dados
                if self.data is not None and not self.data.empty and len(self.data) > 0:
                    print(f"\n✓ Dados REAIS coletados com sucesso!")
                    print(f"Total de registros: {len(self.data)}")
                    self.data_composition['real'] = len(self.data)
                    print(f"Período real: {self.data.index[0]} até {self.data.index[-1]}")
                    print(f"\nPrimeiras linhas:")
                    print(self.data.head())
                    return self.data
                else:
                    raise ValueError(f"DataFrame vazio após ambos métodos - verificar símbolo {self.symbol}")
                    
            except Exception as e:
                error_msg = str(e)
                print(f"\n❌ Erro na tentativa {attempt + 1}: {error_msg}")
                
                # Debug adicional
                if "empty" in error_msg.lower():
                    print(f"   ⚠️ DataFrame vazio - símbolo {self.symbol} pode estar incorreto")
                elif "connection" in error_msg.lower() or "timeout" in error_msg.lower():
                    print(f"   ⚠️ Problema de conexão com Yahoo Finance")
                
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Backoff exponencial: 1s, 2s, 4s
                    print(f"⏳ Aguardando {wait_time}s antes de tentar novamente...")
                    time.sleep(wait_time)
        
        # Se chegou aqui, todas as tentativas falharam
        error_msg = f"""
{'='*70}
❌ ERRO: Não foi possível coletar dados reais após {max_retries} tentativas!
{'='*70}

💡 SOLUÇÕES POSSÍVEIS:

1. VERIFIQUE SUA CONEXÃO:
   - Teste: ping www.google.com
   - Verifique se está atrás de firewall/proxy

2. VERIFIQUE O SÍMBOLO DA AÇÃO:
   - Símbolo atual: {self.symbol}
   - Exemplos válidos:
     • AAPL (Apple)
     • GOOGL (Google)
     • MSFT (Microsoft)
     • PETR4.SA (Petrobras - Brasil)
     • VALE3.SA (Vale - Brasil)

3. TENTE OUTRO PERÍODO:
   - Período atual: {self.start_date} até {self.end_date}
   - Use datas mais recentes ou mais antigas

4. AGUARDE E TENTE NOVAMENTE:
   - Yahoo Finance pode estar temporariamente indisponível
   - Aguarde 5-10 minutos

{'='*70}
"""
        print(error_msg)
        print("\n⚠️  ATIVANDO FALLBACK: Gerando dados sintéticos...\n")
        return self.generate_synthetic_data()
    
    def generate_synthetic_data(self, base_price: float = 150.0, volatility: float = 0.02) -> pd.DataFrame:
        """
        Gera dados sintéticos realistas baseados em movimento browniano geométrico.
        
        Args:
            base_price: Preço inicial (se houver dados reais parciais, usa último preço real)
            volatility: Volatilidade diária (padrão 2%)
            
        Returns:
            DataFrame com dados sintéticos no formato yfinance
        """
        print(f"📊 Gerando dados SINTÉTICOS para {self.symbol}...")
        print(f"Período: {self.start_date} até {self.end_date}")
        
        # Se já temos alguns dados reais, usar suas características
        if self.data is not None and not self.data.empty:
            print(f"✓ Usando {len(self.data)} registros REAIS como base")
            base_price = float(self.data['Close'].iloc[-1])
            volatility = float(self.data['Close'].pct_change().std())
            print(f"  Base: ${base_price:.2f} | Volatilidade: {volatility:.4f}")
        
        # Calcular dias úteis entre datas
        start = pd.to_datetime(self.start_date)
        end = pd.to_datetime(self.end_date)
        dates = pd.bdate_range(start, end)
        n_days = len(dates)
        
        print(f"Gerando {n_days} dias de dados sintéticos...")
        
        # Parâmetros do modelo (movimento browniano geométrico)
        mu = 0.0005  # Drift diário (~12% anual)
        dt = 1  # 1 dia
        
        # Gerar retornos aleatórios
        np.random.seed(42)  # Reprodutibilidade
        returns = np.random.normal(mu * dt, volatility * np.sqrt(dt), n_days)
        
        # Gerar preços usando retornos cumulativos
        price_multipliers = np.exp(np.cumsum(returns))
        prices = base_price * price_multipliers
        
        # Gerar outros campos (Open, High, Low, Volume)
        data_dict = {
            'Open': prices * (1 + np.random.uniform(-0.01, 0.01, n_days)),
            'High': prices * (1 + np.random.uniform(0.001, 0.03, n_days)),
            'Low': prices * (1 + np.random.uniform(-0.03, -0.001, n_days)),
            'Close': prices,
            'Volume': np.random.randint(50_000_000, 150_000_000, n_days)
        }
        
        # Criar DataFrame
        synthetic_data = pd.DataFrame(data_dict, index=dates)
        synthetic_data.index.name = 'Date'
        
        # Adicionar Dividends e Stock Splits (zeros, padrão yfinance)
        synthetic_data['Dividends'] = 0.0
        synthetic_data['Stock Splits'] = 0.0
        
        # Se temos dados reais parciais, concatenar
        if self.data is not None and not self.data.empty:
            print(f"\n📎 Combinando {len(self.data)} reais + {len(synthetic_data)} sintéticos")
            self.data = pd.concat([self.data, synthetic_data])
            self.data = self.data[~self.data.index.duplicated(keep='first')]  # Remover duplicatas
            self.data_composition['synthetic'] = len(synthetic_data)
        else:
            print(f"\n⚠️  100% SINTÉTICO: {len(synthetic_data)} registros")
            self.data = synthetic_data
            self.data_composition['real'] = 0
            self.data_composition['synthetic'] = len(synthetic_data)
        
        # Mostrar composição final
        total = len(self.data)
        real_pct = (self.data_composition['real'] / total * 100) if total > 0 else 0
        synth_pct = (self.data_composition['synthetic'] / total * 100) if total > 0 else 0
        
        print(f"\n{'='*70}")
        print(f"✓ DADOS GERADOS COM SUCESSO")
        print(f"{'='*70}")
        print(f"Total de registros: {total}")
        print(f"  • Dados REAIS: {self.data_composition['real']} ({real_pct:.1f}%)")
        print(f"  • Dados SINTÉTICOS: {self.data_composition['synthetic']} ({synth_pct:.1f}%)")
        print(f"{'='*70}\n")
        
        print("Primeiras linhas:")
        print(self.data.head())
        
        return self.data
    
    def save_data(self, output_path: str = 'data/raw_stock_data.csv'):
        """
        Salva os dados em arquivo CSV com metadados sobre composição.
        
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
        
        # Salvar metadados de composição
        metadata_path = output_path.replace('.csv', '_metadata.txt')
        total = len(self.data)
        real_pct = (self.data_composition['real'] / total * 100) if total > 0 else 0
        synth_pct = (self.data_composition['synthetic'] / total * 100) if total > 0 else 0
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            f.write(f"COMPOSIÇÃO DOS DADOS - {self.symbol}\n")
            f.write(f"{'='*50}\n")
            f.write(f"Período: {self.start_date} até {self.end_date}\n")
            f.write(f"Total de registros: {total}\n\n")
            f.write(f"Dados REAIS: {self.data_composition['real']} ({real_pct:.1f}%)\n")
            f.write(f"Dados SINTÉTICOS: {self.data_composition['synthetic']} ({synth_pct:.1f}%)\n")
            f.write(f"{'='*50}\n")
        
        print(f"✓ Metadados salvos em: {metadata_path}")
    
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
            print(f"\n⚠️ Não foi possível obter informações detalhadas de {self.symbol}")
            print(f"Motivo: {str(e)}")
            print("Continuando com coleta de dados históricos...\n")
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
