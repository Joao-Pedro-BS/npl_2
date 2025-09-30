import pandas as pd
import numpy as np
from modules.preprocessamento import PreprocessadorTexto
from modules.classificacao import ClassificadorTexto
from modules.sentimentos import AnalisadorSentimentos
from modules.visualizacao import VisualizadorResultados
import warnings
warnings.filterwarnings('ignore')

class ProjetoPLN:
    def __init__(self):
        self.dados = None
        self.preprocessador = PreprocessadorTexto()
        self.classificador = ClassificadorTexto()
        self.analisador_sentimentos = AnalisadorSentimentos()
        self.visualizador = VisualizadorResultados()
    
    def carregar_dados(self, caminho_arquivo=None):
        """Carrega os dados do dataset"""
        print("=== CARREGANDO DADOS ===")
        
        if caminho_arquivo:
            self.dados = pd.read_csv(caminho_arquivo)
        else:
            # Dataset expandido para evitar problemas com classes pequenas
            dados_exemplo = {
                'texto': [
                    "Produto chegou atrasado e com a embalagem danificada",
                    "Entrega com atraso de três dias úteis",
                    "Atendimento horrível, não resolveram meu problema", 
                    "Funcionário foi grosseiro no telefone",
                    "Produto de excelente qualidade, recomendo",
                    "Material durável e bem acabado",
                    "Cobrança indevida no cartão de crédito",
                    "Problema com dupla cobrança no débito",
                    "Site muito lento e difícil de usar",
                    "Aplicativo crasha constantemente",
                    "Mercadoria veio errada, tive que devolver",
                    "Produto diferente do anunciado",
                    "Ótimo custo-benefício, entrega rápida",
                    "Compra satisfatória, recomendo a loja",
                    "Produto veio com defeito de fabricação",
                    "Item com avaria na embalagem interna",
                    "Processo de devolução muito complicado",
                    "Burocracia excessiva para troca",
                    "Preço justo e produto de boa qualidade",
                    "Atendimento prestativo e eficiente"
                ],
                'categoria': [
                    'entrega', 'entrega', 'atendimento', 'atendimento',
                    'qualidade', 'qualidade', 'pagamento', 'pagamento',
                    'tecnologia', 'tecnologia', 'entrega', 'entrega',
                    'qualidade', 'qualidade', 'qualidade', 'qualidade',
                    'devolucao', 'devolucao', 'qualidade', 'atendimento'
                ]
            }
            self.dados = pd.DataFrame(dados_exemplo)
        
        print(f"Dataset carregado: {len(self.dados)} registros")
        print(f"Categorias: {self.dados['categoria'].value_counts().to_dict()}")
        print("\nPrimeiras amostras:")
        print(self.dados.head())
        return self.dados
    
    def executar_preprocessamento(self):
        """Executa todo o pré-processamento dos textos"""
        print("\n=== PRÉ-PROCESSAMENTO ===")
        
        # Aplicar pré-processamento
        self.dados['texto_processado'] = self.dados['texto'].apply(
            self.preprocessador.preprocessar_texto
        )
        
        # Exibir resultados do pré-processamento
        self.preprocessador.analisar_textos(self.dados['texto'])
        
        print("\nTextos após pré-processamento:")
        for i, (original, processado) in enumerate(zip(self.dados['texto'].head(3), self.dados['texto_processado'].head(3))):
            print(f"{i+1}. Original: {original}")
            print(f"   Processado: {processado}\n")
        
        return self.dados
    
    def executar_classificacao(self):
        """Executa a classificação de textos"""
        print("\n=== CLASSIFICAÇÃO DE TEXTOS ===")
        
        # Verificar se temos dados suficientes para classificação
        contagem_categorias = self.dados['categoria'].value_counts()
        categorias_validas = contagem_categorias[contagem_categorias >= 2].index
        
        print(f"📊 Distribuição original: {contagem_categorias.to_dict()}")
        print(f"✅ Categorias válidas para classificação: {len(categorias_validas)}")
        
        if len(categorias_validas) < 2:
            print("⚠️  Dataset muito pequeno para classificação supervisionada")
            print("📊 Executando análise exploratória instead...")
            self._analise_exploratoria()
            return None
        
        # Filtrar apenas categorias com pelo menos 2 exemplos
        dados_filtrados = self.dados[self.dados['categoria'].isin(categorias_validas)].copy()
        
        print(f"📝 Textos disponíveis para classificação: {len(dados_filtrados)}")
        
        try:
            resultados_classificacao = self.classificador.executar_classificacao(
                dados_filtrados['texto_processado'], 
                dados_filtrados['categoria']
            )
            return resultados_classificacao
        except Exception as e:
            print(f"❌ Erro na classificação: {e}")
            print("🔄 Tentando classificação simplificada...")
            return self.classificador.executar_classificacao_simples(
                dados_filtrados['texto_processado'], 
                dados_filtrados['categoria']
            )

    def _analise_exploratoria(self):
        """Análise exploratória quando não há dados suficientes para classificação"""
        print("\n🔍 ANÁLISE EXPLORATÓRIA DOS DADOS")
        
        # Estatísticas básicas
        print(f"Total de textos: {len(self.dados)}")
        print(f"Distribuição de categorias:")
        print(self.dados['categoria'].value_counts())
        
        # Palabras mais frequentes por categoria
        from sklearn.feature_extraction.text import CountVectorizer
        
        vectorizer = CountVectorizer(max_features=5, stop_words=['pt'])
        
        for categoria in self.dados['categoria'].unique():
            textos_categoria = self.dados[self.dados['categoria'] == categoria]['texto']
            if len(textos_categoria) > 0:
                X = vectorizer.fit_transform(textos_categoria)
                palavras = vectorizer.get_feature_names_out()
                print(f"\n📌 {categoria}: {', '.join(palavras)}")
    
    def executar_analise_sentimentos(self):
        """Executa análise de sentimentos"""
        print("\n=== ANÁLISE DE SENTIMENTOS ===")
        
        sentimentos = self.analisador_sentimentos.analisar_sentimentos_transformers(
            self.dados['texto'].tolist()
        )
        
        self.dados['sentimento'] = sentimentos
        print("\nDistribuição de sentimentos:")
        print(self.dados['sentimento'].value_counts())
        
        return sentimentos
    
    def executar_visualizacoes(self):
        """Gera todas as visualizações"""
        print("\n=== VISUALIZAÇÃO DE RESULTADOS ===")
        
        self.visualizador.criar_grafico_categorias(self.dados)
        self.visualizador.criar_grafico_sentimentos(self.dados)
        self.visualizador.criar_wordcloud(self.dados)
        self.visualizador.criar_grafico_sentimentos_por_categoria(self.dados)
    
    def executar_projeto_completo(self):
        """Executa o projeto completo"""
        print("🚀 INICIANDO PROJETO DE PLN - CLASSIFICAÇÃO DE RECLAMAÇÕES")
        print("=" * 60)
        
        try:
            # Executar todas as etapas
            self.carregar_dados()
            self.executar_preprocessamento()
            self.executar_classificacao()
            self.executar_analise_sentimentos()
            self.executar_visualizacoes()
            
            print("\n✅ PROJETO CONCLUÍDO COM SUCESSO!")
            
        except Exception as e:
            print(f"\n❌ ERRO DURANTE A EXECUÇÃO: {e}")
            print("🔧 Continuando com funcionalidades disponíveis...")

if __name__ == "__main__":
    projeto = ProjetoPLN()
    projeto.executar_projeto_completo()