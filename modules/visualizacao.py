import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from wordcloud import WordCloud
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Configurar estilo dos gráficos
plt.style.use('default')
sns.set_palette("husl")

class VisualizadorResultados:
    def __init__(self):
        self.figsize = (12, 8)
    
    def criar_grafico_categorias(self, dados):
        """Cria gráfico de distribuição de categorias"""
        plt.figure(figsize=self.figsize)
        
        # Gráfico de barras
        contagem_categorias = dados['categoria'].value_counts()
        
        plt.subplot(1, 2, 1)
        contagem_categorias.plot(kind='bar', color=sns.color_palette())
        plt.title('Distribuição de Categorias de Reclamações')
        plt.xlabel('Categoria')
        plt.ylabel('Quantidade')
        plt.xticks(rotation=45)
        
        # Gráfico de pizza
        plt.subplot(1, 2, 2)
        plt.pie(contagem_categorias.values, labels=contagem_categorias.index, autopct='%1.1f%%')
        plt.title('Proporção de Categorias')
        
        plt.tight_layout()
        plt.savefig('resultados/distribuicao_categorias.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"📊 Distribuição de categorias salva em 'resultados/distribuicao_categorias.png'")
    
    def criar_grafico_sentimentos(self, dados):
        """Cria gráfico de distribuição de sentimentos"""
        plt.figure(figsize=(10, 6))
        
        contagem_sentimentos = dados['sentimento'].value_counts()
        
        # Mapear cores para sentimentos
        cores = {'positivo': 'green', 'neutro': 'gray', 'negativo': 'red'}
        cores_lista = [cores.get(sent, 'blue') for sent in contagem_sentimentos.index]
        
        bars = plt.bar(contagem_sentimentos.index, contagem_sentimentos.values, color=cores_lista)
        plt.title('Distribuição de Sentimentos nas Reclamações')
        plt.xlabel('Sentimento')
        plt.ylabel('Quantidade')
        
        # Adicionar valores nas barras
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('resultados/distribuicao_sentimentos.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"📊 Distribuição de sentimentos salva em 'resultados/distribuicao_sentimentos.png'")
    
    def criar_wordcloud(self, dados):
        """Cria wordcloud dos textos"""
        plt.figure(figsize=self.figsize)
        
        # Combinar todos os textos
        todos_textos = ' '.join(dados['texto'].astype(str))
        
        # Criar wordcloud
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            max_words=50,
            colormap='viridis'
        ).generate(todos_textos)
        
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title('WordCloud - Termos Mais Frequentes nas Reclamações')
        
        plt.tight_layout()
        plt.savefig('resultados/wordcloud.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"☁️  WordCloud salva em 'resultados/wordcloud.png'")
    
    def criar_grafico_sentimentos_por_categoria(self, dados):
        """Cria gráfico de sentimentos por categoria"""
        plt.figure(figsize=(12, 8))
        
        # Cruzar categorias e sentimentos
        cruzamento = pd.crosstab(dados['categoria'], dados['sentimento'])
        
        cruzamento.plot(kind='bar', stacked=True)
        plt.title('Sentimentos por Categoria de Reclamação')
        plt.xlabel('Categoria')
        plt.ylabel('Quantidade')
        plt.legend(title='Sentimento')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('resultados/sentimentos_por_categoria.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"📈 Gráfico de sentimentos por categoria salvo em 'resultados/sentimentos_por_categoria.png'")
        
        # Exibir tabela de contingência
        print("\n📋 TABELA DE CONTINGÊNCIA:")
        print(cruzamento)