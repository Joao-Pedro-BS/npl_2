import pandas as pd
import numpy as np
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from textblob import TextBlob
import torch
from sklearn.feature_extraction.text import CountVectorizer
import warnings
warnings.filterwarnings('ignore')

class AnalisadorSentimentos:
    def __init__(self):
        self.analisador_transformers = None
        self.tokenizer = None
        self.model = None
        
        # Inicializar pipeline de transformers
        try:
            self.analisador_transformers = pipeline(
                "sentiment-analysis",
                model="neuralmind/bert-base-portuguese-cased",
                tokenizer="neuralmind/bert-base-portuguese-cased"
            )
        except Exception as e:
            print(f"⚠️  Erro ao carregar modelo transformers: {e}")
            print("📖 Usando análise baseada em regras como fallback")
    
    def analisar_sentimentos_transformers(self, textos):
        """Análise de sentimentos usando transformers"""
        print("🤖 ANALISANDO SENTIMENTOS COM TRANSFORMERS...")
        
        sentimentos = []
        
        for i, texto in enumerate(textos):
            try:
                if self.analisador_transformers:
                    resultado = self.analisador_transformers(texto[:512])[0]  # Limitar tamanho
                    label = resultado['label']
                    score = resultado['score']
                    
                    # Mapear para categorias em português
                    if 'POS' in label or 'positive' in label.lower():
                        sentimento = 'positivo'
                    elif 'NEG' in label or 'negative' in label.lower():
                        sentimento = 'negativo'
                    else:
                        sentimento = 'neutro'
                        
                else:
                    # Fallback para TextBlob
                    sentimento = self._analisar_sentimento_textblob(texto)
                
                sentimentos.append(sentimento)
                
                if i < 5:  # Mostrar primeiras análises
                    print(f"  '{texto[:50]}...' → {sentimento}")
                    
            except Exception as e:
                print(f"⚠️  Erro ao analisar texto {i}: {e}")
                sentimentos.append('neutro')
        
        return sentimentos
    
    def _analisar_sentimento_textblob(self, texto):
        """Análise de sentimentos usando TextBlob (fallback)"""
        try:
            # TextBlob funciona melhor em inglês, então traduzimos conceitualmente
            blob = TextBlob(texto)
            polaridade = blob.sentiment.polarity
            
            if polaridade > 0.1:
                return 'positivo'
            elif polaridade < -0.1:
                return 'negativo'
            else:
                return 'neutro'
        except:
            return 'neutro'
    
    def analisar_palavras_chave_sentimento(self, dados):
        """Identifica palavras-chave associadas a cada sentimento"""
        print("\n🔍 ANALISANDO PALAVRAS-CHAVE POR SENTIMENTO...")
        
        # Filtrar textos por sentimento
        textos_positivos = dados[dados['sentimento'] == 'positivo']['texto']
        textos_negativos = dados[dados['sentimento'] == 'negativo']['texto']
        textos_neutros = dados[dados['sentimento'] == 'neutro']['texto']
        
        # Analisar palavras mais frequentes
        vectorizer = CountVectorizer(max_features=20, stop_words=['pt'])
        
        print("📊 PALAVRAS MAIS FREQUENTES:")
        
        if len(textos_positivos) > 0:
            X_pos = vectorizer.fit_transform(textos_positivos)
            palavras_positivas = vectorizer.get_feature_names_out()
            print(f"  👍 Positivas: {', '.join(palavras_positivas[:10])}")
        
        if len(textos_negativos) > 0:
            X_neg = vectorizer.fit_transform(textos_negativos)
            palavras_negativas = vectorizer.get_feature_names_out()
            print(f"  👎 Negativas: {', '.join(palavras_negativas[:10])}")