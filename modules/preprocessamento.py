import spacy
import pandas as pd
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords

# Download de recursos do NLTK (executar apenas na primeira vez)
try:
    nltk.download('stopwords')
except:
    pass

class PreprocessadorTexto:
    def __init__(self):
        # Carregar modelo em português do spaCy
        try:
            self.nlp = spacy.load("pt_core_news_sm")
        except OSError:
            print("⚠️  Modelo pt_core_news_sm não encontrado.")
            print("📖 Execute: python -m spacy download pt_core_news_sm")
            self.nlp = None
        
        # Stopwords em português
        self.stopwords = set(stopwords.words('portuguese'))
        self.stopwords.update(['é', 'ser', 'estar', 'ter', 'haver', 'ficar', 'de', 'da', 'do', 'em', 'um', 'uma'])
    
    def preprocessar_texto(self, texto):
        """Executa todo o pipeline de pré-processamento"""
        if not texto or not isinstance(texto, str):
            return ""
        
        # Limpeza básica
        texto_limpo = self._limpar_texto(texto)
        
        if self.nlp:
            doc = self.nlp(texto_limpo)
            
            # Tokenização, lematização e filtragem
            tokens = []
            for token in doc:
                if (not token.is_stop and 
                    not token.is_punct and 
                    not token.is_space and
                    token.lemma_.strip() and
                    len(token.lemma_) > 2):
                    tokens.append(token.lemma_.lower())
            
            return " ".join(tokens)
        else:
            # Fallback sem spaCy
            tokens = texto_limpo.lower().split()
            tokens = [token for token in tokens if token not in self.stopwords and len(token) > 2]
            return " ".join(tokens)
    
    def _limpar_texto(self, texto):
        """Remove caracteres especiais e normaliza texto"""
        # Remove URLs
        texto = re.sub(r'http\S+', '', texto)
        # Remove menções e hashtags
        texto = re.sub(r'@\w+|#\w+', '', texto)
        # Remove caracteres especiais, mantendo acentos
        texto = re.sub(r'[^\w\sáàâãéèêíïóôõöúçñ]', '', texto)
        # Remove espaços extras
        texto = re.sub(r'\s+', ' ', texto)
        return texto.strip()
    
    def analisar_textos(self, textos):
        """Análise linguística completa dos textos"""
        if not self.nlp:
            print("⚠️  spaCy não disponível para análise detalhada")
            return
        
        print("\n--- ANÁLISE LINGUÍSTICA ---")
        
        # Amostra para análise
        amostra = textos.iloc[0] if len(textos) > 0 else textos[0]
        doc = self.nlp(amostra)
        
        print(f"📝 Texto original: {amostra}")
        print(f"🔤 Número de tokens: {len(doc)}")
        print(f"📊 Número de sentenças: {len(list(doc.sents))}")
        
        # Tokenização detalhada
        print("\n🔍 TOKENIZAÇÃO E POS TAGGING:")
        for token in doc:
            print(f"  '{token.text}' → POS: {token.pos_}, Lemma: {token.lemma_}")
        
        # Noun chunks
        print("\n📦 NOUN CHUNKS:")
        for chunk in doc.noun_chunks:
            print(f"  - {chunk.text}")
        
        # Entidades nomeadas
        print("\n🏷️  RECONHECIMENTO DE ENTIDADES NOMEADAS:")
        for ent in doc.ents:
            print(f"  - {ent.text} → {ent.label_}")
        
        # Estatísticas gerais
        self._calcular_estatisticas(textos)
    
    def _calcular_estatisticas(self, textos):
        """Calcula estatísticas dos textos"""
        print("\n📈 ESTATÍSTICAS DO DATASET:")
        total_textos = len(textos)
        total_palavras = sum(len(str(texto).split()) for texto in textos)
        palavras_unicas = set()
        
        for texto in textos:
            palavras_unicas.update(str(texto).split())
        
        print(f"  • Total de textos: {total_textos}")
        print(f"  • Total de palavras: {total_palavras}")
        print(f"  • Palavras únicas: {len(palavras_unicas)}")
        print(f"  • Média de palavras por texto: {total_palavras/total_textos:.2f}")