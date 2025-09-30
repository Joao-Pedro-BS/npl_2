import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

class ClassificadorTexto:

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=100,
            min_df=1,
            max_df=0.9,
            ngram_range=(1, 2)
        )
        self.label_encoder = LabelEncoder()
        self.modelo = None
        self.X_treino, self.X_teste, self.y_treino, self.y_teste = None, None, None, None
    
    def executar_classificacao(self, textos, categorias):
        """Executa pipeline completo de classificação"""
        print("📊 PREPARANDO DADOS PARA CLASSIFICAÇÃO...")
        
        # Verificar dados
        categorias_unicas = np.unique(categorias)
        print(f"🔍 Categorias presentes: {len(categorias_unicas)}")
        print(f"📋 Lista: {list(categorias_unicas)}")
        
        if len(textos) < 10 or len(categorias_unicas) < 2:
            print("⚠️  Dados insuficientes para classificação supervisionada")
            return self.executar_classificacao_simples(textos, categorias)
        
        # Codificar categorias
        self.label_encoder.fit(categorias)
        categorias_encoded = self.label_encoder.transform(categorias)
        
        print(f"🎯 Categorias codificadas: {dict(zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))))}")
        
        # Vetorização dos textos
        X = self.vectorizer.fit_transform(textos)
        print(f"📐 Dimensões da matriz TF-IDF: {X.shape}")
        
        # Para datasets pequenos, usar validação mais simples
        if len(textos) < 15:
            print("🔄 Dataset pequeno, usando validação simplificada...")
            return self.executar_classificacao_simples(textos, categorias)
        
        # Ajustar test_size baseado no tamanho do dataset
        test_size = 0.2  # Fixo para datasets maiores
        
        try:
            # Tentar divisão estratificada
            self.X_treino, self.X_teste, self.y_treino, self.y_teste = train_test_split(
                X, categorias_encoded, test_size=test_size, random_state=42, stratify=categorias_encoded
            )
            print("✅ Divisão estratificada bem-sucedida")
        except ValueError as e:
            print(f"⚠️  Erro na divisão estratificada: {e}")
            print("🔄 Usando divisão simples...")
            self.X_treino, self.X_teste, self.y_treino, self.y_teste = train_test_split(
                X, categorias_encoded, test_size=test_size, random_state=42
            )
        
        print(f"📚 Treino: {len(self.y_treino)} amostras")
        print(f"🧪 Teste: {len(self.y_teste)} amostras")
        
        # Verificar se todas as classes estão presentes no treino e teste
        classes_treino = np.unique(self.y_treino)
        classes_teste = np.unique(self.y_teste)
        print(f"🏷️  Classes no treino: {len(classes_treino)}")
        print(f"🏷️  Classes no teste: {len(classes_teste)}")
        
        # Treinar e avaliar modelos
        resultados = {}
        
        print("\n🧠 TREINANDO MODELOS...")
        
        # Random Forest
        rf_resultados = self._treinar_random_forest()
        if rf_resultados:
            resultados['Random Forest'] = rf_resultados
        
        # SVM
        svm_resultados = self._treinar_svm()
        if svm_resultados:
            resultados['SVM'] = svm_resultados
        
        # Regressão Logística
        lr_resultados = self._treinar_regressao_logistica()
        if lr_resultados:
            resultados['Regressão Logística'] = lr_resultados
        
        if resultados:
            # Comparar modelos
            self._comparar_modelos(resultados)
        else:
            print("⚠️  Nenhum modelo pôde ser treinado, executando análise simplificada...")
            resultados = self.executar_classificacao_simples(textos, categorias)
        
        return resultados

    def executar_classificacao_simples(self, textos, categorias):
        """Classificação simplificada para evitar erros"""
        print("🔍 EXECUTANDO ANÁLISE SIMPLIFICADA...")
        
        # Vetorização
        X = self.vectorizer.fit_transform(textos)
        
        # Codificar categorias
        self.label_encoder.fit(categorias)
        categorias_encoded = self.label_encoder.transform(categorias)
        
        # Treinar um modelo simples com validação manual
        modelo = LogisticRegression(random_state=42, max_iter=1000)
        modelo.fit(X, categorias_encoded)
        
        # Fazer previsões nos próprios dados de treino (apenas para demonstração)
        y_pred = modelo.predict(X)
        acuracia = accuracy_score(categorias_encoded, y_pred)
        
        print(f"📊 Acurácia no conjunto completo: {acuracia:.4f}")
        
        # Mostrar features importantes
        self._mostrar_features_importantes(modelo)
        
        return {
            'modelo': modelo,
            'acuracia': acuracia,
            'tipo': 'analise_simples'
        }

    def _mostrar_features_importantes(self, modelo):
        """Mostra as palavras mais importantes para cada categoria"""
        print("\n🔤 PALAVRAS MAIS IMPORTANTES POR CATEGORIA:")
        
        try:
            feature_names = self.vectorizer.get_feature_names_out()
            
            for i, categoria in enumerate(self.label_encoder.classes_):
                if hasattr(modelo, 'coef_'):
                    # Para modelos lineares
                    importancia = modelo.coef_[i]
                    top_indices = np.argsort(np.abs(importancia))[-5:][::-1]
                    top_palavras = [feature_names[idx] for idx in top_indices]
                    print(f"  📌 {categoria}: {', '.join(top_palavras)}")
                else:
                    # Para Random Forest
                    importancia = modelo.feature_importances_
                    top_indices = np.argsort(importancia)[-5:][::-1]
                    top_palavras = [feature_names[idx] for idx in top_indices]
                    print(f"  📌 {categoria}: {', '.join(top_palavras)}")
                    break  # Mostra apenas uma vez para RF
        except Exception as e:
            print(f"⚠️  Não foi possível extrair features importantes: {e}")

    def _treinar_random_forest(self):
        """Treina modelo Random Forest"""
        try:
            print("🌲 Treinando Random Forest...")
            modelo = RandomForestClassifier(n_estimators=50, random_state=42)
            modelo.fit(self.X_treino, self.y_treino)
            return self._avaliar_modelo(modelo, "Random Forest")
        except Exception as e:
            print(f"❌ Erro no Random Forest: {e}")
            return None
    
    def _treinar_svm(self):
        """Treina modelo SVM"""
        try:
            print("⚡ Treinando SVM...")
            modelo = SVC(kernel='linear', random_state=42, probability=True)
            modelo.fit(self.X_treino, self.y_treino)
            return self._avaliar_modelo(modelo, "SVM")
        except Exception as e:
            print(f"❌ Erro no SVM: {e}")
            return None
    
    def _treinar_regressao_logistica(self):
        """Treina modelo de Regressão Logística"""
        try:
            print("📈 Treinando Regressão Logística...")
            modelo = LogisticRegression(random_state=42, max_iter=1000)
            modelo.fit(self.X_treino, self.y_treino)
            return self._avaliar_modelo(modelo, "Regressão Logística")
        except Exception as e:
            print(f"❌ Erro na Regressão Logística: {e}")
            return None
    
    def _avaliar_modelo(self, modelo, nome_modelo):
        """Avalia o modelo e retorna métricas com tratamento de erro"""
        try:
            # Previsões
            y_pred = modelo.predict(self.X_teste)
            
            # Verificar classes presentes no teste
            classes_presentes_teste = np.unique(self.y_teste)
            classes_presentes_pred = np.unique(y_pred)
            
            # Obter apenas as classes que estão presentes
            labels_presentes = self.label_encoder.inverse_transform(classes_presentes_teste)
            
            # Métricas
            acuracia = accuracy_score(self.y_teste, y_pred)
            
            # Classification report apenas com classes presentes
            report = classification_report(
                self.y_teste, 
                y_pred, 
                labels=classes_presentes_teste,
                target_names=labels_presentes,
                output_dict=True,
                zero_division=0
            )
            
            # Matriz de confusão
            cm = confusion_matrix(self.y_teste, y_pred)
            
            print(f"✅ {nome_modelo} - Acurácia: {acuracia:.4f}")
            print(f"   Classes no teste: {len(classes_presentes_teste)}")
            
            # Salvar melhor modelo
            if self.modelo is None or acuracia > self.modelo.get('acuracia', 0):
                self.modelo = {
                    'modelo': modelo,
                    'nome': nome_modelo,
                    'acuracia': acuracia,
                    'report': report,
                    'matriz_confusao': cm,
                    'classes_presentes': labels_presentes
                }
            
            return {
                'modelo': modelo,
                'acuracia': acuracia,
                'report': report,
                'matriz_confusao': cm
            }
        
        except Exception as e:
            print(f"❌ Erro ao avaliar {nome_modelo}: {e}")
            return None
    
    def _comparar_modelos(self, resultados):
        """Compara o desempenho de todos os modelos"""
        print("\n" + "="*50)
        print("📊 COMPARAÇÃO DE MODELOS")
        print("="*50)
        
        comparacao = []
        for nome, resultado in resultados.items():
            comparacao.append({
                'Modelo': nome,
                'Acurácia': resultado['acuracia'],
                'Precision (média)': resultado['report']['macro avg']['precision'],
                'Recall (média)': resultado['report']['macro avg']['recall'],
                'F1-Score (média)': resultado['report']['macro avg']['f1-score']
            })
        
        df_comparacao = pd.DataFrame(comparacao)
        print(df_comparacao.round(4))
        
        # Plotar comparação
        self._plotar_comparacao_modelos(df_comparacao)
        
        # Plotar matriz de confusão do melhor modelo
        if self.modelo:
            self._plotar_matriz_confusao(
                self.modelo['matriz_confusao'],
                self.modelo['classes_presentes'],
                self.modelo['nome']
            )
    
    def _plotar_comparacao_modelos(self, df_comparacao):
        """Plota gráfico de comparação dos modelos"""
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            metrics = ['Acurácia', 'Precision (média)', 'Recall (média)', 'F1-Score (média)']
            x = np.arange(len(metrics))
            width = 0.2
            
            for i, modelo in enumerate(df_comparacao['Modelo']):
                valores = df_comparacao.iloc[i][metrics].values
                ax.bar(x + i*width, valores, width, label=modelo)
            
            ax.set_xlabel('Métricas')
            ax.set_ylabel('Score')
            ax.set_title('Comparação de Desempenho dos Modelos')
            ax.set_xticks(x + width)
            ax.set_xticklabels(metrics, rotation=45)
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('resultados/comparacao_modelos.png', dpi=300, bbox_inches='tight')
            plt.show()
        except Exception as e:
            print(f"⚠️  Erro ao plotar comparação de modelos: {e}")
    
    def _plotar_matriz_confusao(self, matriz, classes, nome_modelo):
        """Plota matriz de confusão"""
        try:
            plt.figure(figsize=(8, 6))
            sns.heatmap(matriz, annot=True, fmt='d', cmap='Blues',
                       xticklabels=classes, yticklabels=classes)
            plt.title(f'Matriz de Confusão - {nome_modelo}')
            plt.xlabel('Predito')
            plt.ylabel('Real')
            plt.tight_layout()
            plt.savefig('resultados/matriz_confusao.png', dpi=300, bbox_inches='tight')
            plt.show()
        except Exception as e:
            print(f"⚠️  Erro ao plotar matriz de confusão: {e}")