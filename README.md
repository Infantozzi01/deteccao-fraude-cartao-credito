# Detecção de Fraudes em Transações de Cartão de Crédito

Projeto de Machine Learning desenvolvido em Python para identificar transações fraudulentas em um cenário de **desbalanceamento extremo**, priorizando métricas alinhadas ao impacto financeiro e explicabilidade das decisões com **SHAP**.

---

## 1. O Problema e o Impacto do Desbalanceamento

A base pública utilizada (`creditcard.csv`, carregada diretamente via URL do TensorFlow Datasets) contém transações reais de cartão de crédito onde apenas **0,17% são fraudes** (99,83% são transações legítimas).

Em problemas altamente desbalanceados, **a acurácia engana**: um modelo ingênuo que classifica todas as transações como legítimas atinge **99,83% de acurácia**, mas falha em 100% do objetivo de negócio (deixa passar todas as fraudes). Por isso, a avaliação foi direcionada para a classe minoritária (`Class = 1`):

* **Recall (Sensibilidade):** métrica principal, mede quantas fraudes reais o modelo conseguiu capturar (reduzindo falsos negativos e prejuízo direto).
* **Precisão:** mede quantas transações bloqueadas eram realmente fraudes (controlando falsos positivos e atrito com clientes legítimos).
* **F1-Score e Curva Precisão-Recall (PR-AUC):** avaliam o equilíbrio entre captura de fraude e bloqueios indevidos.

---

## 2. Preparação dos Dados

1. **Carregamento Direto:** leitura via `pd.read_csv()` direto da URL pública (o arquivo não foi incluído no repositório por exceder o limite de 100 MB do GitHub).
2. **Engenharia de Atributos:**
   * Aplicação de transformação logarítmica (`np.log1p`) na coluna `Amount` (`Log_Amount`) para suavizar assimetrias e *outliers* de valores altos.
   * Extração da hora do dia (`Hour`) a partir de `Time` para capturar padrões temporais de comportamento.
3. **Divisão Estratificada (`stratify=y`):** separação em 80% treino e 20% teste garantindo exatamente a mesma proporção de 0,17% de fraudes em ambos os conjuntos.
4. **Padronização:** aplicação de `StandardScaler` encapsulado dentro de `Pipeline` do `scikit-learn` para evitar vazamento de dados (*data leakage*).

---

## 3. Comparação entre Modelos

Foram treinadas e comparadas quatro abordagens distintas:

| Modelo | Estratégia de Balanceamento | Recall (Fraude) | Precisão (Fraude) | F1-Score | PR-AUC | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | `scale_pos_weight` | **87,76%** | 47,78% | 61,87% | 0,8522 | **0,9825** |
| **Random Forest + SMOTE** | Oversampling sintético (`0.2`) | 84,69% | 86,46% | **85,57%** | **0,8776** | 0,9792 |
| **Random Forest** | `class_weight='balanced'` | 80,61% | **90,80%** | 85,41% | 0,8498 | 0,9519 |
| **Regressão Logística** | Baseline sem pesos | 65,31% | 83,12% | 73,14% | 0,7368 | 0,9593 |

---

## 4. Ajuste de Limiar (*Threshold*) e Explicabilidade com SHAP

* **Limiar de Decisão (`0.30`):** após otimizar hiperparâmetros via `GridSearchCV` com foco em `recall`, o limiar padrão de `0.50` foi reduzido para `0.30`. Essa decisão aumenta a sensibilidade do modelo para interceptar transações suspeitas limítrofes, aceitando um pequeno aumento controlado nos alertas preventivos para evitar perdas financeiras maiores.
* **Explicabilidade (SHAP):**
  * **Visão Global (`summary_plot`):** componentes PCA como `V14`, `V4`, `V12`, `V10` e `V17` apresentaram os maiores impactos na probabilidade de fraude, com valores negativos acentuados em `V14` e `V12` empurrando fortemente a previsão para fraude.
  * **Visão Local (`waterfall_plot`):** permite auditar individualmente o peso de cada variável em uma transação bloqueada, garantindo transparência para equipes de prevenção a fraudes.

---

## 5. Evoluções Implementadas Além do Escopo Base

* **Comparação com SMOTE (`imbalanced-learn`):** inclusão de um pipeline com *oversampling* sintético para comparar empiricamente o ganho de Recall frente ao ajuste de pesos de classe (`class_weight` / `scale_pos_weight`).
* **Extração de Feature Temporal (`Hour`):** conversão do tempo decorrido em ciclo de 24 horas para auxiliar modelos baseados em árvore a identificar horários atípicos.
* **Encapsulamento Completo em `Pipeline`:** integração de pré-processamento, balanceamento e classificação em fluxos reprodutíveis prontos para produção.

---

## 6. Como Executar

1. Clone este repositório:
   ```bash
   git clone [https://github.com/Infantozzi01/deteccao-fraude-cartao-credito.git](https://github.com/Infantozzi01/deteccao-fraude-cartao-credito.git)
