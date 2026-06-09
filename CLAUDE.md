# CLAUDE.md — Dashboard SeguraAí

## Contexto do Projeto
Dashboard analítico em Streamlit para análise de renovação de apólices de seguro da **SeguraAí** (fintech fictícia de seguros para pessoas físicas).

## Variável Alvo
`Flag_Renovou`: 1 = renovou, 0 = não renovou.

## Stack Técnica
- **Streamlit 1.35** — interface web
- **Pandas 2.2** — manipulação de dados
- **Plotly 5.22** — todos os gráficos (sem matplotlib)
- **Scikit-learn 1.5** — RandomForestClassifier + métricas
- **Openpyxl 3.1** — leitura do arquivo `.xlsx`
- **NumPy 1.26** — operações numéricas

## Arquivo de Dados
`base-seguros.xlsx` na raiz do projeto — aba `"Base"` (23 060 linhas × 19 colunas).

## Estrutura do app.py
| Seção | Conteúdo |
|-------|----------|
| `load_data()` | Lê o Excel com `@st.cache_data`; retorna `None` se não encontrado |
| Sidebar | Filtros multiselect + botão de exportação CSV |
| Tab 1 · KPIs | 4 métricas (`st.metric`) + 2 gráficos resumo |
| Tab 2 · Perfil | 5 gráficos de distribuição e comparação |
| Tab 3 · Prêmio | Box plot, histograma de diferença, scatter + insight HTML |
| Tab 4 · Correlações | Heatmap + bar de correlações com a variável alvo |
| Tab 5 · Modelo | RandomForest treinado no dataset completo; feature importance; score de risco |
| Tab 6 · Planos | 5 cards de recomendação baseados em dados |

## Decisões de Design
- Modelo treinado no **dataset completo** (sem filtros) para estabilidade — os filtros afetam as tabs 1–4 e 6.
- `@st.cache_data` com argumento prefixado `_df` para evitar hashing desnecessário de DataFrames grandes.
- Cores fixas: azul `#1f77b4` (renovação) e vermelho `#d62728` (não renovação).
- Layout dark via CSS customizado (`[data-testid]` selectors do Streamlit).

## Como Executar
```bash
pip install -r requirements.txt
streamlit run app.py
```
