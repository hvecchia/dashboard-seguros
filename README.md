# Dashboard de Renovação de Apólices — SeguraAí

Dashboard analítico interativo para monitoramento e análise dos fatores que influenciam a **não renovação de apólices** na SeguraAí.

## Funcionalidades

| Seção | Descrição |
|-------|-----------|
| **KPIs Principais** | Total de clientes, taxa de não renovação, prêmio médio e diferença vs mercado |
| **Perfil dos Clientes** | Análise por perfil de risco, profissão, uso do veículo, gênero e idade |
| **Análise de Prêmio** | Comparação entre prêmio final e mercado; impacto do sobrepreço na renovação |
| **Correlações** | Heatmap e ranking de correlação com a variável alvo |
| **Modelo de Risco** | RandomForest com feature importance e score de risco (Alto / Médio / Baixo) |
| **Planos de Ação** | Recomendações de negócio baseadas nos dados |

## Pré-requisitos

- Python 3.10+
- Arquivo `base-seguros.xlsx` na pasta raiz do projeto

## Instalação

```bash
# Crie e ative um ambiente virtual (opcional mas recomendado)
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

# Instale as dependências
pip install -r requirements.txt
```

## Como Executar

```bash
streamlit run app.py
```

O dashboard abrirá automaticamente no navegador em `http://localhost:8501`.

## Estrutura do Projeto

```
dashboard-seguros/
├── app.py               # Aplicação Streamlit principal
├── base-seguros.xlsx    # Base de dados (23 060 registros)
├── requirements.txt     # Dependências Python
├── README.md
├── CLAUDE.md            # Referência técnica para Claude Code
└── .gitignore
```

## Variáveis da Base de Dados

| Variável | Descrição |
|----------|-----------|
| `Flag_Renovou` | **Variável alvo** — 1 = Renovou, 0 = Não Renovou |
| `Idade` | Idade do cliente |
| `Perfil_Risco` | Evolução do perfil: `down`, `stable`, `up` |
| `Diferenca_Perfil` | Diferença de perfil entre motorista e cliente |
| `Genero` | Gênero do cliente |
| `Profissao` | `medical` ou `normal` |
| `Tempo_Apolice` | Tempo da apólice em anos |
| `Uso_Veiculo` | Uso do carro |
| `Qte_Apolices` | Quantidade de apólices |
| `Premio_Final` | Valor final do prêmio a pagar |
| `Premio_Qte_Parc` | Quantidade de parcelas |
| `Premio_Pago_Ult` | Prêmio pago no último ano |
| `Premio_Mercado` | Valor cobrado pela concorrência |
| `Premio_Orig` | Valor calculado pelo pricing |
| `Veic_Idade` | Idade do carro |
| `Veic_Idade_Compra` | Idade do carro na compra |
| `Veic_Garagem` | Tipo de garagem de pernoite |
| `Veic_Potencia` | Cavalos de potência |
| `Veic_Regiao` | Região de moradia |

## Tech Stack

- [Streamlit](https://streamlit.io/) — interface web
- [Plotly](https://plotly.com/python/) — visualizações interativas
- [Pandas](https://pandas.pydata.org/) — manipulação de dados
- [Scikit-learn](https://scikit-learn.org/) — modelo de machine learning
