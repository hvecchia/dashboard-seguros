import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score

# ── Configuração da página ────────────────────────────────────────────────────
st.set_page_config(
    page_title="SeguraAí — Renovação de Apólices",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background-color: #0e1117; }
    [data-testid="stSidebar"]          { background-color: #131720; }

    /* ── KPI metric cards ── */
    [data-testid="metric-container"] {
        background-color: #1e2130;
        border: 1px solid #3a4060;
        border-radius: 10px;
        padding: 1rem 1.2rem;
    }
    [data-testid="stMetricLabel"] p { color: #E0E0E0 !important; font-size: 0.9rem; }
    [data-testid="stMetricValue"]   { color: #FFFFFF !important; }

    /* ── Insight box (Tab 3) ── */
    .insight-box {
        background-color: #1a1f2e;
        border-left: 4px solid #d62728;
        padding: 1.2rem 1.5rem;
        border-radius: 6px;
        margin: 1rem 0;
        color: #FFFFFF;
    }
    .insight-box h4  { color: #FF8080; margin-bottom: 0.5rem; }
    .insight-box strong { color: #FFD700; }

    /* ── Títulos do conteúdo principal ── */
    [data-testid="stHeading"] h1,
    [data-testid="stHeading"] h2,
    [data-testid="stHeading"] h3,
    [data-testid="stHeading"] h4 {
        color: #FFFFFF !important;
    }

    /* ── Tabs de navegação ── */
    button[role="tab"] {
        color: #B0B8C8 !important;
        font-size: 0.92rem !important;
    }
    button[role="tab"]:hover {
        color: #FFFFFF !important;
        background-color: rgba(255,255,255,0.06) !important;
    }
    button[role="tab"][aria-selected="true"] {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }

    /* ── Sidebar — todos os textos ── */
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #FFFFFF !important;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] label p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] small {
        color: #E0E0E0 !important;
    }

    /* ── Planos de Ação cards (Tab 6) ── */
    .action-card {
        background-color: #1e2130;
        padding: 1.5rem;
        border-radius: 8px;
        border-top: 3px solid #1f77b4;
        border-left: 1px solid #3a4060;
        border-right: 1px solid #3a4060;
        border-bottom: 1px solid #3a4060;
        margin-bottom: 1rem;
        color: #FFFFFF;
    }
    .action-card h4 { color: #FFFFFF; margin-bottom: 0.5rem; font-size: 1.1rem; }
    .action-card p  { color: #E0E0E0; line-height: 1.6; margin: 0; }
</style>
""", unsafe_allow_html=True)

BLUE   = "#1f77b4"
RED    = "#d62728"
ORANGE = "#ff7f0e"


def apply_style(fig, height=None):
    """Aplica estilo escuro consistente e legível a todos os gráficos Plotly."""
    axis = dict(
        title_font=dict(color="#E0E0E0", size=13),
        tickfont=dict(color="#E0E0E0"),
        gridcolor="#2a2f45",
        linecolor="#3a4060",
    )
    fig.update_layout(
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font_color="#FFFFFF",
        title_font=dict(size=18, color="#FFFFFF"),
        xaxis=axis,
        yaxis=axis,
        legend=dict(font=dict(color="#E0E0E0", size=12), bgcolor="rgba(0,0,0,0)", bordercolor="#3a4060"),
        coloraxis_colorbar=dict(tickfont=dict(color="#E0E0E0"), title_font=dict(color="#E0E0E0")),
        **({"height": height} if height else {}),
    )
    fig.update_traces(textfont=dict(color="white", size=12), selector=dict(type="bar"))
    fig.update_traces(textfont=dict(color="white", size=12), selector=dict(type="pie"))
    fig.update_annotations(font=dict(color="#E0E0E0", size=11))
    return fig


# ── Formatação brasileira ─────────────────────────────────────────────────────
def fmt_brl(n: float, decimals: int = 2) -> str:
    return f"{n:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")

def fmt_int(n: float) -> str:
    return f"{int(n):,}".replace(",", ".")

def fmt_pct(n: float, decimals: int = 1) -> str:
    return fmt_brl(n, decimals) + "%"

def fmt_delta(n: float, decimals: int = 2, prefix: str = "") -> str:
    sign = "+" if n > 0 else ("-" if n < 0 else "")
    return f"{sign}{prefix}{fmt_brl(abs(n), decimals)}"


# ── Nomes legíveis para variáveis técnicas ────────────────────────────────────
RENAME_COLS = {
    # Variável alvo
    "Flag_Renovou":      "Renovação",
    # Cliente
    "Idade":             "Idade do Cliente",
    "Genero":            "Gênero",
    "Profissao":         "Profissão",
    # Perfil e apólice
    "Perfil_Risco":      "Perfil de Risco",
    "Diferenca_Perfil":  "Diferença de Perfil",
    "Tempo_Apolice":     "Tempo de Apólice (anos)",
    "Uso_Veiculo":       "Uso do Veículo",
    "Qte_Apolices":      "Qtd. Apólices",
    # Prêmios
    "Premio_Final":      "Prêmio Final",
    "Premio_Qte_Parc":   "Qtd. Parcelas",
    "Premio_Pago_Ult":   "Prêmio Pago (Últ. Ano)",
    "Premio_Mercado":    "Prêmio da Concorrência",  # aprox. do valor cobrado pela concorrência
    "Premio_Orig":       "Prêmio de Pricing",        # calculado pela área de pricing
    # Veículo
    "Veic_Idade":        "Idade do Veículo",
    "Veic_Idade_Compra": "Idade do Veíc. na Compra",
    "Veic_Garagem":      "Tipo de Garagem",
    "Veic_Potencia":     "Potência do Veículo (cv)",
    "Veic_Regiao":       "Região",
    # Modelo
    "Prob_Nao_Renovar":  "Prob. Não Renovar",
    "Nivel_Risco":       "Nível de Risco",
}


# ── Carregamento de dados ─────────────────────────────────────────────────────
@st.cache_data
def load_data() -> pd.DataFrame | None:
    try:
        df = pd.read_excel("base-seguros.xlsx", sheet_name="Base")
        df["Genero"] = df["Genero"].map({"Female": "Feminino", "Male": "Masculino"}).fillna(df["Genero"])
        df["Profissao"] = df["Profissao"].map({"medical": "Médico", "normal": "Não Médico"}).fillna(df["Profissao"])
        df["Perfil_Risco"] = df["Perfil_Risco"].map(
            {"down": "Caindo", "stable": "Estável", "up": "Subindo"}
        ).fillna(df["Perfil_Risco"])
        df["Uso_Veiculo"] = df["Uso_Veiculo"].map({
            "commercial":          "Comercial",
            "private or freelance work": "Particular/Autônomo",
            "unknown":             "Desconhecido",
        }).fillna(df["Uso_Veiculo"])
        return df
    except FileNotFoundError:
        return None


df = load_data()

if df is None:
    st.error(
        "❌ Arquivo **base-seguros.xlsx** não encontrado. "
        "Coloque-o na pasta raiz do projeto e recarregue a página."
    )
    st.stop()


# ── Sidebar — filtros e exportação ───────────────────────────────────────────
with st.sidebar:
    st.title("🛡️ SeguraAí")
    st.caption("Dashboard · Renovação de Apólices")
    st.divider()
    st.subheader("🔍 Filtros")

    sel_genero = st.multiselect(
        "Gênero",
        sorted(df["Genero"].dropna().unique()),
        default=sorted(df["Genero"].dropna().unique()),
    )
    sel_prof = st.multiselect(
        "Profissão",
        sorted(df["Profissao"].dropna().unique()),
        default=sorted(df["Profissao"].dropna().unique()),
    )
    sel_perfil = st.multiselect(
        "Perfil de Risco",
        sorted(df["Perfil_Risco"].dropna().unique()),
        default=sorted(df["Perfil_Risco"].dropna().unique()),
    )
    sel_uso = st.multiselect(
        "Uso do Veículo",
        sorted(df["Uso_Veiculo"].dropna().unique()),
        default=sorted(df["Uso_Veiculo"].dropna().unique()),
    )
    sel_regiao = st.multiselect(
        "Região",
        sorted(df["Veic_Regiao"].dropna().unique()),
        default=sorted(df["Veic_Regiao"].dropna().unique()),
    )

    mask = (
        df["Genero"].isin(sel_genero)
        & df["Profissao"].isin(sel_prof)
        & df["Perfil_Risco"].isin(sel_perfil)
        & df["Uso_Veiculo"].isin(sel_uso)
        & df["Veic_Regiao"].isin(sel_regiao)
    )
    dff = df[mask].copy()

    st.divider()
    st.caption(f"📊 **{fmt_int(len(dff))}** de **{fmt_int(len(df))}** clientes")
    st.download_button(
        "⬇️ Exportar CSV",
        data=dff.to_csv(index=False).encode("utf-8"),
        file_name="segurai_filtrado.csv",
        mime="text/csv",
        width="stretch",
    )

if len(dff) == 0:
    st.warning("⚠️ Nenhum cliente corresponde aos filtros selecionados. Ajuste os filtros na barra lateral.")
    st.stop()


# ── Abas ─────────────────────────────────────────────────────────────────────
t1, t2, t3, t4, t5, t6 = st.tabs([
    "📊 KPIs Principais",
    "👥 Perfil dos Clientes",
    "💰 Análise de Prêmio",
    "🔗 Correlações",
    "🤖 Modelo de Risco",
    "📋 Planos de Ação",
])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — KPIs Principais
# ─────────────────────────────────────────────────────────────────────────────
with t1:
    st.header("KPIs Principais")

    nao_ren_pct   = (dff["Flag_Renovou"] == 0).mean() * 100
    nao_ren_all   = (df["Flag_Renovou"] == 0).mean() * 100
    premio_med    = dff["Premio_Final"].mean()
    premio_all    = df["Premio_Final"].mean()
    diff_med      = (dff["Premio_Final"] - dff["Premio_Mercado"]).mean()
    _delta_pp     = nao_ren_pct - nao_ren_all
    _delta_premio = premio_med - premio_all

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total de Clientes", fmt_int(len(dff)))
    c2.metric(
        "Taxa de Não Renovação",
        fmt_pct(nao_ren_pct),
        delta=(f"{fmt_delta(_delta_pp, 1)} pp vs total" if abs(_delta_pp) >= 0.05 else None),
        delta_color="inverse",
    )
    c3.metric(
        "Prêmio Médio Final",
        f"R$ {fmt_brl(premio_med)}",
        delta=(f"{fmt_delta(_delta_premio, 2, 'R$ ')} vs total" if abs(_delta_premio) >= 0.50 else None),
    )
    c4.metric(
        "Diferença Média vs Concorrência",
        f"R$ {fmt_brl(diff_med)}",
        delta="acima da concorrência" if diff_med > 0 else "abaixo da concorrência",
        delta_color="inverse" if diff_med > 0 else "normal",
    )

    st.divider()

    ca, cb = st.columns(2)
    with ca:
        vc = (
            dff["Flag_Renovou"]
            .map({1: "Renovou", 0: "Não Renovou"})
            .value_counts()
            .reset_index()
        )
        vc.columns = ["Status", "n"]
        fig = px.pie(
            vc, values="n", names="Status", hole=0.45,
            title="Renovação vs Não Renovação",
            color="Status",
            color_discrete_map={"Renovou": BLUE, "Não Renovou": RED},
        )
        apply_style(fig)
        st.plotly_chart(fig, width="stretch")

    with cb:
        reg = (
            dff.groupby("Veic_Regiao")["Flag_Renovou"]
            .apply(lambda x: (x == 0).mean() * 100)
            .reset_index(name="Taxa (%)")
            .sort_values("Taxa (%)", ascending=False)
        )
        fig = px.bar(
            reg, x="Veic_Regiao", y="Taxa (%)",
            title="Taxa de Não Renovação por Região",
            color="Taxa (%)", color_continuous_scale=[BLUE, RED],
            labels={"Veic_Regiao": "Região"}, text_auto=".1f",
        )
        apply_style(fig)
        st.plotly_chart(fig, width="stretch")

    st.divider()
    _BENCHMARK = 15.0
    if nao_ren_pct > _BENCHMARK + 5:
        st.warning(
            f"⚠️ **Taxa de não renovação elevada:** {fmt_pct(nao_ren_pct)} da carteira selecionada — "
            f"**{fmt_brl(nao_ren_pct - _BENCHMARK, 1)} pp acima** do benchmark de referência do setor "
            f"({fmt_pct(_BENCHMARK, 0)}). Ação corretiva urgente recomendada."
        )
    elif nao_ren_pct > _BENCHMARK:
        st.warning(
            f"⚠️ Taxa de não renovação de {fmt_pct(nao_ren_pct)}, ligeiramente acima do benchmark "
            f"de referência do setor ({fmt_pct(_BENCHMARK, 0)}). Monitorar a tendência."
        )
    else:
        st.success(
            f"✅ Taxa de não renovação de {fmt_pct(nao_ren_pct)} — abaixo do benchmark de referência "
            f"do setor ({fmt_pct(_BENCHMARK, 0)}). Desempenho positivo na retenção."
        )
    if diff_med > 5:
        st.warning(
            f"💰 Prêmio médio **R$ {fmt_brl(diff_med)} acima do valor cobrado pela concorrência** "
            f"(Prêmio de Mercado). O sobrepreço pode estar pressionando as saídas — "
            "revisar a política de pricing é prioritário."
        )
    elif diff_med >= 0:
        st.info(
            f"💰 Prêmio médio R$ {fmt_brl(diff_med)} acima do valor da concorrência — "
            "diferença pequena, mas vale monitorar para evitar escalada."
        )
    else:
        st.success(
            f"✅ Prêmio médio R$ {fmt_brl(abs(diff_med))} **abaixo do valor da concorrência** — "
            "vantagem competitiva de preço que favorece a retenção."
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Perfil dos Clientes
# ─────────────────────────────────────────────────────────────────────────────
with t2:
    st.header("Perfil dos Clientes que Não Renovam")

    def bar_taxa_nao_renovacao(col: str, label: str):
        d = (
            dff.groupby(col)["Flag_Renovou"]
            .apply(lambda x: (x == 0).mean() * 100)
            .reset_index(name="Taxa (%)")
            .rename(columns={col: label})
            .sort_values("Taxa (%)", ascending=False)
        )
        fig = px.bar(
            d, x=label, y="Taxa (%)",
            title=f"Não Renovação por {label}",
            color="Taxa (%)", color_continuous_scale=[BLUE, RED], text_auto=".1f",
        )
        apply_style(fig)
        return fig

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(bar_taxa_nao_renovacao("Perfil_Risco", "Perfil de Risco"), width="stretch")
    with col2:
        st.plotly_chart(bar_taxa_nao_renovacao("Profissao", "Profissão"), width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(bar_taxa_nao_renovacao("Uso_Veiculo", "Uso do Veículo"), width="stretch")
    with col4:
        dp_gen = dff.copy()
        dp_gen["Status"] = dp_gen["Flag_Renovou"].map({1: "Renovou", 0: "Não Renovou"})
        gd = dp_gen.groupby(["Genero", "Status"]).size().reset_index(name="n")
        fig = px.bar(
            gd, x="Genero", y="n", color="Status", barmode="group",
            title="Distribuição por Gênero e Renovação",
            color_discrete_map={"Renovou": BLUE, "Não Renovou": RED},
            labels={"Genero": "Gênero", "n": "Clientes"},
        )
        apply_style(fig)
        st.plotly_chart(fig, width="stretch")

    dp_idade = dff.copy()
    dp_idade["Status"] = dp_idade["Flag_Renovou"].map({1: "Renovou", 0: "Não Renovou"})
    fig = px.histogram(
        dp_idade, x="Idade", color="Status", barmode="overlay", opacity=0.7, nbins=30,
        title="Distribuição de Idade por Status de Renovação",
        color_discrete_map={"Renovou": BLUE, "Não Renovou": RED},
    )
    apply_style(fig)
    st.plotly_chart(fig, width="stretch")

    st.divider()
    _pr_taxa = (
        dff.groupby("Perfil_Risco")["Flag_Renovou"]
        .apply(lambda x: (x == 0).mean() * 100)
    )
    _pf_taxa = (
        dff.groupby("Profissao")["Flag_Renovou"]
        .apply(lambda x: (x == 0).mean() * 100)
    )
    _uso_taxa = (
        dff.groupby("Uso_Veiculo")["Flag_Renovou"]
        .apply(lambda x: (x == 0).mean() * 100)
    )
    _faixa_etaria = pd.cut(
        dff["Idade"],
        bins=[0, 25, 35, 45, 55, 65, 120],
        labels=["< 25", "25–35", "35–45", "45–55", "55–65", "65+"],
    )
    _idade_taxa = (
        dff.assign(_fx=_faixa_etaria)
        .groupby("_fx", observed=True)["Flag_Renovou"]
        .apply(lambda x: (x == 0).mean() * 100)
    )
    _ci1, _ci2 = st.columns(2)
    with _ci1:
        st.info(
            f"**Perfil de Risco:** clientes com perfil **'{_pr_taxa.idxmax()}'** têm a maior taxa de "
            f"não renovação: **{fmt_pct(_pr_taxa.max())}**, contra {fmt_pct(_pr_taxa.min())} "
            f"do perfil '{_pr_taxa.idxmin()}'."
        )
        st.info(
            f"**Profissão:** '{_pf_taxa.idxmax()}' tem taxa de não renovação "
            f"**{fmt_brl(_pf_taxa.max() - _pf_taxa.min(), 1)} pp** acima de '{_pf_taxa.idxmin()}' "
            f"({fmt_pct(_pf_taxa.max())} vs {fmt_pct(_pf_taxa.min())})."
        )
    with _ci2:
        st.info(
            f"**Uso do Veículo:** modalidade **'{_uso_taxa.idxmax()}'** concentra o maior churn — "
            f"**{fmt_pct(_uso_taxa.max())}** de não renovação."
        )
        st.info(
            f"**Faixa Etária:** a faixa **{_idade_taxa.idxmax()} anos** registra a maior taxa de "
            f"não renovação: **{fmt_pct(_idade_taxa.max())}**."
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Análise de Prêmio
# ─────────────────────────────────────────────────────────────────────────────
with t3:
    st.header("Análise de Prêmio")

    dp = dff.copy()
    dp["Diferenca_Premio"] = dp["Premio_Final"] - dp["Premio_Mercado"]
    dp["Status"] = dp["Flag_Renovou"].map({1: "Renovou", 0: "Não Renovou"})

    col1, col2 = st.columns(2)
    with col1:
        melted = dp[["Status", "Premio_Final", "Premio_Mercado"]].melt(
            id_vars="Status", var_name="Tipo", value_name="Valor (R$)"
        )
        melted["Tipo"] = melted["Tipo"].map({
            "Premio_Final":   "Prêmio Final (SeguraAí)",
            "Premio_Mercado": "Prêmio da Concorrência",
        })
        fig = px.box(
            melted, x="Status", y="Valor (R$)", color="Tipo",
            title="Prêmio Final (SeguraAí) vs Concorrência por Status de Renovação",
            color_discrete_sequence=[BLUE, ORANGE],
        )
        apply_style(fig)
        st.plotly_chart(fig, width="stretch")

    with col2:
        fig = px.histogram(
            dp, x="Diferenca_Premio", color="Status",
            barmode="overlay", opacity=0.7, nbins=40,
            title="Distribuição: Prêmio Final − Prêmio da Concorrência",
            color_discrete_map={"Renovou": BLUE, "Não Renovou": RED},
            labels={"Diferenca_Premio": "Diferença vs Concorrência (R$)"},
        )
        fig.add_vline(x=0, line_dash="dash", line_color="white",
                      annotation_text="Paridade com a concorrência")
        apply_style(fig)
        st.plotly_chart(fig, width="stretch")

    sample = dp.sample(min(2_000, len(dp)), random_state=42)
    mn = dp["Premio_Mercado"].min()
    mx = dp["Premio_Mercado"].max()
    fig = px.scatter(
        sample, x="Premio_Mercado", y="Premio_Final", color="Status",
        opacity=0.45,
        title="Prêmio Final (SeguraAí) vs Prêmio da Concorrência — amostra de até 2.000 pontos",
        color_discrete_map={"Renovou": BLUE, "Não Renovou": RED},
        labels={"Premio_Mercado": "Prêmio da Concorrência (R$)", "Premio_Final": "Prêmio Final (R$)"},
    )
    fig.add_shape(
        type="line", x0=mn, y0=mn, x1=mx, y1=mx,
        line=dict(color="white", dash="dot", width=1),
    )
    apply_style(fig)
    st.plotly_chart(fig, width="stretch")

    d0 = dp[dp["Flag_Renovou"] == 0]["Diferenca_Premio"].mean()
    d1 = dp[dp["Flag_Renovou"] == 1]["Diferenca_Premio"].mean()
    p0 = (dp[dp["Flag_Renovou"] == 0]["Diferenca_Premio"] > 0).mean() * 100
    p1 = (dp[dp["Flag_Renovou"] == 1]["Diferenca_Premio"] > 0).mean() * 100

    st.markdown(f"""
    <div class="insight-box">
        <h4>💡 Insight — Impacto do Sobrepreço na Renovação</h4>
        <p>Clientes que <strong>não renovaram</strong> pagaram em média
        <strong>R$ {fmt_brl(d0)}</strong> acima do valor cobrado pela concorrência
        (Prêmio de Mercado), enquanto os que <strong>renovaram</strong> pagaram em média
        <strong>R$ {fmt_brl(d1)}</strong>.</p>
        <p><strong>{fmt_pct(p0)}</strong> dos não renovadores tinham prêmio acima da concorrência,
        contra <strong>{fmt_pct(p1)}</strong> dos renovadores —
        evidência de que o sobrepreço em relação ao mercado é um fator determinante na saída de clientes.</p>
    </div>
    """, unsafe_allow_html=True)

    if d0 > 0 and d0 > d1:
        st.warning(
            f"⚠️ Quem **não renova** paga em média R$ {fmt_brl(d0)} **acima do valor da concorrência**, "
            f"enquanto quem renova paga R$ {fmt_brl(abs(d1))} "
            f"{'acima' if d1 >= 0 else 'abaixo'} — diferença de "
            f"R$ {fmt_brl(abs(d0 - d1))} entre os grupos. O sobrepreço vs concorrência é um driver direto de churn."
        )
    elif d0 < 0 and d1 < 0:
        st.success(
            f"✅ Ambos os grupos pagam abaixo do valor da concorrência "
            f"(não renovadores: R$ {fmt_brl(abs(d0))} abaixo; "
            f"renovadores: R$ {fmt_brl(abs(d1))} abaixo). Preço não parece ser o principal driver de churn."
        )
    else:
        st.info(
            f"ℹ️ Diferença vs concorrência: não renovadores R$ {fmt_brl(d0)} | "
            f"renovadores R$ {fmt_brl(d1)}. Analisar outros fatores além do preço."
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — Correlações
# ─────────────────────────────────────────────────────────────────────────────
with t4:
    st.header("Análise de Correlação")

    num_cols = dff.select_dtypes(include=np.number).columns.tolist()
    corr_mat = dff[num_cols].corr()
    corr_display = corr_mat.rename(columns=RENAME_COLS, index=RENAME_COLS)

    fig = px.imshow(
        corr_display,
        title="Heatmap de Correlação — Variáveis Numéricas",
        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        text_auto=".2f", aspect="auto",
    )
    apply_style(fig, height=600)
    st.plotly_chart(fig, width="stretch")

    if "Flag_Renovou" in corr_mat.columns:
        ct = (
            corr_mat["Flag_Renovou"]
            .drop("Flag_Renovou")
            .abs()
            .sort_values(ascending=True)
        )
        ct.index = [RENAME_COLS.get(i, i) for i in ct.index]
        fig = px.bar(
            x=ct.values, y=ct.index, orientation="h",
            title="Correlação Absoluta com Renovação (variável alvo)",
            labels={"x": "Correlação Absoluta", "y": "Variável"},
            color=ct.values, color_continuous_scale=[BLUE, RED],
        )
        apply_style(fig)
        st.plotly_chart(fig, width="stretch")

    if "Flag_Renovou" in corr_mat.columns:
        _corr_target = corr_mat["Flag_Renovou"].drop("Flag_Renovou").sort_values(ascending=False)
        _top_pos_var  = _corr_target.index[0]
        _top_neg_var  = _corr_target.index[-1]
        _top_pos_nm   = RENAME_COLS.get(_top_pos_var, _top_pos_var)
        _top_neg_nm   = RENAME_COLS.get(_top_neg_var, _top_neg_var)
        _top_pos_val  = _corr_target.iloc[0]
        _top_neg_val  = _corr_target.iloc[-1]
        st.success(
            f"✅ **Maior correlação positiva com renovação:** {_top_pos_nm} "
            f"(r = {fmt_brl(_top_pos_val, 3)}) — clientes com maior {_top_pos_nm} "
            "tendem a renovar mais. Usar como indicador de fidelização."
        )
        st.warning(
            f"⚠️ **Maior correlação negativa com renovação:** {_top_neg_nm} "
            f"(r = {fmt_brl(_top_neg_val, 3)}) — quanto maior o(a) {_top_neg_nm}, "
            "menor a propensão a renovar. Monitorar este indicador na régua de risco."
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 — Modelo de Classificação de Risco
# ─────────────────────────────────────────────────────────────────────────────
with t5:
    st.header("Modelo de Classificação de Risco")
    st.caption(
        "O modelo é treinado sobre o conjunto **completo** de dados (sem filtros) "
        "para garantir estabilidade e representatividade."
    )

    @st.cache_data
    def train_model(_df: pd.DataFrame) -> dict:
        dm = _df.copy()
        for col in dm.select_dtypes(include="str").columns:
            dm[col] = LabelEncoder().fit_transform(dm[col].astype(str))

        X = dm.drop(columns=["Flag_Renovou"])
        y = dm["Flag_Renovou"]

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced")
        clf.fit(X_tr, y_tr)

        y_pred = clf.predict(X_te)
        return {
            "acc":  accuracy_score(y_te, y_pred),
            "prec": precision_score(y_te, y_pred, average="macro", zero_division=0),
            "rec":  recall_score(y_te, y_pred, average="macro", zero_division=0),
            "imp":  pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False),
            "prob": clf.predict_proba(X)[:, 1],
        }

    with st.spinner("Treinando Random Forest…"):
        m = train_model(df)

    c1, c2, c3 = st.columns(3)
    c1.metric("Acurácia",         fmt_pct(m["acc"]  * 100))
    c2.metric("Precisão (macro)", fmt_pct(m["prec"] * 100))
    c3.metric("Recall (macro)",   fmt_pct(m["rec"]  * 100))
    st.divider()

    risk_labels = pd.cut(
        m["prob"], bins=[0, 0.33, 0.66, 1.0],
        labels=["Baixo", "Médio", "Alto"], include_lowest=True,
    )
    df_risk = df.assign(
        Prob_Nao_Renovar=m["prob"].round(3),
        Nivel_Risco=risk_labels,
    )

    ca, cb = st.columns(2)
    with ca:
        top10 = m["imp"].head(10).sort_values(ascending=True)
        top10.index = [RENAME_COLS.get(i, i) for i in top10.index]
        fig = px.bar(
            x=top10.values, y=top10.index, orientation="h",
            title="Top 10 — Feature Importance (Random Forest)",
            labels={"x": "Importância", "y": "Variável"},
            color=top10.values, color_continuous_scale=[BLUE, RED],
        )
        apply_style(fig)
        st.plotly_chart(fig, width="stretch")

    with cb:
        rc = risk_labels.value_counts().reset_index()
        rc.columns = ["Nível", "n"]
        fig = px.bar(
            rc, x="Nível", y="n", text_auto=True,
            title="Distribuição de Clientes por Nível de Risco",
            color="Nível",
            color_discrete_map={"Baixo": BLUE, "Médio": ORANGE, "Alto": RED},
            labels={"n": "Clientes"},
        )
        apply_style(fig)
        st.plotly_chart(fig, width="stretch")

    st.subheader("Top 20 Clientes com Maior Probabilidade de Não Renovar")
    show_cols = [
        "Idade", "Genero", "Profissao", "Perfil_Risco",
        "Premio_Final", "Prob_Nao_Renovar", "Nivel_Risco",
    ]
    st.dataframe(
        df_risk[show_cols]
        .sort_values("Prob_Nao_Renovar", ascending=False)
        .head(20)
        .reset_index(drop=True)
        .rename(columns=RENAME_COLS),
        width="stretch",
    )

    st.divider()
    _n_alto  = int((risk_labels == "Alto").sum())
    _n_medio = int((risk_labels == "Médio").sum())
    _n_baixo = int((risk_labels == "Baixo").sum())
    _n_total = len(risk_labels)
    _top_feat_var  = m["imp"].index[0]
    _top_feat_nm   = RENAME_COLS.get(_top_feat_var, _top_feat_var)
    _top_feat_pct  = m["imp"].iloc[0] * 100

    if _n_alto / _n_total * 100 > 20:
        st.warning(
            f"⚠️ **{fmt_int(_n_alto)} clientes ({fmt_pct(_n_alto / _n_total * 100)}) estão em risco Alto** — "
            "esse grupo exige ação imediata antes do vencimento das apólices. "
            f"Risco Médio: {fmt_int(_n_medio)} ({fmt_pct(_n_medio / _n_total * 100)}) | "
            f"Risco Baixo: {fmt_int(_n_baixo)} ({fmt_pct(_n_baixo / _n_total * 100)})."
        )
    else:
        st.info(
            f"**Distribuição de risco:** {fmt_int(_n_alto)} em Alto ({fmt_pct(_n_alto / _n_total * 100)}) · "
            f"{fmt_int(_n_medio)} em Médio ({fmt_pct(_n_medio / _n_total * 100)}) · "
            f"{fmt_int(_n_baixo)} em Baixo ({fmt_pct(_n_baixo / _n_total * 100)})."
        )
    st.info(
        f"**Principal variável preditiva:** {_top_feat_nm} ({fmt_pct(_top_feat_pct)} de relevância no modelo) — "
        "priorizar o monitoramento desta variável aumenta a efetividade das ações de retenção."
    )
    _acc_pct = m["acc"] * 100
    if _acc_pct >= 85:
        st.success(
            f"✅ **Performance excelente:** {fmt_pct(_acc_pct)} de acurácia. O modelo identifica "
            "corretamente a grande maioria dos clientes em risco de saída, viabilizando "
            "campanhas preventivas de alta precisão."
        )
    elif _acc_pct >= 75:
        st.info(
            f"**Performance boa:** {fmt_pct(_acc_pct)} de acurácia. As previsões são confiáveis "
            "para priorizar ações de retenção no portfólio."
        )
    else:
        st.warning(
            f"⚠️ **Performance moderada:** {fmt_pct(_acc_pct)} de acurácia. Recomenda-se enriquecer "
            "os dados ou ajustar hiperparâmetros para melhorar as previsões."
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 6 — Planos de Ação
# ─────────────────────────────────────────────────────────────────────────────
with t6:
    st.header("Planos de Ação Recomendados")

    _base    = df.assign(Diferenca_Premio=df["Premio_Final"] - df["Premio_Mercado"])
    _p_acima = (_base[_base["Flag_Renovou"] == 0]["Diferenca_Premio"] > 0).mean() * 100
    _t_up    = (
        (_base[_base["Perfil_Risco"] == "Subindo"]["Flag_Renovou"] == 0).mean() * 100
        if "Subindo" in df["Perfil_Risco"].values else 0.0
    )
    _t_stable = (
        (_base[_base["Perfil_Risco"] == "Estável"]["Flag_Renovou"] == 0).mean() * 100
        if "Estável" in df["Perfil_Risco"].values else 0.0
    )

    planos = [
        {
            "icon": "💲",
            "titulo": "Revisão da Política de Pricing",
            "texto": (
                f"{fmt_pct(_p_acima, 0)} dos clientes que não renovaram pagavam prêmio acima do valor "
                "cobrado pela concorrência (Prêmio de Mercado). "
                "Implante alertas automáticos que disparem uma revisão de pricing quando o prêmio calculado "
                "superar o valor da concorrência em mais de 10%, antes do envio da proposta de renovação."
            ),
        },
        {
            "icon": "📈",
            "titulo": "Retenção Proativa — Perfil de Risco Crescente",
            "texto": (
                f"Clientes com perfil de risco crescente (Subindo) têm taxa de não renovação de {fmt_pct(_t_up)}, "
                f"vs {fmt_pct(_t_stable)} do perfil estável. "
                "Crie um fluxo de acompanhamento proativo com contato 60 dias antes do vencimento "
                "e oferta de revisão de cobertura personalizada para esse grupo."
            ),
        },
        {
            "icon": "🤖",
            "titulo": "Score de Risco via Machine Learning em Produção",
            "texto": (
                "Exporte o modelo RandomForest deste dashboard para um pipeline de dados que gere, "
                "semanalmente, a lista de clientes com alto risco de não renovação nos próximos 90 dias. "
                "Acione campanhas de retenção segmentadas por nível de risco (Alto / Médio / Baixo) "
                "com abordagens e descontos diferenciados."
            ),
        },
        {
            "icon": "🚗",
            "titulo": "Segmentação por Uso do Veículo",
            "texto": (
                "A análise por uso do veículo revela segmentos com comportamentos distintos de renovação. "
                "Personalize as propostas de renovação conforme o perfil de uso (comercial vs. pessoal) "
                "e crie condições especiais de pagamento para os segmentos com maior propensão à saída."
            ),
        },
        {
            "icon": "🏥",
            "titulo": "Produto Dedicado para Profissionais da Saúde",
            "texto": (
                "Clientes da área médica apresentam comportamento distinto do perfil geral. "
                "Desenvolva coberturas adaptadas à rotina desse público — proteção em plantões, "
                "cobertura estendida — e facilidades de pagamento para reduzir a taxa de saída "
                "nesse segmento de alto valor para a SeguraAí."
            ),
        },
    ]

    for p in planos:
        st.markdown(f"""
        <div class="action-card">
            <h4>{p['icon']} {p['titulo']}</h4>
            <p>{p['texto']}</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    _pior_perfil_t6 = (
        df.groupby("Perfil_Risco")["Flag_Renovou"]
        .apply(lambda x: (x == 0).mean() * 100)
        .idxmax()
    )
    _top_feat_t6 = RENAME_COLS.get(m["imp"].index[0], m["imp"].index[0])
    st.info(
        "**Resumo dos 3 principais fatores de risco identificados na base completa:**\n\n"
        f"1. 💲 **Sobrepreço:** {fmt_pct(_p_acima, 0)} dos não renovadores pagavam acima do valor da concorrência — "
        "fator de maior impacto imediato na decisão de saída.\n\n"
        f"2. 📈 **Perfil de risco '{_pior_perfil_t6}':** maior taxa de não renovação entre os perfis — "
        "grupo que exige acompanhamento proativo 60 dias antes do vencimento.\n\n"
        f"3. 🤖 **{_top_feat_t6}:** variável mais importante no modelo preditivo — "
        "incorporar no score de risco operacional garante maior precisão nas campanhas de retenção."
    )
