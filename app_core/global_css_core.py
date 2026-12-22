# -*- coding: utf-8 -*-
"""Global UI CSS injection for the Plays app."""
from __future__ import annotations
from typing import Any


def inject_global_ui_css(st: Any) -> None:
    st.markdown(
        """
<style>
  :root {
    --gb-accent: #2daac4;
    --gb-panel: rgba(255,255,255,0.035);
    --gb-panel-border: rgba(255,255,255,0.12);
  }
  .main .block-container {
    padding-top: 1.2rem;
    padding-bottom: 1.2rem;
  }
  .gb-hero {
    border: 1px solid var(--gb-panel-border);
    background: linear-gradient(135deg, rgba(45,170,196,0.10), rgba(255,255,255,0.02));
    border-radius: 14px;
    padding: 12px 14px;
    margin-bottom: 10px;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.04);
  }
  .gb-hero-tab {
    background:
      radial-gradient(circle at top right, rgba(45,170,196,0.14), transparent 32%),
      linear-gradient(135deg, rgba(45,170,196,0.10), rgba(255,255,255,0.02));
  }
  .gb-hero .title {
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: 0.01em;
    line-height: 1.15;
  }
  .gb-hero .sub {
    opacity: 0.80;
    margin-top: 4px;
    font-size: 0.92rem;
  }
  .gb-eyebrow {
    display: inline-block;
    margin-bottom: 6px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: rgba(255,255,255,0.66);
  }
  .gb-chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 10px;
  }
  .gb-chip {
    display: inline-flex;
    align-items: center;
    min-height: 26px;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.10);
    font-size: 0.78rem;
    line-height: 1;
    color: rgba(255,255,255,0.88);
  }
  .gb-section-head {
    margin: 0.4rem 0 0.75rem 0;
  }
  .gb-section-title {
    font-size: 1rem;
    font-weight: 760;
    line-height: 1.15;
    letter-spacing: 0.01em;
  }
  .gb-section-sub {
    margin-top: 4px;
    font-size: 0.88rem;
    color: rgba(255,255,255,0.72);
  }
  div[data-testid="stTabs"] button[role="tab"] {
    border-radius: 10px;
    padding: 0.35rem 0.75rem;
    margin-right: 0.25rem;
    transition: background 120ms ease, border-color 120ms ease;
  }
  div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: rgba(45,170,196,0.14);
    border-bottom-color: var(--gb-accent) !important;
    box-shadow: inset 0 0 0 1px rgba(45,170,196,0.22);
  }
  .stButton > button {
    border-radius: 10px;
  }
  div[data-testid="stExpander"] {
    background: var(--gb-panel);
    border: 1px solid var(--gb-panel-border);
    border-radius: 10px;
  }
  div[data-testid="stMetric"] {
    border: 1px solid var(--gb-panel-border);
    border-radius: 10px;
    padding: 8px 10px;
    background: rgba(255,255,255,0.02);
  }
  /* ---- CELULAR (22/12/2026) ----------------------------------------------
     So vale em tela estreita (ate 640 px); no computador nada muda.
     Seletores do HTML do Streamlit 1.69 (abas sao div[data-testid=stTab]). */
  @media (max-width: 640px) {
    .main .block-container, [data-testid="stMainBlockContainer"] {
      padding-left: 0.7rem; padding-right: 0.7rem;  /* topo fica: e o espaco da barra do Streamlit */
    }
    /* topo: GABINETE numa linha so */
    .gb-hero { display: flex; align-items: baseline; gap: 10px;
               padding: 6px 12px; margin-bottom: 6px; border-radius: 10px; }
    .gb-hero .title { font-size: 1.05rem; }
    .gb-hero .sub { margin-top: 0; font-size: 0.75rem; }
    .gb-hero-tab { display: block; }
    /* confronto aberto: some Time 1 / Time 2 / BO travados e o titulo;
       fica so o botao "Trocar confronto" (os times estao nos cartoes) */
    .st-key-seletor_confronto:has(.st-key-teamA input:disabled) h3,
    .st-key-seletor_confronto:has(.st-key-teamA input:disabled) [data-testid="stHeadingWithActionElements"],
    .st-key-seletor_confronto:has(.st-key-teamA input:disabled) [data-testid="stColumn"]:not(:last-child) {
      display: none !important;
    }
    /* nada aberto: Time 1 | Time 2 na mesma linha, BO | Acao na de baixo */
    .st-key-seletor_confronto > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"],
    .st-key-seletor_confronto > [data-testid="stHorizontalBlock"] {
      flex-wrap: wrap !important; flex-direction: row !important; gap: 6px 8px !important;
    }
    .st-key-seletor_confronto [data-testid="stColumn"] { min-width: 0 !important; }
    .st-key-seletor_confronto [data-testid="stColumn"]:nth-child(1),
    .st-key-seletor_confronto [data-testid="stColumn"]:nth-child(2) { flex: 1 1 calc(50% - 8px) !important; width: auto !important; }
    .st-key-seletor_confronto [data-testid="stColumn"]:nth-child(3) { flex: 0 0 76px !important; width: 76px !important; }
    .st-key-seletor_confronto [data-testid="stColumn"]:nth-child(4) { flex: 1 1 0 !important; width: auto !important; }
    .st-key-seletor_confronto h3 { font-size: 1.15rem; padding: 0.2rem 0 0.1rem 0; }
    /* abas quebram em 2 linhas em vez de sumir pela direita */
    [data-testid="stMain"] [role="tablist"] {
      flex-wrap: wrap !important; overflow: visible !important; row-gap: 4px; column-gap: 4px;
    }
    [data-testid="stMain"] [role="tablist"] [data-testid="stTab"] {
      padding: 4px 9px !important; margin: 0 !important; border-radius: 8px; flex: 0 0 auto;
      border: 1px solid rgba(128,128,128,0.28);
    }
    [data-testid="stMain"] [role="tablist"] [data-testid="stTab"] p { font-size: 0.82rem; }
    [data-testid="stMain"] [role="tablist"] [data-testid="stTab"][aria-selected="true"] {
      background: rgba(45,170,196,0.16); border-color: #2daac4;
    }
    /* Visao Geral: Confianca / Score / Base lado a lado, pequenos */
    .st-key-visao_metricas [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 6px !important; }
    .st-key-visao_metricas [data-testid="stColumn"] { min-width: 0 !important; width: auto !important; flex: 1 1 0 !important; }
    .st-key-visao_metricas [data-testid="stMetric"] { padding: 5px 7px; border-color: rgba(128,128,128,0.30); }
    .st-key-visao_metricas [data-testid="stMetricLabel"] p { font-size: 0.68rem; }
    .st-key-visao_metricas [data-testid="stMetricValue"] { font-size: 1.0rem; line-height: 1.25; }
    .st-key-visao_metricas [data-testid="stMetricValue"] div { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    /* aba Players: filtros 2x2 e os numeros do laboratorio pequenos lado a lado */
    .st-key-players_filtros [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; flex-direction: row !important; gap: 6px 8px !important; }
    .st-key-players_filtros [data-testid="stColumn"] { flex: 1 1 calc(50% - 8px) !important; width: auto !important; min-width: 0 !important; }
    .st-key-lab_metricas [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 6px !important; }
    .st-key-lab_metricas [data-testid="stColumn"] { min-width: 0 !important; width: auto !important; flex: 1 1 0 !important; }
    .st-key-lab_metricas [data-testid="stMetric"] { padding: 5px 7px; border-color: rgba(128,128,128,0.30); }
    .st-key-lab_metricas [data-testid="stMetricLabel"] p { font-size: 0.66rem; }
    .st-key-lab_metricas [data-testid="stMetricValue"] { font-size: 1.0rem; line-height: 1.25; }
    /* linhas tecnicas (calibracao/camadas/microseg): fora do celular;
       continuam no computador */
    [class*="st-key-linha_tecnica_"] { display: none !important; }
  }
</style>
        """,
        unsafe_allow_html=True,
    )
