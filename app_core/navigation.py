from __future__ import annotations

from typing import Dict, List

TAB_ALL: List[str] = [
    "Visão Geral",
    "Modelo × Mercado",
    "Consistência das linhas",
    "Series",
    "Players",
    "Campeões",
    "StatsCamps",
    "Análise de Linha",
    "Parâmetros",
    "Identidade",
    "Melhores apostas",
    "Planilha",
]

TAB_GROUPS: Dict[str, List[str]] = {
    # Rankings saiu em 21/12/2026 (ele nao usava); a tela segue em app_core/rankings_tab_core.py.
    "Fluxo Rápido": [
            "Visão Geral",
        "Modelo × Mercado",
        "Análise de Linha",
        "Series",
        "Players",
        "Campeões",
        "StatsCamps",
        "Melhores apostas",
        "Planilha",
    ],
    "Mercados": [
            "Visão Geral",
        "Modelo × Mercado",
        "Análise de Linha",
        "Series",
        "Players",
        "Campeões",
        "StatsCamps",
        "Melhores apostas",
        "Planilha",
    ],
    "Análise": [
            "Visão Geral",
        "Modelo × Mercado",
        "Análise de Linha",
        "Series",
        "Campeões",
        "Players",
        "StatsCamps",
        "Melhores apostas",
        "Planilha",
    ],
    "Completo": TAB_ALL,
    # Dev: ferramentas internas (calibração de parâmetros, mapeamento de
    # identidade, painel de consistência legada).
    "Dev": [
        "Visão Geral",
        "Consistência das linhas",
        "Parâmetros",
        "Identidade",
    ],
}


def pick_tabs(mode: str) -> List[str]:
    return list(TAB_GROUPS.get(str(mode), TAB_ALL))
