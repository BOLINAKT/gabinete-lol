"""Elencos ANUNCIADOS da temporada nova (22/12/2026, pedido dele: "virar 2027 com os elencos novos").

Na virada do ano a base so tem a escalacao do ultimo jogo (2026). Enquanto um time ainda nao jogou na
temporada nova, a escalacao da odd parte do elenco ja anunciado pelo time (`elencos_anunciados_lol.json`,
com o ID de cada jogador). Depois do primeiro jogo, manda a base (o arquivo deixa de valer sozinho).

A odd so se move pela nota por jogador quando 2+ titulares mudam (regra medida em 21/12/2026)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

ARQUIVO = Path(__file__).resolve().parents[1] / "elencos_anunciados_lol.json"
POS_ML = ("Top", "Jungle", "Mid", "Bot", "Support")
POS_NOME = {"Top": "Top", "Jungle": "Jungle", "Mid": "Mid", "Bot": "ADC", "Support": "Support"}


@lru_cache(maxsize=4)
def _ler(caminho: str, mtime: float) -> dict:
    try:
        d = json.loads(Path(caminho).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def dados(caminho: Optional[Path] = None) -> dict:
    p = Path(caminho or ARQUIVO)
    try:
        return _ler(str(p), p.stat().st_mtime)
    except OSError:
        return {}


def _ultimo_jogo(df_pr: Optional[pd.DataFrame], time: str) -> Optional[pd.Timestamp]:
    if df_pr is None or df_pr.empty or "team" not in df_pr.columns or "date" not in df_pr.columns:
        return None
    sub = df_pr.loc[df_pr["team"].astype(str) == str(time), "date"]
    if sub.empty:
        return None
    m = pd.to_datetime(sub, errors="coerce").max()
    return None if pd.isna(m) else m


def elenco_anunciado(time: str, df_pr: Optional[pd.DataFrame], d: Optional[dict] = None) -> Optional[Dict[str, Any]]:
    """{'ml': {rota: id}, 'nome': {rota: nome}, 'liga', 'temporada', 'fonte'} ou None.

    None quando o time nao esta no arquivo, nao aparece na base ou JA jogou na temporada nova."""
    d = dados() if d is None else d
    vale_ate = pd.to_datetime(d.get("vale_ate"), errors="coerce")
    if pd.isna(vale_ate):
        return None
    for liga, times in (d.get("ligas") or {}).items():
        el = (times or {}).get(str(time))
        if not isinstance(el, dict):
            continue
        ult = _ultimo_jogo(df_pr, time)
        if ult is None or ult >= vale_ate:
            return None     # ja jogou na temporada nova (a base sabe mais) ou a base nao conhece o time
        ml = {p: str((el.get(p) or {}).get("id") or "").strip() for p in POS_ML}
        nomes = {POS_NOME[p]: str((el.get(p) or {}).get("nome") or "").strip() for p in POS_ML}
        if sum(bool(v) for v in ml.values()) < 5:
            return None
        return {"ml": ml, "nome": nomes, "liga": liga, "temporada": d.get("temporada"), "fonte": d.get("fonte", "")}
    return None
