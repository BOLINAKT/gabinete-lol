# -*- coding: utf-8 -*-
"""Mistura da NOTA POR JOGADOR na chance do mapa (LoL, 28/10/2026, aprovada por ele).

nota_jogadores_lol.json (robo de retreino, tools/nota_jogadores_lol.py) traz a forca
de cada time = media das notas do ultimo elenco. Entra DEPOIS do blend hibrido --
o mesmo ponto da regua em que foi provada:
    logit = c * ((1-w)*logit(p_modelo) + w*logit(p_jogador))

SO EM JOGO DE LIGA NACIONAL (a regra que ele escolheu): os dois times com a MESMA
liga de origem e o jogo nao entre regioes. Fora disso (Mundial, MSI, EMEA Masters,
promocao), a prova cega deu ganho zero ou negativo e nada muda.
Sem o arquivo ou sem um dos times nele: None, e o app segue como sempre.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

ARQ = Path(__file__).resolve().parents[1] / "nota_jogadores_lol.json"
_CACHE: Dict[str, Any] = {"mtime": None, "dados": None}


def _dados() -> Optional[dict]:
    try:
        mt = ARQ.stat().st_mtime
    except OSError:
        return None
    if _CACHE["mtime"] != mt:
        try:
            _CACHE["dados"] = json.loads(ARQ.read_text(encoding="utf-8"))
            _CACHE["mtime"] = mt
        except (OSError, ValueError):
            return None
    return _CACHE["dados"]


def _lg(p: float) -> float:
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


MIN_CONHECIDOS = 3     # escalacao da tela so vale com 3+ jogadores achados no arquivo (senao: chave que nao casa)
MIN_TROCADOS = 2       # e so com 2+ jogadores fora do ultimo elenco: com 1 trocado o ganho medido foi zero (empate)


JOGOS_PARA_CONFIAR = 5  # jogador com menos jogos que isto na liga do time: a tela avisa


def _travar(d: dict, ent: dict, k: str, v: float, avisos: Optional[list]) -> float:
    """TRAVA DA SUBIDA DE LIGA (22/12/2026): jogador que vem de liga de base (LFL, EM, LCK CL...) para a liga
    principal do time entra com a nota limitada a faixa p10-p90 dela -- o Elo de la nao se compara com o daqui
    (Vitality x GiantX foi a 10,8% por isso). Mesma regra do robo (tools/nota_jogadores_lol.py, medida).
    Quem chega de OUTRA liga (qualquer) ou tem poucos jogos nela entra em `avisos` para a tela mostrar."""
    tv = d.get("trava_subida") or {}
    liga_t = str(ent.get("liga_de_origem") or "")
    de = (tv.get("liga_do_jogador") or {}).get(k)
    n = (tv.get("jogos_na_liga") or {}).get(k)
    principais = set(tv.get("ligas_principais") or ())
    novo = v
    if de and liga_t and de != liga_t and de not in principais and liga_t in principais:
        fx = (tv.get("faixa_por_liga") or {}).get(liga_t)
        if fx and len(fx) == 2:
            novo = min(max(v, float(fx[0])), float(fx[1]))
    if avisos is not None and de and liga_t and (de != liga_t or (n is not None and n < JOGOS_PARA_CONFIAR)):
        avisos.append({"jogador": k, "de": de, "para": liga_t, "nota": round(v, 1), "nota_usada": round(novo, 1),
                       "jogos_na_liga": (n if de == liga_t else 0)})
    return novo


def forca_do_elenco(d: dict, ent: dict, elenco: Any, avisos: Optional[list] = None) -> Optional[float]:
    """Forca pela ESCALACAO DA TELA (22/12/2026): media das notas; jogador sem nota (estreante) entra com a
    nota do time, como no robo. None quando nao da para confiar (menos de 3 achados): fica a do arquivo.
    Medido: com 2+ jogadores novos, escalacao real x ultimo elenco = +0,035 de log-loss (IC95 [+0,017; +0,056])."""
    js = d.get("jogadores") or {}
    ks = [str(k).strip() for k in (elenco or []) if str(k or "").strip()]
    if len(ks) < MIN_CONHECIDOS or not js:
        return None
    ks = [k if (k in js or ("nome:" + k) not in js) else "nome:" + k for k in ks]
    ultimo = {str(j) for j in (ent.get("ultimo_elenco") or [])}
    if not ultimo or len(ultimo - set(ks)) < MIN_TROCADOS:
        return None     # 0 ou 1 trocado: fica a forca do arquivo (medido 21/12: 1 trocado empata; 2+ ganha +0,038)
    notas = [js.get(k) for k in ks]
    if sum(v is not None for v in notas) < MIN_CONHECIDOS:
        return None
    notas = [None if v is None else _travar(d, ent, k, float(v), avisos) for k, v in zip(ks, notas)]
    base = float(ent.get("elo_time", ent.get("forca", 0.0)) or 0.0)
    # posicao vazia ("ninguem") conta como jogador desconhecido; nunca deixa a media com 4 subir a forca
    notas += [None] * max(0, 5 - len(notas))
    return sum(float(v) if v is not None else base for v in notas) / len(notas)


def p_com_jogadores(time_a: str, time_b: str, p_modelo: float, *, entre_regioes: bool = False,
                    dados: Optional[dict] = None, elenco_a: Any = None, elenco_b: Any = None) -> Dict[str, Any]:
    """{aplicado, motivo, p_final?, p_jogador?, ...}. Nunca levanta."""
    d = dados if dados is not None else _dados()
    try:
        p_modelo = float(p_modelo)
    except (TypeError, ValueError):
        return {"aplicado": False, "motivo": "sem chance do modelo"}
    if not d or not math.isfinite(p_modelo):
        return {"aplicado": False, "motivo": "sem o arquivo da nota por jogador"}
    times = d.get("times") or {}
    a, b = times.get(str(time_a)), times.get(str(time_b))
    if not a or not b:
        return {"aplicado": False, "motivo": "time sem nota por jogador"}
    la, lb = a.get("liga_de_origem"), b.get("liga_de_origem")
    if entre_regioes or not la or la != lb:
        return {"aplicado": False, "motivo": f"so em jogo de liga nacional ({la or '?'} x {lb or '?'})",
                "liga_a": la, "liga_b": lb}
    par = d.get("parametros") or {}
    w, c = float(par.get("w_jogador", 0.7)), float(par.get("temperatura", 1.3))
    av_a, av_b = [], []
    fa_t, fb_t = forca_do_elenco(d, a, elenco_a, av_a), forca_do_elenco(d, b, elenco_b, av_b)
    fa = float(a["forca"]) if fa_t is None else fa_t
    fb = float(b["forca"]) if fb_t is None else fb_t
    p_j = 1.0 / (1.0 + 10 ** (-(fa - fb) / 400.0))
    z = c * ((1 - w) * _lg(p_modelo) + w * _lg(p_j))
    return {"aplicado": True, "motivo": f"liga nacional ({la})", "p_jogador": p_j,
            "p_final": 1.0 / (1.0 + math.exp(-z)), "w": w, "c": c,
            "forca_a": fa, "forca_b": fb, "liga_a": la, "liga_b": lb,
            "forca_a_arquivo": float(a["forca"]), "forca_b_arquivo": float(b["forca"]),
            "escalacao_da_tela": (fa_t is not None, fb_t is not None),
            "chegados_a": av_a if fa_t is not None else [], "chegados_b": av_b if fb_t is not None else []}


def aviso_chegados(info: Optional[dict], time_a: str, time_b: str) -> str:
    """Texto do aviso da tela: a chance depende de jogador recem-chegado (outra liga / poucos jogos nela)."""
    if not info or not info.get("aplicado"):
        return ""
    partes = []
    for tm, chave in ((time_a, "chegados_a"), (time_b, "chegados_b")):
        av = info.get(chave) or []
        if not av:
            continue
        ligas = sorted({x["de"] for x in av if x.get("de") != x.get("para")})
        trav = sum(1 for x in av if x.get("nota_usada") != x.get("nota"))
        poucos = sum(1 for x in av if x.get("de") == x.get("para"))
        txt = f"{tm}: {len(av)} jogador(es) recem-chegado(s)"
        if ligas:
            txt += " de " + ", ".join(ligas)
        if poucos:
            txt += f" ({poucos} com menos de {JOGOS_PARA_CONFIAR} jogos na liga)"
        if trav:
            txt += f"; {trav} com a nota limitada a faixa da liga"
        partes.append(txt)
    if not partes:
        return ""
    return ("Elenco novo: a nota desses jogadores ainda nao foi medida nesta liga, a chance e menos firme. "
            + " · ".join(partes) + ".")
