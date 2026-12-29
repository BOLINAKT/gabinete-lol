# -*- coding: utf-8 -*-
"""O % DA TELA ACONTECE? (20/12/2026). Arquivo identico no LoL e no Dota.

Junta o registro do robo (previsoes_lol.jsonl / previsoes_dota.jsonl, tools/registrar_previsoes.py)
com os resultados do CSV da base e mostra, por faixa: o que a tela disse x o que aconteceu, o
logloss e as estrelas (odd justa < 1,72). Usa a ULTIMA leitura antes do inicio de cada jogo.

Mapa = o 1o mapa do confronto (o "Mapa" do cartao e o preco de um mapa qualquer; o 1o e o unico que
nao depende do placar). Serie = quem fechou a serie (so BO3/BO5 com vencedor na base).

Jogo registrado sem resultado na base aparece contado como "sem resultado ainda" -- nunca some.

  python tools/calibracao_da_tela.py
"""
from __future__ import annotations

import json
import math
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
E_DOTA = (ROOT / "dota_paths.py").exists()
REGISTRO = ROOT / ("previsoes_dota.jsonl" if E_DOTA else "previsoes_lol.jsonl")
FAIXAS = ((0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 1.01))


def _quando(v: Any) -> Optional[datetime]:
    try:
        t = datetime.fromisoformat(str(v).replace("Z", "+00:00").replace(" ", "T"))
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def fechamento(linhas: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Pura: por jogo (times + inicio), a ultima leitura REGISTRADA antes do inicio."""
    ult: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for l in linhas:
        if not l.get("registrado"):
            continue
        ini, lido = _quando(l.get("inicio_utc")), _quando(l.get("lido_em"))
        if ini is None or lido is None or lido >= ini:
            continue
        k = (str(l.get("time_a_base")), str(l.get("time_b_base")), str(l.get("inicio_utc")))
        if k not in ult or str(l["lido_em"]) > str(ult[k]["lido_em"]):
            ult[k] = l
    return list(ult.values())


def resultado(jogos_do_par: List[Tuple[datetime, str, int]], time_a: str, bo: int) -> Dict[str, Optional[int]]:
    """Pura. jogos_do_par: [(quando, vencedor, n)] do confronto na janela, em ordem. Devolve
    {"mapa1": 1/0 (time A venceu o 1o mapa), "serie": 1/0 ou None se a serie nao fechou}."""
    if not jogos_do_par:
        return {"mapa1": None, "serie": None}
    jogos = sorted(jogos_do_par)
    mapa1 = int(jogos[0][1] == time_a)
    va = sum(1 for _, v, _ in jogos if v == time_a)
    vb = len(jogos) - va
    precisa = bo // 2 + 1
    serie = None
    if bo > 1 and max(va, vb) >= precisa:
        serie = int(va > vb)
    return {"mapa1": mapa1, "serie": serie}


def _csv_da_base() -> List[Path]:
    pasta = ROOT / "CSV_DIARIO"
    return sorted(p for p in pasta.glob("*.csv") if p.stat().st_size > 1_000_000)


def carregar_resultados() -> Dict[frozenset, List[Tuple[datetime, str, int]]]:
    """{frozenset({time1, time2}): [(quando, vencedor, n)]} a partir das linhas de time do CSV."""
    import pandas as pd
    fora: Dict[frozenset, List[Tuple[datetime, str, int]]] = {}
    for arq in _csv_da_base():
        try:
            d = pd.read_csv(arq, usecols=["gameid", "date", "teamname", "result", "participantid"], low_memory=False)
        except (OSError, ValueError):
            continue
        d = d[d["participantid"].isin([100, 200])].dropna(subset=["teamname", "result", "date"])
        for gid, g in d.groupby("gameid"):
            if len(g) != 2:
                continue
            t1, t2 = str(g.iloc[0]["teamname"]), str(g.iloc[1]["teamname"])
            venc = t1 if int(g.iloc[0]["result"]) == 1 else t2
            q = _quando(str(g.iloc[0]["date"]))
            if q is None:
                continue
            fora.setdefault(frozenset((t1, t2)), []).append((q, venc, 0))
    return fora


def _faixas(pares: List[Tuple[float, int]]) -> List[str]:
    fav = [(max(p, 1 - p), y if p >= 0.5 else 1 - y) for p, y in pares]
    fora = []
    for a, b in FAIXAS:
        g = [(p, y) for p, y in fav if a <= p < b]
        if g:
            disse = sum(p for p, _ in g) / len(g)
            acont = sum(y for _, y in g) / len(g)
            fora.append("  {:.0%}-{:.0%}: n={:4d}  disse {:.1%}  aconteceu {:.1%}  ({:+.1f} pontos)".format(
                a, min(b, 1.0), len(g), disse, acont, 100 * (acont - disse)))
    est = [(p, y) for p, y in fav if 1 / p < 1.72]
    if est:
        fora.append("  estrela (justa < 1,72): n={}  disse {:.1%}  aconteceu {:.1%}".format(
            len(est), sum(p for p, _ in est) / len(est), sum(y for _, y in est) / len(est)))
    return fora


def _ll(p: float, y: int) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def relatorio(linhas: List[Dict[str, Any]], res: Dict[frozenset, List[Tuple[datetime, str, int]]]) -> Dict[str, Any]:
    mapa, serie, sem = [], [], []
    for l in fechamento(linhas):
        a, b = str(l["time_a_base"]), str(l["time_b_base"])
        ini = _quando(l["inicio_utc"])
        janela = [j for j in res.get(frozenset((a, b)), [])
                  if ini - timedelta(hours=3) <= j[0] <= ini + timedelta(hours=14)]
        r = resultado(janela, a, int(l.get("bo") or 1))
        if r["mapa1"] is None:
            sem.append(l)
            continue
        mapa.append((float(l["p_mapa_a"]), r["mapa1"]))
        chave = {3: "p_md3_a", 5: "p_md5_a"}.get(int(l.get("bo") or 1))
        if chave and l.get(chave) is not None and r["serie"] is not None:
            serie.append((float(l[chave]), r["serie"]))
    return {"mapa": mapa, "serie": serie, "sem_resultado": sem}


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError, ValueError):
        pass
    if not REGISTRO.exists():
        print("Ainda sem registro ({}). O robo registrar_previsoes grava de 3 em 3 h.".format(REGISTRO.name))
        return 0
    linhas = [json.loads(t) for t in REGISTRO.read_text(encoding="utf-8").splitlines() if t.strip()]
    nao = [l for l in linhas if not l.get("registrado")]
    rel = relatorio(linhas, carregar_resultados())
    print("Registro: {} linhas ({} sem preco, com motivo).".format(len(linhas), len(nao)))
    for nome in ("mapa", "serie"):
        pares = rel[nome]
        if not pares:
            print("\n{}: ainda sem jogo com resultado.".format(nome.upper()))
            continue
        ll = sum(_ll(p, y) for p, y in pares) / len(pares)
        rnd = random.Random(7)
        boots = sorted(sum(_ll(*rnd.choice(pares)) for _ in pares) / len(pares) for _ in range(1000))
        print("\n{}: {} jogos | logloss {:.4f} (IC95 {:.4f}-{:.4f}; moeda = 0,6931)".format(
            nome.upper(), len(pares), ll, boots[25], boots[974]))
        print("\n".join(_faixas(pares)))
    if rel["sem_resultado"]:
        print("\nsem resultado na base ainda: {} jogo(s) (o CSV ainda nao tem a partida, ou o nome mudou)".format(
            len(rel["sem_resultado"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
