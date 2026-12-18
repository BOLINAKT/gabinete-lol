# -*- coding: utf-8 -*-
"""ROBO DO PLACAR DAS APOSTAS (15/11/2026). Arquivo identico nos dois repositorios.

A cada corrida (.github/workflows/apostas.yml, de 3 em 3 horas):
  1. GRAVA as apostas com valor nas casas dele que ainda nao estavam no arquivo
     (app_core/placar_apostas_core.candidatos: regua = Pinnacle sem margem);
  2. FECHA as que ja comecaram, pelo resultado oficial do mercado na Polymarket;
  3. MEDE no FECHAMENTO da Pinnacle (18/12/2026): a odd pega x a justa da ultima leitura do robo
     da Pinnacle antes do inicio (odds_pinnacle_historico.jsonl) -- sem rede.
Arquivo: apostas_<esporte>.jsonl, uma aposta por linha.

A Polymarket nao abre do Brasil: o passo 2 so funciona no robo (EUA). Rede fora = sai 75 depois
de gravar o passo 1 (o que ja foi visto nao se perde).

Uso: python tools/placar_apostas.py [--sem-rede]
"""
from __future__ import annotations

import json
import sys
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from app_core import placar_apostas_core as pac  # noqa: E402
from app_core import suas_casas_core as sc  # noqa: E402

ESPORTE = sc.esporte(RAIZ)
ARQUIVO = RAIZ / f"apostas_{ESPORTE}.jsonl"
DESISTE_DIAS = 10                 # mercado que nao fechou em 10 dias: "sem_resultado"


def ler(arq: Path = ARQUIVO) -> list:
    if not arq.exists():
        return []
    fora = []
    for l in arq.read_text(encoding="utf-8").splitlines():
        try:
            fora.append(json.loads(l))
        except ValueError:
            continue
    return fora


def gravar(apostas: list, arq: Path = ARQUIVO) -> None:
    arq.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in apostas), encoding="utf-8")


def registrar(apostas: list, agora: datetime) -> int:
    doc = sc.carregar(RAIZ, agora)
    try:
        pin = json.loads((RAIZ / "odds_pinnacle.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pin = {}
    cands = []
    for jogo in doc.get("jogos") or []:
        if jogo.get("polymarket_evento"):
            cands += pac.candidatos(jogo, pin, ESPORTE)
    nov = pac.novas(cands, apostas, agora, ESPORTE)
    apostas += nov
    return len(nov)


def fechar(apostas: list, agora: datetime, buscar) -> int:
    """`buscar(slug)` devolve o evento da Gamma (ou None). Devolve quantas fecharam."""
    n, cache = 0, {}
    for a in apostas:
        t = pac._quando(a.get("inicio_utc"))
        if a.get("resultado") or t is None or t > agora:
            continue
        slug = str(a.get("evento") or "")
        if slug not in cache:
            cache[slug] = buscar(slug)
        ev = cache[slug]
        res = pac.resultado(a, ev) if ev else None
        if res is None and agora - t > timedelta(days=DESISTE_DIAS):
            res = "sem_resultado"
        if res:
            a["resultado"], a["lucro"], a["fechado_em"] = res, pac.lucro(a, res), agora.isoformat(timespec="seconds")
            n += 1
    return n


DESISTE_FECH_H = 24               # sem leitura da Pinnacle 24 h depois do inicio: "sem_fechamento"


def _historico_pinnacle(raiz: Path = RAIZ):
    """(partidas, {id do jogo: [linhas]}) dos arquivos do robo da Pinnacle."""
    partidas, por_jogo = [], {}
    for arq, alvo in (("odds_pinnacle_partidas.jsonl", "p"), ("odds_pinnacle_historico.jsonl", "h")):
        try:
            txt = (raiz / arq).read_text(encoding="utf-8")
        except OSError:
            continue
        for l in txt.splitlines():
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if alvo == "p":
                partidas.append(r)
            else:
                por_jogo.setdefault(r.get("jogo"), []).append(r)
    return partidas, por_jogo


def medir_fechamento(apostas: list, agora: datetime, historico=None) -> int:
    """Grava p_fech / justa_fech / clv_pct nas apostas cujo jogo ja comecou. Devolve quantas mediu."""
    pend = [a for a in apostas if a.get("clv_pct") is None and not a.get("sem_fechamento")
            and (pac._quando(a.get("inicio_utc")) or agora) < agora]
    if not pend:
        return 0
    partidas, por_jogo = historico if historico is not None else _historico_pinnacle()
    n = 0
    for a in pend:
        f = pac.fechamento(a, partidas, lambda j: por_jogo.get(j, []))
        if f:
            a.update(f)
            n += 1
        elif agora - pac._quando(a.get("inicio_utc")) > timedelta(hours=DESISTE_FECH_H):
            a["sem_fechamento"] = True
    return n


def _buscar_na_gamma(slug: str):
    from tools.coletar_polymarket import _get
    evs = _get("events", slug=slug)
    return evs[0] if isinstance(evs, list) and evs else None


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    agora = datetime.now(timezone.utc)
    apostas = ler()
    n_novas = registrar(apostas, agora)
    n_clv = medir_fechamento(apostas, agora)
    gravar(apostas)
    rc, n_fech = 0, 0
    if "--sem-rede" not in sys.argv:
        try:
            n_fech = fechar(apostas, agora, _buscar_na_gamma)
            gravar(apostas)
        except (urllib.error.URLError, OSError, ValueError) as e:
            print(f"[placar {ESPORTE}] rede/API falhou ao fechar: {type(e).__name__}: {e}")
            rc = 75
    print(f"[placar {ESPORTE}] {n_novas} nova(s), {n_fech} fechada(s), {n_clv} medida(s) no fechamento. "
          + pac.texto_do_resumo(pac.resumo(apostas)) + " " + pac.texto_do_fechamento(pac.resumo_do_fechamento(apostas)))
    return rc


if __name__ == "__main__":
    sys.exit(main())
