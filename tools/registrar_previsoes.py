# -*- coding: utf-8 -*-
"""GRAVA o que a TELA mostra antes de cada jogo da agenda (20/12/2026). Arquivo identico no LoL e no Dota.

POR QUE
Toda medicao do vencedor ate hoje usou um REPLAY (tools/nota_honesta.py) que para antes das ultimas
camadas do preco servido (trava de poucos jogos, governador, camadas "live", gamma de serie...). Em
20/12 isso ficou concreto: no replay, time com menos de 5 jogos aparecia "65,6% -> aconteceu 54,8%",
mas nao da para saber quanto a tela de verdade erra, porque ela tem camadas que o replay nao tem.
O CS ja grava o preco da tela desde 26/10 (registrar_previsoes.py de la) e e o unico dos tres em que
a calibracao do numero mostrado e medida de fato.

COMO (sem reimplementar nada)
Roda o PROPRIO app sem tela (streamlit AppTest), abre cada confronto pelo mesmo caminho do botao
"Analisar confronto" da agenda (gaveta_jogos_core.abrir_confronto) e copia os numeros do cartao de
odds -- o texto que voce le. Uma linha por jogo por rodada do robo; a medicao usa a ULTIMA leitura
antes do inicio.

REGRA "jogo nunca falta": jogo da agenda que nao deu para precificar tambem vira linha, com o motivo.

  python tools/registrar_previsoes.py            # jogos que comecam nas proximas 12 h
  python tools/registrar_previsoes.py --horas 36 --max 5
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
E_DOTA = (ROOT / "dota_paths.py").exists()
PRINCIPAL = "gabinete_dota_app.py" if E_DOTA else "plays_app.py"
SAIDA = ROOT / ("previsoes_dota.jsonl" if E_DOTA else "previsoes_lol.jsonl")

_NUM = r"([\d]+(?:[.,]\d+)?)"
# "Mapa &nbsp; 1.50 (66.9%)" depois de tirar as tags; o 1o bloco e o Time 1, o 2o o Time 2
_RE_MERCADO = re.compile(r"\b(Mapa|MD3|MD5)\s+" + _NUM + r"\s+\(" + _NUM + r"%\)")


def _agora() -> datetime:
    return datetime.now(timezone.utc)


def _quando(v: Any) -> Optional[datetime]:
    try:
        t = datetime.fromisoformat(str(v).replace("Z", "+00:00").replace(" ", "T"))
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def jogos_a_registrar(agenda: Dict[str, Any], agora: datetime, horas: float) -> List[Dict[str, Any]]:
    """Pura: jogos da agenda que comecam entre agora e agora + `horas`, mais cedo primeiro."""
    fora = []
    for a in agenda.get("jogos") or []:
        ini = _quando(a.get("inicio_utc"))
        if ini is None or not (agora < ini <= agora + timedelta(hours=horas)):
            continue
        if not (a.get("teamA_raw") and a.get("teamB_raw")):
            continue
        fora.append({"time_a": str(a["teamA_raw"]), "time_b": str(a["teamB_raw"]),
                     "inicio_utc": ini.strftime("%Y-%m-%dT%H:%M:%SZ"), "liga": str(a.get("league") or ""),
                     "bo": a.get("bo")})
    return sorted(fora, key=lambda j: j["inicio_utc"])


def ler_cartao(textos: List[str]) -> Dict[str, Any]:
    """Pura: odds e % do cartao principal. Time 1 = 1a ocorrencia de cada mercado, Time 2 = 2a."""
    limpo = " ".join(re.sub(r"<[^>]+>", " ", t).replace("&nbsp;", " ") for t in textos)
    vistos: Dict[str, List[float]] = {}
    for mercado, _odd, pct in _RE_MERCADO.findall(limpo):
        vistos.setdefault(mercado, []).append(float(pct.replace(",", ".")) / 100.0)
    fora: Dict[str, Any] = {}
    for mercado, chave in (("Mapa", "mapa"), ("MD3", "md3"), ("MD5", "md5")):
        v = vistos.get(mercado) or []
        if v:
            fora["p_" + chave + "_a"] = round(v[0], 4)
    return fora


def _bo(v: Any) -> int:
    try:
        b = int(v)
    except (TypeError, ValueError):
        return 1
    return b if b in (1, 3, 5) else 1


def registrar(horas: float, maximo: int, agora: Optional[datetime] = None) -> List[Dict[str, Any]]:
    os.environ.setdefault("GABINETE_VIEWER", "1")
    sys.path.insert(0, str(ROOT))
    from streamlit.testing.v1 import AppTest

    from app_core.gaveta_jogos_core import _agenda, abrir_confronto, resolver_padrao

    agora = agora or _agora()
    lido_em = agora.strftime("%Y-%m-%dT%H:%M:%SZ")
    alvo = jogos_a_registrar(_agenda(), agora, horas)[: max(0, int(maximo))]
    if not alvo:
        return []
    cwd = os.getcwd()
    os.chdir(str(ROOT))
    try:
        at = AppTest.from_file(str(ROOT / PRINCIPAL), default_timeout=900)  # 1.69: relativo e contado a partir de tools/
        at.run()
        sel = [w for w in at.selectbox if w.label == "Time 1"]
        times = list(sel[0].options) if sel else []
        resolver = resolver_padrao(times, ROOT)
        linhas = []
        for j in alvo:
            base = {"lido_em": lido_em, **j, "bo": _bo(j.get("bo"))}
            a, b = resolver(j["time_a"]), resolver(j["time_b"])
            if not (a and b):
                falta = [n for n, r in ((j["time_a"], a), (j["time_b"], b)) if not r]
                linhas.append({**base, "registrado": False,
                               "motivo": "time nao encontrado na base: " + ", ".join(falta)})
                continue
            t0 = time.time()
            try:
                abrir_confronto(at.session_state, a, b, base["bo"])
                at.run()
            except Exception as exc:  # noqa: BLE001 -- um jogo nunca derruba os outros
                linhas.append({**base, "time_a_base": a, "time_b_base": b, "registrado": False,
                               "motivo": "o app falhou: {}: {}".format(type(exc).__name__, str(exc)[:160])})
                continue
            if at.exception:
                linhas.append({**base, "time_a_base": a, "time_b_base": b, "registrado": False,
                               "motivo": "o app mostrou erro: " + str(at.exception[0].value)[:160]})
                continue
            cartao = ler_cartao([m.value for m in at.markdown])
            ss = at.session_state
            try:
                aberto = (str(ss["teamA"]), str(ss["teamB"]))
            except Exception:  # noqa: BLE001
                aberto = ("", "")
            if aberto != (a, b) or "p_mapa_a" not in cartao:
                linhas.append({**base, "time_a_base": a, "time_b_base": b, "registrado": False,
                               "motivo": "o cartao de odds nao apareceu (aberto: {} x {})".format(*aberto)})
                continue
            extra = {}
            for chave, nome in (("_p_map_used", "p_mapa_interno_a"), ("_ml_team_games_min", "jogos_min")):
                try:
                    extra[nome] = round(float(ss[chave]), 4)
                except Exception:  # noqa: BLE001
                    pass
            linhas.append({**base, "time_a_base": a, "time_b_base": b, "registrado": True, **cartao, **extra,
                           "segundos": round(time.time() - t0, 1)})
        return linhas
    finally:
        os.chdir(cwd)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError, ValueError):
        pass
    ap = argparse.ArgumentParser(description="Grava o preco da tela antes de cada jogo da agenda.")
    ap.add_argument("--horas", type=float, default=12.0, help="janela a frente (padrao 12 h)")
    ap.add_argument("--max", type=int, default=40, help="no maximo N jogos por rodada (padrao 40)")
    args = ap.parse_args()
    linhas = registrar(args.horas, args.max)
    if not linhas:
        print("Nenhum jogo da agenda nas proximas {:g} h.".format(args.horas))
        return 0
    with SAIDA.open("a", encoding="utf-8") as f:
        for l in linhas:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    ok = sum(1 for l in linhas if l.get("registrado"))
    print("{} jogo(s): {} registrados, {} com motivo.".format(len(linhas), ok, len(linhas) - ok))
    for l in linhas:
        if not l.get("registrado"):
            print("  sem preco: {} x {} -- {}".format(l["time_a"], l["time_b"], l["motivo"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
