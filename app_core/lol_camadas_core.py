# -*- coding: utf-8 -*-
"""Camadas do LoL desligadas por medicao (so LoL; o pipeline e compartilhado com o Dota).

20/12/2026, regra dele ("melhorou fica, empatou mantem, piorou tira"), nota honesta de 3447 jogos (jul-nov):
  - hybrid_momentum_blend: tirar MELHORA -0,0051 IC95 [-0,0084; -0,0016] com a forma recente por cima;
    -0,0043 [-0,0076; -0,0007] sem ela; melhor em 4 de 5 meses e empate no outro.
O app (plays_app.py) e a bancada (tools/cadeia_servida.py) chamam a MESMA funcao, para a medicao seguir
o que o app serve.
"""
from __future__ import annotations

from typing import Any, MutableMapping

MARCA = "_camadas_medidas_20dez"


def desligar_camadas_medidas(ss: MutableMapping[str, Any]) -> None:
    """Uma vez por sessao: desliga o que a medicao reprovou (a caixa ainda religa na sessao)."""
    if ss.get(MARCA):
        return
    ss["ml_hybrid_blend_enabled"] = False
    if "ctl_ml_hybrid_blend_enabled" in ss:
        ss["ctl_ml_hybrid_blend_enabled"] = False
    ss[MARCA] = True
