# -*- coding: utf-8 -*-
"""Confronto novo: o cartao de Confianca/Score da Visao Geral ja sai certo na PRIMEIRA tela (22/12/2026).

Antes ele era montado antes do modelo rodar e lia o estado recem-apagado: T1 x Gen.G abria "B 65/100" e
virava "A 88/100" no primeiro clique. Arquivo identico no LoL e no Dota."""
import os
import unittest
from pathlib import Path

from app_core.streamlit_apptest_core import new_apptest_for_file, quiet_streamlit_bare_mode_warnings, run_apptest_quiet

_ENTRADA = "gabinete_dota_app.py" if (Path(__file__).resolve().parents[2] / "dota_paths.py").exists() else "plays_app.py"


def _cartao(at):
    out = []
    for t in at.tabs:
        if t.label != "Visão Geral":
            continue

        def w(x):
            if type(x).__name__ in ("Metric", "Caption"):
                out.append((type(x).__name__, getattr(x, "label", ""), str(x.value)))
            ch = getattr(x, "children", None)
            if isinstance(ch, dict):
                for c in ch.values():
                    w(c)
        w(t)
        break
    return out


class TestVisaoPrimeiraTela(unittest.TestCase):
    def test_cartao_nao_muda_no_clique_seguinte(self):
        quiet_streamlit_bare_mode_warnings()
        antes = os.environ.get("GABINETE_VIEWER")
        os.environ["GABINETE_VIEWER"] = "1"   # a tela do site (a mesma que ele usa)
        self.addCleanup(lambda: os.environ.pop("GABINETE_VIEWER", None) if antes is None
                        else os.environ.__setitem__("GABINETE_VIEWER", antes))
        try:
            import app_core.gaveta_jogos_core as G
        except Exception:
            self.skipTest("sem gaveta de jogos")
        at = new_apptest_for_file(_ENTRADA)
        run_apptest_quiet(at, 600)
        times = {str(o) for s in at.selectbox if s.key in ("teamA", "teamB") for o in s.options}
        par = next((p for p in (("T1", "Gen.G"), ("Team Spirit", "PVISION"), ("Team Liquid", "Tundra Esports"))
                    if set(p) <= times), None)
        if par is None:
            self.skipTest("base sem os times do teste")
        G.abrir_confronto(at.session_state, par[0], par[1], 3)
        run_apptest_quiet(at, 600)
        primeira = _cartao(at)
        avisos = [w.value for w in at.warning if "default value" in str(w.value)]
        self.assertEqual(avisos, [], "aviso amarelo do Streamlit na tela")
        run_apptest_quiet(at, 600)
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertTrue(primeira, "Visao Geral sem cartao")
        self.assertEqual(primeira, _cartao(at))


if __name__ == "__main__":
    unittest.main()
