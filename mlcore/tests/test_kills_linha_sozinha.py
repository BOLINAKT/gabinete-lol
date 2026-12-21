# -*- coding: utf-8 -*-
"""21/12/2026 (ele: "mudei a linha do Naak Nako e continua igual"): mexer SO na linha da Stake ja leva o
cartao do jogador para ela; antes so trocava depois de digitar uma odd."""
import re
import tempfile
import textwrap
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]

APP = textwrap.dedent('''
    import sys
    sys.path.insert(0, {raiz!r})
    import streamlit as st
    import streamlit.components.v1 as comp
    from app_core import kills_cartoes_core as kc
    _h = []
    comp.html = lambda h, **k: _h.append(h)
    pr = {{"ok": True, "total": 28.0, "times": [("Team Vitality", [("top", "Naak Nako", 3.1, 20), ("jng", "Lyncas", 2.9, 20)]),
                                               ("GIANTX", [("top", "Lot", 2.7, 20), ("jng", "ISMA", 2.3, 20)])]}}
    kc.render(st, df_pl=None, time_a="Team Vitality", time_b="GIANTX", p_time_a=0.55, lineup_a=[], lineup_b=[],
              projecao=pr)
    st.session_state["_html"] = _h[-1]
''')


class TestLinhaSozinha(unittest.TestCase):
    def test_mudar_so_a_linha_muda_o_cartao(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as d:
            arq = Path(d) / "app.py"
            arq.write_text(APP.format(raiz=str(RAIZ)), encoding="utf-8")
            at = AppTest.from_file(str(arq), default_timeout=60)
            at.run()
            self.assertFalse(at.exception)

            def linha():
                h = at.session_state["_html"]
                i = h.find("Naak Nako")
                return re.findall(r"(?:Over|Under) ([0-9.]+)", h[i:i + 1500])[:2]
            self.assertEqual(linha(), ["2.5", "2.5"])
            [n for n in at.number_input if n.label == "Linha (mapa)"][0].set_value(3.5).run()
            self.assertEqual(linha(), ["3.5", "3.5"])
            self.assertEqual(at.session_state["kc_manual"]["Naak Nako"], (3.5, 0.0, 0.0))
            [s for s in at.selectbox if s.label == "Jogador"][0].set_value("Lyncas").run()
            self.assertNotIn("Lyncas", at.session_state["kc_manual"])   # o outro jogador nao herda a linha


if __name__ == "__main__":
    unittest.main()
