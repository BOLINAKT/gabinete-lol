# -*- coding: utf-8 -*-
"""tools/calibracao_da_tela.py (20/12/2026): o % da tela contra o resultado. Partes puras."""
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import calibracao_da_tela as C  # noqa: E402


def _t(h):
    return datetime(2026, 12, 20, h, 0, tzinfo=timezone.utc)


class TestCalibracaoDaTela(unittest.TestCase):
    def test_fechamento_usa_a_ultima_leitura_antes_do_inicio(self):
        base = {"registrado": True, "time_a_base": "A", "time_b_base": "B", "inicio_utc": "2026-12-20T15:00:00Z"}
        ls = [dict(base, lido_em="2026-12-20T09:00:00Z", p_mapa_a=0.6),
              dict(base, lido_em="2026-12-20T12:00:00Z", p_mapa_a=0.7),
              dict(base, lido_em="2026-12-20T15:30:00Z", p_mapa_a=0.9),   # depois do inicio: fora
              dict(base, lido_em="2026-12-20T13:00:00Z", registrado=False)]
        f = C.fechamento(ls)
        self.assertEqual([l["p_mapa_a"] for l in f], [0.7])

    def test_resultado_mapa1_e_serie(self):
        j = [(_t(16), "B", 0), (_t(15), "A", 0), (_t(17), "A", 0)]
        self.assertEqual(C.resultado(j, "A", 3), {"mapa1": 1, "serie": 1})
        self.assertEqual(C.resultado(j[:2], "A", 3), {"mapa1": 1, "serie": None})   # 1x1: serie aberta
        self.assertEqual(C.resultado([(_t(15), "B", 0)], "A", 1), {"mapa1": 0, "serie": None})
        self.assertEqual(C.resultado([], "A", 3), {"mapa1": None, "serie": None})

    def test_jogo_sem_resultado_nao_some(self):
        l = {"registrado": True, "time_a_base": "A", "time_b_base": "B", "inicio_utc": "2026-12-20T15:00:00Z",
             "lido_em": "2026-12-20T12:00:00Z", "p_mapa_a": 0.6, "p_md3_a": 0.65, "bo": 3}
        r = C.relatorio([l], {})
        self.assertEqual((len(r["mapa"]), len(r["sem_resultado"])), (0, 1))
        res = {frozenset(("A", "B")): [(_t(15), "A", 0), (_t(16), "A", 0)]}
        r = C.relatorio([l], res)
        self.assertEqual((r["mapa"], r["serie"]), ([(0.6, 1)], [(0.65, 1)]))


if __name__ == "__main__":
    unittest.main()
