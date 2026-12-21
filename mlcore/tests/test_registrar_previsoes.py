# -*- coding: utf-8 -*-
"""tools/registrar_previsoes.py (20/12/2026): grava o % da TELA antes de cada jogo. Aqui, as partes puras.
O caminho inteiro (app sem tela -> cartao) foi conferido no Dota: o numero gravado bate com uma analise
do zero do mesmo jogo (58,4% / 62,5% / 65,5%)."""
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import registrar_previsoes as R  # noqa: E402

CARTAO = ('<div>Time 1 TL Team Liquid Mapa &nbsp; <b>1.50</b> (66.9%) entra ≥1.57 MD3 &nbsp; 1.35 (74.3%) '
          'MD5 &nbsp; 1.26 (79.3%) VS Time 2 Mapa &nbsp; 3.02 (33.1%) MD3 &nbsp; 3.90 (25.7%) '
          'MD5 &nbsp; 4.83 (20.7%)</div>')


class TestRegistrarPrevisoes(unittest.TestCase):
    def test_le_o_time_1_do_cartao(self):
        c = R.ler_cartao(["outra coisa 12%", CARTAO])
        self.assertEqual(c, {"p_mapa_a": 0.669, "p_md3_a": 0.743, "p_md5_a": 0.793})

    def test_cartao_ausente_nao_inventa_numero(self):
        self.assertEqual(R.ler_cartao(["Escolha os times e clique Analisar Confronto."]), {})

    def test_janela_da_agenda(self):
        agora = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
        ag = {"jogos": [
            {"teamA_raw": "A", "teamB_raw": "B", "inicio_utc": "2026-12-20T15:00:00Z", "bo": 3},
            {"teamA_raw": "C", "teamB_raw": "D", "inicio_utc": "2026-12-20T11:00:00Z"},   # ja comecou
            {"teamA_raw": "E", "teamB_raw": "F", "inicio_utc": "2026-12-21T13:00:00Z"},   # fora da janela
            {"teamA_raw": "G", "teamB_raw": "", "inicio_utc": "2026-12-20T13:00:00Z"},    # sem time
            {"teamA_raw": "H", "teamB_raw": "I", "inicio_utc": "2026-12-20 13:00:00+00"},  # formato do Dota
        ]}
        js = R.jogos_a_registrar(ag, agora, 12)
        self.assertEqual([(j["time_a"], j["inicio_utc"]) for j in js],
                         [("H", "2026-12-20T13:00:00Z"), ("A", "2026-12-20T15:00:00Z")])

    def test_bo_invalido_vira_1(self):
        self.assertEqual([R._bo(x) for x in (3, "5", None, 2, "x")], [3, 5, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
