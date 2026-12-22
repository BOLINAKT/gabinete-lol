# -*- coding: utf-8 -*-
"""Trava da subida de liga (22/12/2026): Vitality x GiantX foi a 10,8% porque o Elo da LFL/EM entrou
cru na LEC. Quem sobe de liga de base para a principal entra limitado a faixa p10-p90 da liga nova;
troca lateral (CBLOL -> LEC) nao e limitada (medido: limitar lateral piora); a tela avisa."""
import unittest
from app_core import nota_jogadores_lol_core as N
import tools.nota_jogadores_lol as R

D = {"parametros": {"w_jogador": 0.7, "temperatura": 1.3},
     "jogadores": {"h": 752.5, "p": 757.8, "t": 624.7, "f": 575.1, "m": 261.1,
                   "a1": 60.0, "a2": -34.0, "a3": 200.0, "a4": 224.0, "a5": 273.0, "v1": 1.0},
     "trava_subida": {"ligas_principais": ["LEC", "CBLOL", "LCK"], "faixa_por_liga": {"LEC": [-43.9, 364.3]},
                      "liga_do_jogador": {"h": "LFL", "p": "EM", "t": "LFL", "f": "CBLOL", "m": "LEC",
                                          "a1": "LEC", "a2": "LEC", "a3": "LEC", "a4": "LEC", "a5": "LEC"},
                      "jogos_na_liga": {"m": 40, "a1": 40, "a2": 40, "a3": 40, "a4": 40, "a5": 40}},
     "times": {"GX": {"forca": 200.0, "elo_time": 150.0, "liga_de_origem": "LEC", "ultimo_elenco": ["x1", "x2", "x3", "x4", "m"]},
               "VIT": {"forca": 150.0, "elo_time": 150.0, "liga_de_origem": "LEC", "ultimo_elenco": ["a1", "a2", "a3", "a4", "a5"]}}}


class TestTrava(unittest.TestCase):
    def test_subida_limitada_e_lateral_nao(self):
        av = []
        f = N.forca_do_elenco(D, D["times"]["GX"], ["m", "t", "f", "h", "p"], av)
        # h, p, t (LFL/EM) limitados a 364.3; f (CBLOL, liga principal) fica 575.1
        self.assertAlmostEqual(f, (261.1 + 364.3 + 575.1 + 364.3 + 364.3) / 5, places=1)
        self.assertEqual({x["jogador"] for x in av}, {"t", "f", "h", "p"})
        self.assertEqual({x["jogador"] for x in av if x["nota_usada"] != x["nota"]}, {"t", "h", "p"})

    def test_aviso_na_tela(self):
        info = N.p_com_jogadores("GX", "VIT", 0.5, dados=D, elenco_a=["m", "t", "f", "h", "p"])
        self.assertTrue(info["aplicado"])
        txt = N.aviso_chegados(info, "GiantX", "Team Vitality")
        self.assertIn("GiantX: 4 jogador(es) recem-chegado(s)", txt)
        self.assertIn("3 com a nota limitada", txt)
        self.assertGreater(info["p_jogador"], 0.2)   # antes da trava: ~9%

    def test_elenco_da_casa_nao_muda_nada(self):
        av = []
        self.assertIsNone(N.forca_do_elenco(D, D["times"]["VIT"], ["a1", "a2", "a3", "a4", "a5"], av))
        self.assertEqual(av, [])

    def test_sem_bloco_da_trava_arquivo_antigo_segue_igual(self):
        d = dict(D); d.pop("trava_subida")
        f = N.forca_do_elenco(d, d["times"]["GX"], ["m", "t", "f", "h", "p"], [])
        self.assertAlmostEqual(f, (261.1 + 624.7 + 575.1 + 752.5 + 757.8) / 5, places=1)

    def test_robo_faixa(self):
        self.assertIsNone(R.faixa(range(10)))
        lo, hi = R.faixa(range(101))
        self.assertEqual((lo, hi), (10, 90))


if __name__ == "__main__":
    unittest.main()
