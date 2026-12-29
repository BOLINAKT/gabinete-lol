# -*- coding: utf-8 -*-
"""Nota por jogador do LoL (tools/nota_jogadores_lol.py + app_core/nota_jogadores_lol_core.py)."""
from __future__ import annotations

import math
import unittest

import pandas as pd

from app_core.nota_jogadores_lol_core import p_com_jogadores
import tools.nota_jogadores_lol as nj

DADOS = {"parametros": {"w_jogador": 0.7, "temperatura": 1.3},
         "times": {"T1": {"forca": 400.0, "liga_de_origem": "LCK"},
                   "Gen.G": {"forca": 500.0, "liga_de_origem": "LCK"},
                   "G2 Esports": {"forca": 420.0, "liga_de_origem": "LEC"},
                   "Maryville University": {"forca": 100.0, "liga_de_origem": "NACL"},
                   "Cloud9": {"forca": 200.0, "liga_de_origem": "LCS"}}}


def _jogo(dia, gid, a, b, y, liga, ea, eb, conta=True, na=None, nb=None):
    return (pd.Timestamp(dia), gid, a, b, y, ea, eb, liga, na or a, nb or b, conta)


class TestMistura(unittest.TestCase):
    def test_liga_nacional_mistura(self):
        r = p_com_jogadores("T1", "Gen.G", 0.55, dados=DADOS)
        self.assertTrue(r["aplicado"])
        pj = 1 / (1 + 10 ** (-(400 - 500) / 400))
        lg = lambda p: math.log(p / (1 - p))
        self.assertAlmostEqual(r["p_final"], 1 / (1 + math.exp(-1.3 * (0.3 * lg(0.55) + 0.7 * lg(pj)))))

    def test_fora_da_liga_nacional_nao_mexe(self):
        self.assertFalse(p_com_jogadores("T1", "G2 Esports", 0.55, dados=DADOS)["aplicado"])
        self.assertFalse(p_com_jogadores("Maryville University", "Cloud9", 0.4, dados=DADOS)["aplicado"])
        self.assertFalse(p_com_jogadores("T1", "Gen.G", 0.55, entre_regioes=True, dados=DADOS)["aplicado"])
        self.assertFalse(p_com_jogadores("T1", "Desconhecido", 0.55, dados=DADOS)["aplicado"])
        self.assertFalse(p_com_jogadores("T1", "Gen.G", float("nan"), dados=DADOS)["aplicado"])


class TestRobo(unittest.TestCase):
    def test_promocao_e_internacional_nao_contam_para_a_liga_de_origem(self):
        el = lambda p: [f"{p}{i}" for i in range(5)]
        jogos = [_jogo("2026-07-01", "g1", "mvl", "x", 1, "NACL", el("m"), el("x")),
                 _jogo("2026-10-05", "g2", "mvl", "c9", 0, "LCS", el("m"), el("c"), conta=False),
                 _jogo("2026-10-06", "g3", "mvl", "c9", 0, "LCS", el("m"), el("c"), conta=False),
                 _jogo("2026-10-07", "g4", "c9", "t1", 0, "WLDs", el("c"), el("t"))]
        out = nj.montar(jogos)["times"]
        self.assertEqual(out["mvl"]["liga_de_origem"], "NACL")
        self.assertIsNone(out["c9"]["liga_de_origem"])        # so promocao e Mundial no exemplo
        self.assertEqual(out["mvl"]["elenco"], 5)

    def test_historico_nunca_partido_nomes_do_mesmo_teamid(self):
        el = lambda p: [f"{p}{i}" for i in range(5)]
        jogos = [_jogo("2026-03-01", "g1", "oe:team:1", "oe:team:2", 1, "LCK", el("a"), el("b"), na="PVISION"),
                 _jogo("2026-07-01", "g2", "oe:team:1", "oe:team:2", 1, "LCK", el("a"), el("b"), na="PARIVISION")]
        out = nj.montar(jogos)["times"]
        self.assertIs(out["PVISION"], out["PARIVISION"])
        self.assertEqual(out["PARIVISION"]["nome_atual"], "PARIVISION")

    def test_quem_ganha_sobe(self):
        el = lambda p: [f"{p}{i}" for i in range(5)]
        out = nj.montar([_jogo("2026-03-01", "g1", "a", "b", 1, "LCK", el("a"), el("b"))])["times"]
        self.assertGreater(out["a"]["forca"], out["b"]["forca"])


if __name__ == "__main__":
    unittest.main()


class TestEscalacaoDaTela(unittest.TestCase):
    """22/12/2026: a forca sai da escalacao da tela (pedido dele: 'mudei o jogador, a odd muda')."""
    D = {"parametros": {"w_jogador": 0.7, "temperatura": 1.3},
         "times": {"T1": {"forca": 400.0, "elo_time": 380.0, "liga_de_origem": "LCK",
                          "ultimo_elenco": ["t1a", "t1b", "t1c", "t1d", "t1e"]},
                   "Gen.G": {"forca": 500.0, "elo_time": 480.0, "liga_de_origem": "LCK"}},
         "jogadores": {"t1a": 400.0, "t1b": 400.0, "t1c": 400.0, "t1d": 400.0, "t1e": 400.0,
                       "zeus": 700.0, "nome:Fraco": 100.0}}

    def test_trocar_dois_jogadores_muda_a_odd(self):
        base = p_com_jogadores("T1", "Gen.G", 0.5, dados=self.D, elenco_a=["t1a", "t1b", "t1c", "t1d", "t1e"])
        dois = p_com_jogadores("T1", "Gen.G", 0.5, dados=self.D, elenco_a=["zeus", "novato", "t1c", "t1d", "t1e"])
        self.assertAlmostEqual(base["forca_a"], 400.0)
        self.assertAlmostEqual(dois["forca_a"], (700.0 + 380.0 + 400 * 3) / 5)
        self.assertGreater(dois["p_final"], base["p_final"])
        self.assertEqual(dois["escalacao_da_tela"], (True, False))

    def test_um_trocado_fica_como_hoje(self):
        # medido 21/12: com 1 jogador novo o ganho foi zero (empate) -> nao mexe
        r = p_com_jogadores("T1", "Gen.G", 0.5, dados=self.D, elenco_a=["zeus", "t1b", "t1c", "t1d", "t1e"])
        self.assertAlmostEqual(r["forca_a"], 400.0)
        self.assertEqual(r["escalacao_da_tela"], (False, False))

    def test_sem_ultimo_elenco_fica_a_do_arquivo(self):
        r = p_com_jogadores("T1", "Gen.G", 0.5, dados=self.D, elenco_b=["zeus", "t1a", "t1b", "t1c", "novato"])
        self.assertAlmostEqual(r["forca_b"], 500.0)

    def test_estreante_entra_com_a_nota_do_time_e_nome_sem_id_casa(self):
        r = p_com_jogadores("T1", "Gen.G", 0.5, dados=self.D, elenco_a=["novato", "t1b", "t1c", "t1d", "Fraco"])
        self.assertAlmostEqual(r["forca_a"], (380.0 + 400 * 3 + 100.0) / 5)

    def test_posicao_vazia_conta_como_desconhecido(self):
        r = p_com_jogadores("T1", "Gen.G", 0.5, dados=self.D, elenco_a=["zeus", "t1b", "t1c", "t1d"])
        self.assertAlmostEqual(r["forca_a"], (700.0 + 400.0 * 3 + 380.0) / 5)

    def test_poucos_achados_fica_a_do_arquivo(self):
        for el in (None, [], ["x", "y", "z", "t1a", "t1b"], ["t1a", "t1b"]):
            r = p_com_jogadores("T1", "Gen.G", 0.5, dados=self.D, elenco_a=el)
            self.assertAlmostEqual(r["forca_a"], 400.0)
        sem_jog = {k: v for k, v in self.D.items() if k != "jogadores"}      # arquivo antigo: como antes
        self.assertAlmostEqual(p_com_jogadores("T1", "Gen.G", 0.5, dados=sem_jog, elenco_a=["zeus"] * 5)["forca_a"], 400.0)

    def test_robo_grava_nota_de_cada_jogador_e_ultimo_elenco(self):
        el = lambda p: [f"{p}{i}" for i in range(5)]
        jogos = [_jogo("2026-03-01", "g1", "t1", "gen", 1, "LCK", el("a"), el("b")),
                 _jogo("2026-03-02", "g2", "t1", "gen", 1, "LCK", el("a"), el("b"))]
        out = nj.montar(jogos)
        self.assertEqual(set(out["jogadores"]), set(el("a")) | set(el("b")))
        self.assertGreater(out["jogadores"]["a0"], out["jogadores"]["b0"])
        self.assertEqual(out["times"]["t1"]["ultimo_elenco"], el("a"))
        # mesma escalacao do arquivo -> mesma forca (a tela nao muda nada quando nada mudou)
        r = p_com_jogadores("t1", "gen", 0.5, dados={**out, "times": {k: {**v, "liga_de_origem": "LCK"} for k, v in out["times"].items()}},
                            elenco_a=el("a"), elenco_b=el("b"))
        self.assertAlmostEqual(r["forca_a"], out["times"]["t1"]["forca"], places=0)
