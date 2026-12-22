# -*- coding: utf-8 -*-
"""Planilhar pelo Resumo (22/12/2026): a pick do Resumo vira a linha certa da planilha dele."""
import unittest

from app_core import planilhar_core as P


def _r(metric, lado, linha="-", line=0.0):
    return {"_metric": metric, "Lado": lado, "Linha": linha, "_line": line, "Mercado": "x"}


class TestMercadoDoResumo(unittest.TestCase):
    def m(self, row, dota=False):
        return P.mercado_do_resumo(row, time_a="T1", time_b="Gen.G", dota=dota)

    def test_vencedor(self):
        self.assertEqual(self.m(_r("00_ml_A", "T1")), ("ML", "", "T1"))
        self.assertEqual(self.m(_r("00_ml_B", "Gen.G")), ("ML", "", "Gen.G"))

    def test_totais(self):
        self.assertEqual(self.m(_r("kills", "Acima", "27.5", 27.5)), ("Over Kill", 27.5, ""))
        self.assertEqual(self.m(_r("towers", "Abaixo", "11.5", 11.5)), ("Under Torre", 11.5, ""))
        self.assertEqual(self.m(_r("dragons", "Acima", "4.5", 4.5)), ("Over Dragão", 4.5, ""))
        self.assertEqual(self.m(_r("time", "Abaixo", "32:30", 32.5)), ("Under Tempo", "32:30", ""))

    def test_dota_nomes(self):
        self.assertEqual(self.m(_r("barons", "Acima", "1.5", 1.5), dota=True), ("Over Roshan", 1.5, ""))
        self.assertEqual(self.m(_r("inhibitors", "Abaixo", "6.5", 6.5), dota=True), ("Under Barracas", 6.5, ""))
        self.assertEqual(self.m(_r("barons", "Acima", "1.5", 1.5)), ("Over Baron", 1.5, ""))

    def test_combinada(self):
        self.assertEqual(self.m(_r("zz_mltot_B_kills", "ML & Acima", "26.5", 26.5)), ("ML - Over Kill", 26.5, "Gen.G"))
        self.assertEqual(self.m(_r("zz_mltot_A_time", "ML & Abaixo", "31:00", 31.0)), ("ML - Under Tempo", "31:00", "T1"))

    def test_desconhecido(self):
        self.assertEqual(self.m(_r("algo_novo", "Acima")), ("", "", ""))


class TestLinhaDoResumo(unittest.TestCase):
    def test_linha_completa(self):
        l = P.linha_do_resumo(_r("kills", "Acima", "27.5", 27.5), esporte="LOL", liga="LCK", time_a="T1",
                              time_b="Gen.G", mapa="Mapa 2", data="2027-01-20", odd=1.83, casa=" Stake ")
        self.assertEqual(l["A"], "2027-01-20")
        self.assertEqual((l["B"], l["C"], l["D"], l["E"], l["F"]), ("LOL", "LCK", "T1", "Gen.G", "Mapa 2"))
        self.assertEqual((l["H"], l["I"], l["J"], l["O"], l["T"], l["Z"]), ("Over Kill", 27.5, "", "Pré", 1.83, "Stake"))
        # mesmas colunas que o envio das Melhores Apostas
        self.assertEqual(set(l), set(P.linha_da_planilha({"casa": "a", "fora": "b"}, esporte="LOL")))

    def test_mapa_invalido_vira_serie_e_odd_vazia(self):
        l = P.linha_do_resumo(_r("00_ml_A", "T1"), esporte="DOTA2", liga="", time_a="A", time_b="B",
                              mapa="xx", data="2027-01-20", odd=None, casa="")
        self.assertEqual((l["F"], l["T"], l["H"], l["J"]), ("Serie", "", "ML", "A"))



class TestDataDoJogoDaLista(unittest.TestCase):
    def test_clique_na_lista_guarda_a_data(self):
        from datetime import datetime
        from app_core import gaveta_jogos_core as G
        ss = {}
        g = {"id": "x", "casa": "Team Vitality", "fora": "GIANTX", "bo": 3, "quando": datetime(2027, 1, 15, 13, 0)}
        G.abrir_jogo_da_lista(ss, g, "Team Vitality", "GiantX", ["Team Vitality", "GiantX"])
        self.assertEqual(ss["_jogo_da_lista"], {"times": ["GiantX", "Team Vitality"], "data": "2027-01-15"})


if __name__ == "__main__":
    unittest.main()
