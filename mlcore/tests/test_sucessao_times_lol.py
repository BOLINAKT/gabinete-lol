# -*- coding: utf-8 -*-
"""SUCESSAO DE TIMES NO LOL (20/12/2026): nome novo com o mesmo elenco herda o historico (tools/sucessao_times_lol)."""
import csv
import io
import tempfile
import unittest
from pathlib import Path

from tools.sucessao_times_lol import (achar_sucessoes, jogos_por_time, novo_nome, reescrever_csv, regras_de)


def _linhas(time, datas, jogadores, liga="LCK"):
    out = []
    for i, d in enumerate(datas):
        for j in jogadores:
            out.append({"gameid": f"{time}_{i}", "date": f"{d} 10:00:00", "league": liga, "position": "top",
                        "playerid": f"oe:player:{j}xx", "playername": j, "teamname": time})
    return out


J5 = ["a", "b", "c", "d", "e"]


class TestAchar(unittest.TestCase):
    def test_cinco_de_cinco_e_sucessao(self):
        lin = _linhas("DRX", ["2025-11-01", "2025-11-08", "2025-12-08"], J5) + \
              _linhas("Kiwoom DRX", ["2026-01-15", "2026-01-18"], J5)
        suc, sus = achar_sucessoes(jogos_por_time(lin))
        self.assertEqual([(s["antigo"], s["novo"], s["ate"]) for s in suc], [("DRX", "Kiwoom DRX", "2025-12-08")])
        self.assertEqual(sus, [])

    def test_tres_de_cinco_so_aviso(self):
        lin = _linhas("Rogue", ["2025-05-01"], J5) + _linhas("Navi", ["2025-08-01"], ["a", "b", "c", "x", "y"])
        suc, sus = achar_sucessoes(jogos_por_time(lin))
        self.assertEqual(suc, [])
        self.assertEqual([(s["antigo"], s["comuns"]) for s in sus], [("Rogue", 3)])

    def test_jogaram_ao_mesmo_tempo_nao_e_o_mesmo(self):
        lin = _linhas("A", ["2025-05-01", "2025-06-10"], J5) + _linhas("B", ["2025-06-01"], J5)
        suc, _ = achar_sucessoes(jogos_por_time(lin))
        self.assertEqual(suc, [])

    def test_conhecida_nao_repete(self):
        lin = _linhas("DRX", ["2025-12-08"], J5) + _linhas("Kiwoom DRX", ["2026-01-15"], J5)
        suc, _ = achar_sucessoes(jogos_por_time(lin), conhecidas={"DRX"})
        self.assertEqual(suc, [])


class TestRegras(unittest.TestCase):
    def test_cadeia_e_nome_reaproveitado(self):
        regras = regras_de([{"antigo": "7AM", "novo": "One Way", "ate": "2024-01-30"},
                            {"antigo": "One Way", "novo": "Genk", "ate": "2024-02-08"}])
        self.assertEqual(novo_nome("7AM", "2024-01-10 10:00", regras), "Genk")
        self.assertEqual(novo_nome("One Way", "2024-02-01", regras), "Genk")
        self.assertEqual(novo_nome("7AM", "2025-03-01", regras), "7AM")   # outro time com o nome velho depois

    def test_reescreve_so_a_coluna_do_time(self):
        txt = ("gameid,date,teamname,kills\r\n"
               "G1,2025-12-08 10:00:00,DRX,\"1,5\"\r\n"
               "G2,2026-03-01 10:00:00,DRX,3\r\n"
               "G3,2026-01-15 10:00:00,Kiwoom DRX,7\r\n")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_bytes(txt.encode("utf-8"))
            n = reescrever_csv(p, regras_de([{"antigo": "DRX", "novo": "Kiwoom DRX", "ate": "2025-12-08"}]))
            novo = p.read_bytes().decode("utf-8")
        self.assertEqual(n, 1)
        self.assertEqual(novo, txt.replace("G1,2025-12-08 10:00:00,DRX", "G1,2025-12-08 10:00:00,Kiwoom DRX"))

    def test_sem_regra_nao_toca_no_arquivo(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_bytes(b"gameid,date,teamname\nG1,2025-01-01,A\n")
            self.assertEqual(reescrever_csv(p, regras_de([{"antigo": "Z", "novo": "Y", "ate": "2025-12-31"}])), 0)
            self.assertEqual(p.read_bytes(), b"gameid,date,teamname\nG1,2025-01-01,A\n")


if __name__ == "__main__":
    unittest.main()
