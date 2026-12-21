# -*- coding: utf-8 -*-
"""20/12/2026: a nota por liga DA TELA vem de jogos que o modelo nunca viu (replay honesto)."""
import unittest
from pathlib import Path

from tools.nota_por_liga import linhas_honestas

RAIZ = Path(__file__).resolve().parents[2]


class TestNotaPorLigaHonesta(unittest.TestCase):
    def test_junta_a_liga_e_conta_o_que_ficou_fora(self):
        hon = {"por_jogo": [["g1", 0.7, 1], ["g2", 0.4, 0], ["sumiu", 0.5, 1]]}
        linhas, fora = linhas_honestas(hon, {"g1": "LCK", "g2": "LPL"})
        self.assertEqual([(l["league"], l["p"], l["y"]) for l in linhas], [("LCK", 0.7, 1), ("LPL", 0.4, 0)])
        self.assertEqual(fora, 1)

    def test_so_o_robo_das_reguas_escreve_o_arquivo_da_tela(self):
        wf = RAIZ / ".github" / "workflows"
        reguas = (wf / "reguas_pinnacle.yml").read_text(encoding="utf-8")
        semanal = (wf / "nota_semanal.yml").read_text(encoding="utf-8")
        self.assertIn("nota_por_liga.py --de-honesta", reguas)
        self.assertIn("evidence/nota_por_liga.json", reguas)
        self.assertIn("--out evidence/nota_por_liga_no_treino.json", semanal)
        self.assertNotIn("evidence/nota_por_liga.json evidence/", semanal)


if __name__ == "__main__":
    unittest.main()
