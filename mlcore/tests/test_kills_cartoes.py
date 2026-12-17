# -*- coding: utf-8 -*-
"""Cartoes de kills no fim do confronto (11/12/2026): contas coerentes e a linha da Stake no cartao."""
import unittest

import pandas as pd

from app_core import kills_cartoes_core as kc


def _df():
    linhas = []
    for g in range(12):
        for tm, adv, base in (("A", "B", 18), ("B", "A", 12)):
            for i, (pos, pl) in enumerate((("top", f"{tm}top"), ("jng", f"{tm}jng"), ("mid", f"{tm}mid"),
                                            ("bot", f"{tm}bot"), ("sup", f"{tm}sup"))):
                k = [3, 3, 5, 6, 1][i] * base // 18
                linhas.append({"gameid": f"g{g}", "date": f"2026-11-{g + 1:02d}", "team": tm, "player": pl, "pos": pos,
                               "kills": k, "deaths": 2, "assists": 5, "teamkills": base, "teamdeaths": 30 - base})
    return pd.DataFrame(linhas)


class TestKillsCartoes(unittest.TestCase):
    def test_pmf_e_lados_somam_1(self):
        self.assertAlmostEqual(sum(kc.nb_pmf(4.2)), 1.0, places=6)
        po, pd_, pu = kc.lados(4.2, 3.5)
        self.assertEqual(pd_, 0.0)
        self.assertAlmostEqual(po + pu, 1.0, places=6)
        po, pd_, pu = kc.lados(4.2, 4)
        self.assertGreater(pd_, 0)
        self.assertAlmostEqual(po + pd_ + pu, 1.0, places=6)

    def test_linha_justa_perto_de_50(self):
        L = kc.linha_justa(4.2)
        self.assertLess(abs(kc.lados(4.2, L)[0] - 0.5), 0.15)

    def test_cartao_lado_que_entra_e_stake(self):
        c = kc.cartao("x", "mid", 5.0, (2.5, 1.40, 2.8))
        self.assertEqual((c["linha"], c["origem"], c["entra"]), (2.5, "Stake", "Over"))
        self.assertEqual(c["lados"]["Over"]["casa"][:2], ("Stake", 1.40))
        self.assertIn("Stake", kc.html_cartoes([("T", [c])]))
        c2 = kc.cartao("x", "mid", 5.0)
        self.assertEqual(c2["origem"], "modelo")
        self.assertIsNone(c2["lados"]["Over"]["casa"])

    def test_duelo_simetrico(self):
        a, e, b = kc.duelo(4.0, 4.0)
        self.assertAlmostEqual(a, b, places=6)
        self.assertAlmostEqual(a + e + b, 1.0, places=6)
        a, e, b = kc.duelo(6.0, 2.0)
        self.assertGreater(a, b)
        self.assertIn("mata mais", kc.html_duelo("p", "q", a, e, b))

    def test_projecoes_pelo_motor_da_aba_players(self):
        df = _df()
        la = [("mid", "Amid"), ("sup", "Asup")]
        lb = [("mid", "Bmid")]
        r = kc.projecoes(df, "A", "B", 0.65, la, lb)
        self.assertTrue(r["ok"])
        (ta, ja), (tb, jb) = r["times"]
        lam = {pl: x for _, pl, x, _ in ja + jb}
        self.assertGreater(lam["Amid"], lam["Asup"])          # o mid mata mais que o suporte
        self.assertGreater(lam["Amid"], lam["Bmid"])          # e o favorito mata mais
        self.assertFalse(kc.projecoes(df, "A", "B", None, la, lb)["ok"])
        self.assertFalse(kc.projecoes(df.drop(columns=["teamkills"]), "A", "B", 0.6, la, lb)["ok"])


if __name__ == "__main__":
    unittest.main()
