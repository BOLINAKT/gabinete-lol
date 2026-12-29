# -*- coding: utf-8 -*-
"""Linha absurda na aba Jogadores (99999999) nao trava a conta; linhas normais dao o mesmo numero."""
import math
import time
import unittest

from app_core import player_props_confronto_core as p


def _antiga(lam, linha, r=p.TAMANHO_NB):
    lam = max(1e-6, float(lam))
    k_max = int(math.floor(float(linha)))
    if k_max < 0:
        return 1.0
    q = r / (r + lam)
    termo = q ** r
    acc = termo
    for k in range(1, k_max + 1):
        termo *= (k - 1 + r) / k * (1 - q)
        acc += termo
    return float(min(1.0, max(0.0, 1.0 - acc)))


class TestLinhaAbsurda(unittest.TestCase):
    def test_nao_trava(self):
        t = time.time()
        self.assertLess(p.prob_mais(5.0, 1e9), 1e-12)
        self.assertLess(time.time() - t, 1.0)

    def test_linha_normal_igual(self):
        for lam in (0.3, 0.8, 3.2, 7.5, 14.0, 30.0):
            for L in (-1, 0.5, 2.5, 5.5, 9.5, 20.5, 60.5):
                self.assertAlmostEqual(p.prob_mais(lam, L), _antiga(lam, L), places=14)


if __name__ == "__main__":
    unittest.main()
