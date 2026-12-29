# -*- coding: utf-8 -*-
"""O filtro de niveis do ranking so existe quando ha niveis (21/12/2026: no Dota ele esvaziava a aba)."""
import unittest

import pandas as pd

from app_core.rankings_tab_core import tem_niveis


class TestNiveis(unittest.TestCase):
    def test_um_nivel_so_nao_filtra(self):
        self.assertFalse(tem_niveis(pd.DataFrame({"team": ["A", "B"], "tier": ["MINOR", "MINOR"]})))
        self.assertFalse(tem_niveis(pd.DataFrame({"team": ["A"]})))

    def test_varios_niveis_filtra(self):
        self.assertTrue(tem_niveis(pd.DataFrame({"team": ["A", "B"], "tier": ["T1", "ERL"]})))


if __name__ == "__main__":
    unittest.main()
