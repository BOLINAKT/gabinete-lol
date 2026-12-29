# -*- coding: utf-8 -*-
"""Virada 2026->2027 (22/12/2026): time sem jogo na temporada nova parte do elenco ANUNCIADO."""
import unittest

import pandas as pd

from app_core.elencos_anunciados_core import dados, elenco_anunciado
from app_core.lineup_runtime_core import autofill_lineup_state

_P = ("Top", "Jungle", "Mid", "Bot", "Support")
D = {"temporada": 2027, "vale_ate": "2027-01-01", "fonte": "teste",
     "ligas": {"LCK": {"T1": {p: {"nome": f"n{p}", "id": f"id{p}"} for p in _P}}}}


def _df(data):
    return pd.DataFrame({"team": ["T1"], "date": [data]})


class TestElencoAnunciado(unittest.TestCase):
    def test_antes_da_temporada_usa_o_anunciado(self):
        an = elenco_anunciado("T1", _df("2026-11-09"), D)
        self.assertEqual(an["ml"]["Top"], "idTop")
        self.assertEqual(an["nome"]["ADC"], "nBot")

    def test_depois_do_primeiro_jogo_manda_a_base(self):
        self.assertIsNone(elenco_anunciado("T1", _df("2027-01-15"), D))

    def test_base_sem_o_time_fica_o_ultimo_jogo(self):
        self.assertIsNone(elenco_anunciado("T1", pd.DataFrame({"x": [1]}), D))
        self.assertIsNone(elenco_anunciado("T1", None, D))

    def test_time_fora_do_arquivo_ou_incompleto(self):
        self.assertIsNone(elenco_anunciado("Gen.G", _df("2026-11-09"), D))
        meio = {**D, "ligas": {"LCK": {"T1": {"Top": {"nome": "a", "id": "b"}}}}}
        self.assertIsNone(elenco_anunciado("T1", _df("2026-11-09"), meio))
        self.assertIsNone(elenco_anunciado("T1", _df("2026-11-09"), {}))

    def test_arquivo_do_repo_tem_50_titulares_com_id(self):
        d = dados()
        if not d:
            self.skipTest("sem elencos_anunciados_lol.json")
        for liga, times in d["ligas"].items():
            for t, el in times.items():
                self.assertEqual(set(el), set(_P), t)
                self.assertTrue(all(str(v["id"]).startswith("oe:player:") for v in el.values()), t)


class TestAutofillUsaAnunciado(unittest.TestCase):
    def test_autofill_poe_o_anunciado_e_marca_na_tela(self):
        import app_core.elencos_anunciados_core as E
        orig = E.dados
        E.dados = lambda caminho=None: D
        self.addCleanup(lambda: setattr(E, "dados", orig))
        ss = {}
        df = pd.DataFrame({"team": ["T1", "Gen.G"], "date": ["2026-11-09", "2026-11-09"]})
        ok = autofill_lineup_state(
            session_state=ss, lineup_key="k", do_auto=False, df_pr=df, team_a="T1", team_b="Gen.G",
            filters={}, league_fixed_value=None, pos_canon=["Top", "Jungle", "Mid", "ADC", "Support"],
            pos_canon_ml=list(_P), safe_key_fn=lambda s: s,
            latest_lineup_for_team_fn=lambda *a, **k: {"Top": "velho"},
            save_lineup_for_matchup_fn=lambda k: None)
        self.assertTrue(ok)
        self.assertEqual(ss["lineup_ml_A_Top"], "idTop")
        self.assertEqual(ss["lineup_A_ADC"], "nBot")
        self.assertEqual(ss["lineup_ml_B_Top"], "velho")         # Gen.G fora do arquivo: ultimo jogo
        self.assertEqual(list(ss["_elenco_anunciado"]["times"]), ["T1"])
