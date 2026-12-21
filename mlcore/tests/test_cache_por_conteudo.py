# -*- coding: utf-8 -*-
"""21/12/2026: as contas pesadas da Analise de Linha guardavam o resultado por id(tabela); o Streamlit
entrega uma COPIA nova da tabela a cada clique, entao nada era reaproveitado (~9 s por clique no LoL).
Agora a chave e o CONTEUDO: copia igual reaproveita; tabela diferente recalcula (nunca resultado velho)."""
import unittest

import pandas as pd

from app_core import cruzamento_estatistica_core as ce
from app_core import sinais_linha_core as sl


def _tg(n=40):
    rows = []
    for i in range(n):
        for t, o in (("A", "B"), ("B", "A")):
            rows.append({"gameid": f"g{i}", "date": f"2026-03-{1 + i % 28:02d} {i % 24:02d}:00", "league": "LCK",
                         "split": "Spring", "team": t, "opponent": o, "kills_for": 10 + (i * 7 + len(t)) % 9,
                         "kills_against": 12 + (i * 5) % 7, "game_time_min": 30 + i % 6})
    return pd.DataFrame(rows)


class TestImpressao(unittest.TestCase):
    def test_copia_igual_mesma_impressao_e_mudanca_muda(self):
        d = _tg()
        self.assertEqual(ce.impressao_dos_dados(d), ce.impressao_dos_dados(d.copy()))
        d2 = d.copy()
        d2.loc[3, "kills_for"] = 99
        self.assertNotEqual(ce.impressao_dos_dados(d), ce.impressao_dos_dados(d2))
        self.assertNotEqual(ce.impressao_dos_dados(d), ce.impressao_dos_dados(d.iloc[:-2]))

    def test_com_tendencia_reaproveita_copia_e_nao_serve_resultado_velho(self):
        d = _tg()
        for met in ("time", "kills"):
            r1 = sl.com_tendencia(d, met)
            r2 = sl.com_tendencia(d.copy(), met)
            pd.testing.assert_frame_equal(r1, r2)
            d2 = d.copy()
            d2["kills_for"] = d2["kills_for"] + 3
            d2["game_time_min"] = d2["game_time_min"] + 3
            r3 = sl.com_tendencia(d2, met)
            self.assertIsNot(r3, r1)

    def test_tendencia_do_tempo_igual_ao_calculo_do_zero(self):
        d = _tg()
        sl._CACHE_TIME.clear()
        fresco = sl._com_tend_time(d)
        de_novo = sl._com_tend_time(d.copy())          # vem da memoria
        pd.testing.assert_frame_equal(fresco, de_novo)
        d2 = d.copy()
        d2["kills_against"] = d2["kills_against"] * 2
        self.assertFalse(sl._com_tend_time(d2)["t_ced"].equals(fresco["t_ced"]) and
                         sl._com_tend_time(d2)["t_sal"].equals(fresco["t_sal"]))


if __name__ == "__main__":
    unittest.main()


class TestEscalacaoPorConteudo(unittest.TestCase):
    def test_copia_da_tabela_reaproveita_e_tabela_nova_recalcula(self):
        from app_core import lineup_runtime_core as lr
        pos = ["top", "jng", "mid", "bot", "sup"]
        rows = []
        for i in range(30):
            for t in ("A", "B"):
                for p in pos:
                    rows.append({"gameid": f"g{i}", "team": t, "player": f"{t}_{p}{'2' if i > 25 and p == 'mid' else ''}",
                                 "pos": p, "date": f"2026-03-{1 + i % 28:02d}"})
        d = pd.DataFrame(rows)
        norm = lambda x: str(x)
        lr._CACHE_OPCOES.update({"quadro": None, "norm": None, "resultados": {}})
        r1 = lr.build_lineup_name_choices(df_pr=d, team_ui="A", pos_canon=pos, norm_pos_fn=norm)
        self.assertEqual(len(lr._CACHE_OPCOES["resultados"]), 1)
        r2 = lr.build_lineup_name_choices(df_pr=d.copy(), team_ui="A", pos_canon=pos, norm_pos_fn=norm)
        self.assertEqual(r1, r2)
        self.assertEqual(len(lr._CACHE_OPCOES["resultados"]), 1)      # reaproveitou, nao limpou
        d2 = d[d["player"] != "A_mid2"]                                 # tabela diferente
        r3 = lr.build_lineup_name_choices(df_pr=d2, team_ui="A", pos_canon=pos, norm_pos_fn=norm)
        self.assertEqual(r3[0]["mid"], ["A_mid"])
        self.assertEqual(r1[0]["mid"], ["A_mid", "A_mid2"])
        self.assertEqual(r3, lr._build_lineup_name_choices_sem_cache(df_pr=d2, team_ui="A", pos_canon=pos,
                                                                       norm_pos_fn=norm))
