# -*- coding: utf-8 -*-
"""VIRADA DO ANO (08/12/2026): o ano novo entra sem quebrar nada. Identico no LoL e no Dota."""
import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from app_core.virada_ano_core import (ano_do_nome, ano_dos_dados, csv_atual, csvs_recentes, nome_do_ano,
                                      virar)
from app_core.viewer_mode_core import validate_csv_upload

LOL = "{ano}_LoL_esports_match_data_from_OraclesElixir.csv"


def _csv(p: Path, ano: int, n: int, ano_temporada=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({
        "gameid": [f"G{ano}_{i}" for i in range(n)],
        "date": [f"{ano}-01-{1 + i % 28:02d} 10:00:00" for i in range(n)],
        "year": [ano_temporada or ano] * n,
    })
    df.to_csv(p, index=False)
    return df


class TestNomes(unittest.TestCase):
    def test_ida_e_volta(self):
        self.assertEqual(ano_do_nome(nome_do_ano("lol", 2027), "lol"), 2027)
        self.assertEqual(ano_do_nome(nome_do_ano("dota", 2027), "dota"), 2027)
        self.assertIsNone(ano_do_nome("README.txt", "lol"))
        self.assertIsNone(ano_do_nome(nome_do_ano("dota", 2027), "lol"))


class TestAnoDosDados(unittest.TestCase):
    def test_coluna_year_e_da_temporada_nao_manda(self):
        # o CSV real de 2026 traz linhas year=2027 (split Winter 2027 comecou em 28/08/2026)
        df = pd.DataFrame({"date": ["2026-03-01", "2026-09-01", "2026-09-02"], "year": [2026, 2027, 2027]})
        self.assertEqual(ano_dos_dados(df), 2026)

    def test_sem_date_usa_year(self):
        self.assertEqual(ano_dos_dados(pd.DataFrame({"year": [2027, 2027, 2026]})), 2027)


class TestVirar(unittest.TestCase):
    def test_ano_velho_vai_para_o_historico(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d)
            _csv(r / "CSV_HISTORICO" / LOL.format(ano=2025), 2025, 5)
            _csv(r / "CSV_DIARIO" / LOL.format(ano=2026), 2026, 9)
            _csv(r / "CSV_DIARIO" / LOL.format(ano=2027), 2027, 3)
            feito = virar(r, "lol", log=lambda *_: None)
            self.assertEqual(len(feito), 1)
            self.assertEqual([p.name for p in (r / "CSV_DIARIO").glob("*.csv")], [LOL.format(ano=2027)])
            self.assertTrue((r / "CSV_HISTORICO" / LOL.format(ano=2026)).exists())
            self.assertEqual(csv_atual(r, "lol").name, LOL.format(ano=2027))
            self.assertEqual([p.name for p in csvs_recentes(r, "lol", 2)],
                             [LOL.format(ano=2026), LOL.format(ano=2027)])
            self.assertEqual(virar(r, "lol", log=lambda *_: None), [])   # dia comum: nada

    def test_nunca_dois_arquivos_do_mesmo_ano(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d)
            _csv(r / "CSV_HISTORICO" / LOL.format(ano=2026), 2026, 9)   # completo
            _csv(r / "CSV_DIARIO" / LOL.format(ano=2026), 2026, 4)      # copia velha
            _csv(r / "CSV_DIARIO" / LOL.format(ano=2027), 2027, 3)
            virar(r, "lol", log=lambda *_: None)
            self.assertFalse((r / "CSV_DIARIO" / LOL.format(ano=2026)).exists())
            self.assertEqual(len(pd.read_csv(r / "CSV_HISTORICO" / LOL.format(ano=2026))), 9)


class TestEnviarCsvNovo(unittest.TestCase):
    def _bytes(self, ano, n, ano_temporada=None):
        buf = io.StringIO()
        pd.DataFrame({"gameid": [f"G{ano}_{i}" for i in range(n)],
                      "date": [f"{ano}-01-{1 + i % 28:02d} 10:00:00" for i in range(n)],
                      "year": [ano_temporada or ano] * n}).to_csv(buf, index=False)
        return buf.getvalue().encode()

    def test_janeiro_csv_do_ano_novo_e_aceito_com_destino_novo(self):
        with tempfile.TemporaryDirectory() as d:
            cur = Path(d) / LOL.format(ano=2026)
            _csv(cur, 2026, 50)
            ok, msg, info = validate_csv_upload(self._bytes(2027, 3), str(cur))
            self.assertTrue(ok, msg)
            self.assertEqual(info["destino"], LOL.format(ano=2027))

    def test_csv_do_ano_passado_e_recusado(self):
        with tempfile.TemporaryDirectory() as d:
            cur = Path(d) / LOL.format(ano=2027)
            _csv(cur, 2027, 3)
            ok, _msg, _ = validate_csv_upload(self._bytes(2026, 50, ano_temporada=2027), str(cur))
            self.assertFalse(ok)

    def test_mesmo_ano_menor_continua_regressao(self):
        with tempfile.TemporaryDirectory() as d:
            cur = Path(d) / LOL.format(ano=2027)
            _csv(cur, 2027, 10)
            ok, msg, _ = validate_csv_upload(self._bytes(2027, 4), str(cur))
            self.assertFalse(ok)
            self.assertIn("REGRESS", msg)


if __name__ == "__main__":
    unittest.main()
