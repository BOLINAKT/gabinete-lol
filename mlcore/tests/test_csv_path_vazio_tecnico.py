# -*- coding: utf-8 -*-
"""20/12/2026: Tecnico -> Plays na nuvem deixava o caminho do CSV vazio e o Plays sem times."""
import tempfile
import unittest
from pathlib import Path

from app_core.csv_bootstrap_runtime_core import resolve_active_csv_and_artifact


class TestCaminhoVazio(unittest.TestCase):
    def _r(self, ss, season_csv):
        return resolve_active_csv_and_artifact(ss, app_root=Path(tempfile.gettempdir()), season_label="S16",
                                               season_year=2026, season_csv_path=season_csv,
                                               seasons_available=True)[0]

    def test_override_vazio_cai_no_csv_da_temporada(self):
        with tempfile.TemporaryDirectory() as d:
            csv = Path(d) / "2026.csv"
            csv.write_text("gameid,date\n", encoding="utf-8")
            self.assertEqual(self._r({"cfg_auto_paths": False, "cfg_csv_override": ""}, str(csv)), str(csv))

    def test_override_valido_continua_vencendo(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.csv", Path(d) / "b.csv"
            for x in (a, b):
                x.write_text("gameid,date\n", encoding="utf-8")
            self.assertEqual(self._r({"cfg_auto_paths": False, "cfg_csv_override": str(a)}, str(b)), str(a))

    def test_sem_temporada_usa_o_csv_do_boot(self):
        with tempfile.TemporaryDirectory() as d:
            csv = Path(d) / "boot.csv"
            csv.write_text("gameid,date\n", encoding="utf-8")
            ss = {"cfg_auto_paths": False, "cfg_csv_override": "", "boot_daily_csv": str(csv)}
            self.assertEqual(self._r(ss, ""), str(csv))


if __name__ == "__main__":
    unittest.main()
