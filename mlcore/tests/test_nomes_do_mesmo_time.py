# -*- coding: utf-8 -*-
"""Os nomes que a agenda usa e a base nao tem, quando e o mesmo time (21/12/2026)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app_core import schedule_import_core as s


class TestNomesDoMesmoTime(unittest.TestCase):
    def _com(self, nomes):
        d = tempfile.mkdtemp()
        p = Path(d) / "nomes.json"
        p.write_text(json.dumps({"nomes": nomes}), encoding="utf-8")
        return mock.patch.object(s, "_NOMES_UNIDOS", p)

    def test_segundo_nome_do_time_unido_abre_o_time_da_base(self):
        with self._com({"monaspa": "V"}):
            self.assertEqual(s.resolve_schedule_team("Monaspa", ["V", "MODUS"], {}), ("V", True))

    def test_nome_que_existe_na_base_ganha_da_lista(self):
        with self._com({"modus": "V"}):
            self.assertEqual(s.resolve_schedule_team("MODUS", ["V", "MODUS"], {}), ("MODUS", True))

    def test_sem_o_arquivo_ou_sem_o_time_nao_inventa(self):
        with mock.patch.object(s, "_NOMES_UNIDOS", Path("nao_existe.json")):
            self.assertFalse(s.resolve_schedule_team("Monaspa", ["V"], {})[1])
        with self._com({"monaspa": "V"}):
            self.assertFalse(s.resolve_schedule_team("Monaspa", ["MODUS"], {})[1])

    def test_torneio_entre_parenteses_nao_atrapalha(self):
        r = s.resolve_schedule_team("Stray Team (1win Streamers League)", ["Stray Team", "V"], {})
        self.assertEqual(r, ("Stray Team", True))


if __name__ == "__main__":
    unittest.main()
