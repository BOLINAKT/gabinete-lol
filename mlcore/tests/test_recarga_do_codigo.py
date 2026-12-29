# -*- coding: utf-8 -*-
"""20/12/2026: o arquivo principal recarrega os modulos do projeto quando o commit muda (nuvem sem Reboot).
Testado de ponta a ponta no app local com o observador de arquivos desligado (como na nuvem): com o
bloco, o texto novo de um modulo aparece; sem ele (controle), continua o antigo."""
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
PRINCIPAL = "gabinete_dota_app.py" if (RAIZ / "dota_paths.py").exists() else "plays_app.py"


class TestRecargaDoCodigo(unittest.TestCase):
    def test_o_bloco_roda_antes_dos_imports_do_projeto(self):
        fonte = (RAIZ / PRINCIPAL).read_text(encoding="utf-8")
        chamada = fonte.index("\n_recarregar_se_o_codigo_mudou()\n")
        self.assertLess(chamada, fonte.index("\nfrom app_core"))
        self.assertIn("_st.cache_resource.clear()", fonte)

    def test_a_suite_da_esteira_desliga_a_recarga(self):
        """21/12: a esteira usa unittest, a trava so via o pytest, e 4 testes caiam por modulo trocado."""
        self.assertIn('"GABINETE_SEM_RECARGA"', (RAIZ / PRINCIPAL).read_text(encoding="utf-8"))
        self.assertIn('GABINETE_SEM_RECARGA="1"', (RAIZ / "tools" / "suite_na_esteira.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
