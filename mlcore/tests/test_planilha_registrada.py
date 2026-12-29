# -*- coding: utf-8 -*-
"""21/12/2026: a aba Planilha e o botao Planilhar subiram INCOMPLETOS no Dota (arquivos novos foram, as
ligacoes nos arquivos antigos nao). Este teste reprova se qualquer ligacao sumir."""
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


class TestPlanilhaLigada(unittest.TestCase):
    def test_aba_no_menu(self):
        from app_core.navigation import TAB_ALL
        from app_core.tab_dispatcher import SECONDARY_TAB_ORDER
        self.assertIn("Planilha", TAB_ALL)
        self.assertIn("Planilha", SECONDARY_TAB_ORDER)

    def test_aba_desenhada_pelo_app(self):
        src = (RAIZ / "plays_app.py").read_text(encoding="utf-8")
        self.assertIn('"Planilha": lambda: __import__("app_core.planilha_tab_core"', src)

    def test_botao_nas_melhores_apostas(self):
        src = (RAIZ / "app_core" / "oportunidades_tab_core.py").read_text(encoding="utf-8")
        self.assertIn("_secao_planilhar(st, top=top", src)


if __name__ == "__main__":
    unittest.main()
