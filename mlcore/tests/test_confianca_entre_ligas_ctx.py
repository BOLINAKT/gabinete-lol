# -*- coding: utf-8 -*-
"""20/12/2026: o cartao de Confianca procurava as ligas em locals() (sempre vazio dentro do renderer),
e todo confronto entre ligas saia "nao medida". Conferido no navegador (Dota, Liquid x Spirit): antes
"—", depois "C (Baixa) 25/100" com o lado mais fraco; preco igual."""
import inspect
import unittest

from app_core.render_ctx_core import extract_ctx_keys
from app_core.visao_tab_core import render_visao_tab


class TestConfiancaEntreLigasCtx(unittest.TestCase):
    def test_as_ligas_dos_times_chegam_pelo_ctx(self):
        fonte = inspect.getsource(render_visao_tab)
        self.assertIn("_lgA", extract_ctx_keys(fonte))
        self.assertIn("_lgB", extract_ctx_keys(fonte))
        i = fonte.index("_escolha_liga = _entre_ligas(")
        self.assertNotIn("locals()", fonte[i:i + 200])


if __name__ == "__main__":
    unittest.main()
