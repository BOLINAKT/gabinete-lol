# -*- coding: utf-8 -*-
"""Guarda da tela do celular (22/12/2026): o CSS so vale ate 640 px e se
prende em caixas com nome fixo. Se alguem renomear a caixa, o celular volta
a ficar ruim sem nenhum erro -- este teste pega."""
import io
import os
import unittest

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _ler(rel):
    return io.open(os.path.join(RAIZ, rel), encoding="utf-8").read()


class TestCelular(unittest.TestCase):
    def test_bloco_so_no_celular(self):
        s = _ler("app_core/global_css_core.py")
        i = s.index("@media (max-width: 640px)")
        bloco = s[i:]
        for alvo in ("st-key-seletor_confronto", "st-key-visao_metricas",
                     "st-key-linha_tecnica_", '[role="tablist"]'):
            self.assertIn(alvo, bloco)
            # nada disso fora do bloco do celular (o computador nao muda)
            self.assertNotIn(alvo, s[:i])

    def test_caixas_com_nome_existem(self):
        self.assertIn('st.container(key="seletor_confronto")', _ler("app_core/matchup_selection_core.py"))
        v = _ler("app_core/visao_tab_core.py")
        for nome in ("visao_metricas", "linha_tecnica_conf", "linha_tecnica_microseg"):
            self.assertIn('"%s"' % nome, v)

    def test_bolinha_do_radio_escondida_no_169(self):
        from app_core.gaveta_jogos_core import CSS_GAVETA
        self.assertIn("label > div > div:first-child:not([data-testid])", CSS_GAVETA)

    def test_jogo_longo_quebra_linha_no_celular(self):
        from app_core.gaveta_jogos_core import CSS_GAVETA
        i = CSS_GAVETA.index("@media (max-width: 640px)")
        self.assertIn("white-space: pre-wrap", CSS_GAVETA[i:])

    def test_caixa_nomeada_nunca_derruba(self):
        from app_core.visao_tab_core import _caixa_nomeada

        class Pai:
            def container(self, key=None):
                if key:
                    raise RuntimeError("chave repetida")
                return "comum"
        self.assertEqual(_caixa_nomeada(Pai(), "x"), "comum")


if __name__ == "__main__":
    unittest.main()
