# -*- coding: utf-8 -*-
"""22/12/2026: no Streamlit 1.69 cada opcao do radio fica numa caixa propria e o CSS
"label:first-of-type" escondia TODOS os jogos da lista (ele viu: 'nao aparece os jogos do dia 15/01')."""
import unittest

from app_core.gaveta_jogos_core import CSS_GAVETA


class TestListaDeJogosVisivel(unittest.TestCase):
    def test_nao_esconde_por_first_of_type(self):
        self.assertNotIn("label:first-of-type", CSS_GAVETA)

    def test_esconde_so_a_primeira_opcao_do_grupo(self):
        self.assertIn('.st-key-gaveta_jogos_sem_aberto div[role="radiogroup"] > :first-child { display: none; }', CSS_GAVETA)


if __name__ == "__main__":
    unittest.main()
