# -*- coding: utf-8 -*-
"""22/12/2026 (ele): "coisas iguais/parecidas juntas, na aba certa". Kills de jogadores mora na aba Players
(junto da escalacao); a Visao Geral so aponta para la. A aba Players tem UMA escalacao (a do laboratorio,
com o percentil ao lado de cada nome); a tabela de props nao repete Kills."""
import io, os, unittest
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _ler(rel):
    return io.open(os.path.join(RAIZ, rel), encoding="utf-8").read()


class TestMescla(unittest.TestCase):
    def test_kills_na_players_e_nao_na_visao(self):
        self.assertNotIn("_kc.render(", _ler("app_core/visao_tab_core.py"))
        self.assertIn("aba **Players**", _ler("app_core/visao_tab_core.py"))
        self.assertIn("_kc.render(", _ler("app_core/players_tab_core.py"))

    def test_uma_escalacao_so(self):
        p = _ler("app_core/players_tab_core.py")
        self.assertNotIn('expanded=False):\n        st.caption(\n            "Monte uma escalação hipotética', p)
        self.assertIn('title="Escalação — quem joga hoje"', p)
        self.assertIn("_players_percentil", p)

    def test_tabela_sem_kills_repetido(self):
        p = _ler("app_core/players_tab_core.py")
        self.assertIn('stats=(("deaths", "Deaths"), ("assists", "Assists"))', p)

    def test_ordem_da_aba(self):
        p = _ler("app_core/players_tab_core.py")
        i_lab = p.index("_render_roster_lab(\n", p.index("def render_players_tab"))
        i_kc = p.index("_kc.render(", i_lab)
        i_props = p.index("_render_props_table(", i_kc)
        i_adv = p.index('st.expander("Médias contra o nível do adversário', i_props)
        self.assertTrue(i_lab < i_kc < i_props < i_adv)


if __name__ == "__main__":
    unittest.main()
