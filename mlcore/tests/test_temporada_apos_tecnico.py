# -*- coding: utf-8 -*-
"""20/12/2026: Tecnico -> Plays trocava a Temporada de S16 para S14 no navegador (o Streamlit apaga o
valor do seletor que nao foi desenhado). Conserto testado no navegador; aqui, a guarda do codigo."""
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
PRINCIPAL = "gabinete_dota_app.py" if (RAIZ / "dota_paths.py").exists() else "plays_app.py"


class TestTemporadaAposTecnico(unittest.TestCase):
    def test_a_escolha_fica_guardada_fora_do_widget(self):
        fonte = (RAIZ / PRINCIPAL).read_text(encoding="utf-8")
        i = fonte.index('"Temporada",')
        bloco = fonte[i - 900:i + 300]
        self.assertIn('st.session_state.get("_season_label_salva")', bloco)
        self.assertIn("index=", bloco)
        self.assertIn('st.session_state["_season_label_salva"] = ', bloco)
        self.assertNotIn('st.session_state["season_label"] = ', bloco)


if __name__ == "__main__":
    unittest.main()
