# -*- coding: utf-8 -*-
"""22/12/2026: o robo "Registro de previsoes" do Dota falhou 7 vezes seguidas: no Streamlit 1.69 o
AppTest.from_file conta caminho relativo a partir de tools/, e o app nao estava la. O do LoL so
"passava" porque nao havia jogo nas proximas 12 h. O caminho do app tem que ser absoluto."""
import io, os, unittest
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestCaminhoDoApp(unittest.TestCase):
    def test_from_file_com_caminho_absoluto(self):
        s = io.open(os.path.join(RAIZ, "tools", "registrar_previsoes.py"), encoding="utf-8").read()
        self.assertIn("AppTest.from_file(str(ROOT / PRINCIPAL)", s)
        self.assertNotIn("AppTest.from_file(PRINCIPAL", s)

    def test_o_app_existe_onde_o_robo_procura(self):
        self.assertTrue(os.path.exists(os.path.join(RAIZ, "plays_app.py"))
                        or os.path.exists(os.path.join(RAIZ, "gabinete_dota_app.py")))


if __name__ == "__main__":
    unittest.main()
