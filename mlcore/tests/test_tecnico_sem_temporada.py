# -*- coding: utf-8 -*-
"""20/12/2026: a pagina Tecnico do Dota (sem CSV no padrao de temporada do LoL) quebrava com
StreamlitAPIException -- o valor da caixa "Auto (por Season)" era trocado DEPOIS de desenha-la."""
import unittest

from streamlit.testing.v1 import AppTest


def _pagina():
    import streamlit as st

    from app_core.technical_runtime_config_ui_core import render_technical_runtime_config_panel
    render_technical_runtime_config_panel(
        session_state=st.session_state, seasons=[],
        runtime_cfg_defaults={"auto_paths": True, "csv_override": "x.csv", "artifact_override": ""},
        request_csv_runtime_refresh_fn=lambda *a, **k: None, reset_bootstrap_selection_fn=lambda *a, **k: None)


class TestTecnicoSemTemporada(unittest.TestCase):
    def test_abre_e_reabre_sem_erro(self):
        at = AppTest.from_function(_pagina, default_timeout=30)
        at.run()
        at.run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertFalse(at.session_state["cfg_auto_paths"])


if __name__ == "__main__":
    unittest.main()
