# -*- coding: utf-8 -*-
"""20/12/2026: camadas do LoL desligadas por medicao (mistura e forma recente)."""
from __future__ import annotations

import unittest

from app_core import forma_recente_core as F
from app_core.lol_camadas_core import MARCA, desligar_camadas_medidas


class TestCamadasMedidas(unittest.TestCase):
    def test_desliga_a_mistura_uma_vez_por_sessao(self):
        ss = {"ml_hybrid_blend_enabled": True, "ctl_ml_hybrid_blend_enabled": True}
        desligar_camadas_medidas(ss)
        self.assertFalse(ss["ml_hybrid_blend_enabled"])
        self.assertFalse(ss["ctl_ml_hybrid_blend_enabled"])
        self.assertTrue(ss[MARCA])
        ss["ml_hybrid_blend_enabled"] = True        # ele religou na barra de ajustes
        desligar_camadas_medidas(ss)
        self.assertTrue(ss["ml_hybrid_blend_enabled"])

    def test_forma_com_peso_zero_nao_mexe_e_diz_por_que(self):
        doc = {"peso": 0.0, "times": {"A": {"forma": 3.0, "resultados": "VVVVV"},
                                      "B": {"forma": -1.0, "resultados": "DDDVV"}}}
        r = F.ajustar(0.6, "A", "B", doc)
        self.assertEqual(r["p"], 0.6)
        self.assertIn("desligada", r["motivo"])

    def test_bancada_segue_o_app(self):
        from tools.cadeia_servida import estado_do_app
        self.assertFalse(estado_do_app(usar_config_salva=False)["ml_hybrid_blend_enabled"])


if __name__ == "__main__":
    unittest.main()
