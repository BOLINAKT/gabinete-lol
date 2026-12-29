# -*- coding: utf-8 -*-
"""As abas se conversam (22/12/2026): o Laboratorio de escalacao (aba Players) parte da MESMA escalacao
da odd do ML (editor da Visao) e, no botao, devolve a escalacao para la."""
import os
import unittest

import pandas as pd

from app_core.players_tab_core import _mapa_nome_chave
from app_core.streamlit_apptest_core import new_apptest_for_file, quiet_streamlit_bare_mode_warnings, run_apptest_quiet

_POS = ("Top", "Jungle", "Mid", "Bot", "Support")


class TestMapaNomeChave(unittest.TestCase):
    def test_mais_recente_vence_e_vazio_nao_entra(self):
        d = pd.DataFrame({"player": ["Zeus", "Zeus", "", "Oner"],
                          "player_key": ["id_velho", "id_novo", "x", ""],
                          "date": ["2025-01-01", "2026-01-01", "2026-01-01", "2026-01-01"]})
        nome, chave = _mapa_nome_chave(d)
        self.assertEqual(chave, {"Zeus": "id_novo"})
        self.assertEqual(nome, {"id_novo": "Zeus", "id_velho": "Zeus"})
        self.assertEqual(_mapa_nome_chave(pd.DataFrame()), ({}, {}))


class TestLabConversaComVisao(unittest.TestCase):
    def test_visao_para_lab_e_lab_para_visao(self):
        quiet_streamlit_bare_mode_warnings()
        antes = os.environ.get("GABINETE_VIEWER")
        os.environ["GABINETE_VIEWER"] = "1"
        self.addCleanup(lambda: os.environ.pop("GABINETE_VIEWER", None) if antes is None
                        else os.environ.__setitem__("GABINETE_VIEWER", antes))
        try:
            import app_core.gaveta_jogos_core as G
        except Exception:
            self.skipTest("sem gaveta de jogos")
        at = new_apptest_for_file("plays_app.py")
        run_apptest_quiet(at, 600)
        times = {str(o) for s in at.selectbox if s.key in ("teamA", "teamB") for o in s.options}
        if not {"T1", "Gen.G"} <= times:
            self.skipTest("base sem T1/Gen.G")
        G.abrir_confronto(at.session_state, "T1", "Gen.G", 3)
        run_apptest_quiet(at, 600)
        ss = at.session_state
        aba = [t.label for t in at.tabs if "Player" in t.label]
        if not aba:
            self.skipTest("sem aba Players")
        ss["abas_principais"] = aba[0]
        run_apptest_quiet(at, 600)
        if not any(s.key == "lab_T1_Jungle" for s in at.selectbox):
            self.skipTest("laboratorio sem jogadores neste recorte")
        # Lab -> Visao: troca o Jungle no laboratorio e aplica
        sb = [s for s in at.selectbox if s.key == "lab_T1_Jungle"][0]
        # (o rotulo traz o percentil "Nome  ·  P84 (165 j)" e o AppTest aplica a format_func
        # de novo: compara e grava pelo nome cru)
        _cru = lambda o: str(o).split("  \u00b7  ")[0]
        novo = [_cru(o) for o in sb.options if _cru(o) != _cru(sb.value)][0]
        sb.set_value(novo)
        run_apptest_quiet(at, 600)
        bt = [b for b in at.button if b.key == "lab_aplicar_ml"][0]
        self.assertFalse(bt.disabled)
        bt.click()
        run_apptest_quiet(at, 600)
        chave_ml = ss["lineup_ml_A_Jungle"]
        self.assertNotEqual(chave_ml, "")
        self.assertTrue([b for b in at.button if b.key == "lab_aplicar_ml"][0].disabled, "ja aplicado")
        # Visao -> Lab: muda o Mid na Visao, o laboratorio acompanha
        ss["abas_principais"] = [t.label for t in at.tabs if "Vis" in t.label][0]
        mid_antes = ss["lab_T1_Mid"]
        # (o AppTest so expoe o rotulo formatado; grava o ID direto no seletor: o mid da Gen.G na T1)
        ss["ui_lineup_ml_A_Mid"] = ss["lineup_ml_B_Mid"]
        run_apptest_quiet(at, 600)
        ss["abas_principais"] = aba[0]
        run_apptest_quiet(at, 600)
        self.assertNotEqual(ss["lab_T1_Mid"], mid_antes)
        self.assertEqual(len(at.exception), 0, at.exception)
