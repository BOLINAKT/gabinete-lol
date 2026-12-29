# -*- coding: utf-8 -*-
"""Aba Planilha (22/12/2026): a planilha dele dentro do app, lida e salva pelo script dela."""
import json
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from app_core import planilha_tab_core as T

LINHAS = [{"A": "2027-01-03", "B": "LOL", "C": "LCK", "D": "T1", "E": "Gen.G", "H": "ML", "J": "T1",
           "O": "Pré", "S": 100, "T": 1.8, "U": "W", "Z": "Stake"},
          {"A": "2027-01-05", "B": "LOL", "C": "LCK", "D": "HLE", "E": "KT Rolster", "H": "Over Kill",
           "I": 27.5, "O": "Pré", "S": 100, "T": 1.9, "U": "L", "Z": "Stake"}]


class TestConversao(unittest.TestCase):
    def test_ida_e_volta_nao_muda_nada(self):
        df = T.tabela(LINHAS)
        self.assertEqual(list(df.columns)[:5], ["Data", "Esporte", "Liga", "Blue/Casa", "Red/Fora"])
        volta = T.de_volta(df)
        self.assertEqual(volta[0]["A"], "2027-01-03")
        self.assertEqual((volta[1]["I"], volta[1]["T"], volta[1]["U"]), (27.5, 1.9, "L"))
        self.assertEqual(T.de_volta(T.tabela(volta)), volta)
        self.assertEqual((df.loc[1, "Linha"], df.loc[1, "Odd"], df.loc[0, "Linha"]), ("27,5", "1,9", ""))

    def test_odd_de_tres_casas_e_wl_minusculo(self):
        df = T.tabela([{**LINHAS[0], "T": 1.768}])
        self.assertEqual(df.loc[0, "Odd"], "1,768")
        df.loc[0, "W/L"] = "w"
        df.loc[0, "Odd"] = "1,77"
        volta = T.de_volta(df)[0]
        self.assertEqual((volta["U"], volta["T"]), ("W", 1.77))
        self.assertAlmostEqual(T.pl_por_linha(df, 100).loc[0, "P/L (R$)"], 77.0)

    def test_resumo_igual_ao_da_planilha(self):
        r = T.resumo(T.tabela(LINHAS), 1000.0)
        self.assertEqual((r["entradas"], r["vitorias"], r["perdidas"]), (2, 1, 1))
        self.assertAlmostEqual(r["pl_rs"], 100 * 0.8 - 100)
        self.assertAlmostEqual(r["pl_u"], -0.02)
        self.assertAlmostEqual(r["wr"], 0.5)

    def test_linha_vazia_some(self):
        df = T.tabela(LINHAS)
        df.loc[len(df)] = [""] * len(df.columns)
        self.assertEqual(len(T.de_volta(df)), 2)


class TestMudancas(unittest.TestCase):
    """Salvar manda so o que mudou: o que o colega planilhou no meio-tempo nao se perde."""

    def test_nada_mudou(self):
        df = T.tabela(LINHAS)
        self.assertEqual(T.mudancas(LINHAS, df, df.copy()), [])

    def test_troca_apaga_e_acrescenta(self):
        df = T.tabela(LINHAS)
        ed = df.copy()
        ed.loc[0, "W/L"] = "l"                       # marcou o resultado da 1a
        ed = ed.drop(index=1)                        # apagou a 2a
        ed.loc[5] = ed.loc[0]                        # acrescentou uma (copia da 1a)
        ops = T.mudancas(LINHAS, df, ed)
        self.assertEqual([o["op"] for o in ops], ["trocar", "apagar", "novo"])
        self.assertEqual(ops[0]["de"], LINHAS[0])    # 'de' vai como a planilha devolveu
        self.assertEqual(ops[0]["para"]["U"], "L")
        self.assertEqual(ops[1]["de"], LINHAS[1])

    def test_linha_nova_vazia_nao_vai(self):
        df = T.tabela(LINHAS)
        ed = df.copy()
        ed.loc[len(ed)] = [""] * len(ed.columns)
        self.assertEqual(T.mudancas(LINHAS, df, ed), [])


def _app():
    import json as _j
    import streamlit as st
    from app_core import planilha_tab_core as T_
    if "_folha" not in st.session_state:
        st.session_state["_folha"] = _j.loads(st.session_state.get("_inicio", "[]"))
    chamadas = st.session_state.setdefault("_chamadas", [])

    def enviar(url, corpo):
        chamadas.append(corpo["acao"])
        if corpo.get("senha") != "s":
            return {"ok": False, "erro": "senha errada"}
        if corpo["acao"] == "ler":
            return {"ok": True, "planilha": "Teste", "linhas": st.session_state["_folha"],
                    "base": str(len(st.session_state["_folha"])), "unidade": 1000}
        st.session_state["_mudancas"] = corpo["mudancas"]
        return {"ok": True, "salvas": len(corpo["mudancas"])}
    T_.render_planilha_tab(st=st, enviar_fn=enviar)


class TestAba(unittest.TestCase):
    def test_sem_secrets_avisa(self):
        at = AppTest.from_function(_app, default_timeout=60)
        at.run()
        self.assertTrue(any("não ligadas" in i.value for i in at.info))

    def test_le_edita_e_salva(self):
        at = AppTest.from_function(_app, default_timeout=60)
        at.secrets["planilhar"] = {"senha": "s", "VIP": "https://x/exec", "Pessoal": "https://y/exec"}
        at.session_state["_inicio"] = json.dumps(LINHAS)
        at.run()
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertTrue(any("ENTRADAS" in str(h.proto) for h in at.get("html")))
        self.assertTrue(at.button(key="planilha_salvar").disabled)   # nada mudou
        self.assertEqual(at.session_state["_chamadas"], ["ler"])


if __name__ == "__main__":
    unittest.main()
