# -*- coding: utf-8 -*-
"""Planilhar pelo Resumo (22/12/2026): a pick do Resumo vira a linha certa da planilha dele."""
import unittest

from app_core import planilhar_core as P


def _r(metric, lado, linha="-", line=0.0):
    return {"_metric": metric, "Lado": lado, "Linha": linha, "_line": line, "Mercado": "x"}


class TestMercadoDoResumo(unittest.TestCase):
    def m(self, row, dota=False):
        return P.mercado_do_resumo(row, time_a="T1", time_b="Gen.G", dota=dota)

    def test_vencedor(self):
        self.assertEqual(self.m(_r("00_ml_A", "T1")), ("ML", "", "T1"))
        self.assertEqual(self.m(_r("00_ml_B", "Gen.G")), ("ML", "", "Gen.G"))

    def test_totais(self):
        self.assertEqual(self.m(_r("kills", "Acima", "27.5", 27.5)), ("Over Kill", 27.5, ""))
        self.assertEqual(self.m(_r("towers", "Abaixo", "11.5", 11.5)), ("Under Torre", 11.5, ""))
        self.assertEqual(self.m(_r("dragons", "Acima", "4.5", 4.5)), ("Over Dragão", 4.5, ""))
        self.assertEqual(self.m(_r("time", "Abaixo", "32:30", 32.5)), ("Under Tempo", "32:30", ""))

    def test_dota_nomes(self):
        self.assertEqual(self.m(_r("barons", "Acima", "1.5", 1.5), dota=True), ("Over Roshan", 1.5, ""))
        self.assertEqual(self.m(_r("inhibitors", "Abaixo", "6.5", 6.5), dota=True), ("Under Barracas", 6.5, ""))
        self.assertEqual(self.m(_r("barons", "Acima", "1.5", 1.5)), ("Over Baron", 1.5, ""))

    def test_combinada(self):
        self.assertEqual(self.m(_r("zz_mltot_B_kills", "ML & Acima", "26.5", 26.5)), ("ML - Over Kill", 26.5, "Gen.G"))
        self.assertEqual(self.m(_r("zz_mltot_A_time", "ML & Abaixo", "31:00", 31.0)), ("ML - Under Tempo", "31:00", "T1"))

    def test_desconhecido(self):
        self.assertEqual(self.m(_r("algo_novo", "Acima")), ("", "", ""))


class TestLinhaDoResumo(unittest.TestCase):
    def test_linha_completa(self):
        l = P.linha_do_resumo(_r("kills", "Acima", "27.5", 27.5), esporte="LOL", liga="LCK", time_a="T1",
                              time_b="Gen.G", mapa="Mapa 2", data="2027-01-20", odd=1.83, casa=" Stake ")
        self.assertEqual(l["A"], "2027-01-20")
        self.assertEqual((l["B"], l["C"], l["D"], l["E"], l["F"]), ("LOL", "LCK", "T1", "Gen.G", "Mapa 2"))
        self.assertEqual((l["H"], l["I"], l["J"], l["O"], l["T"], l["Z"]), ("Over Kill", 27.5, "", "Pré", 1.83, "Stake"))
        # mesmas colunas que o envio das Melhores Apostas
        self.assertEqual(set(l), set(P.linha_da_planilha({"casa": "a", "fora": "b"}, esporte="LOL")))

    def test_mapa_invalido_vira_serie_e_odd_vazia(self):
        l = P.linha_do_resumo(_r("00_ml_A", "T1"), esporte="DOTA2", liga="", time_a="A", time_b="B",
                              mapa="xx", data="2027-01-20", odd=None, casa="")
        self.assertEqual((l["F"], l["T"], l["H"], l["J"]), ("Serie", "", "ML", "A"))



class TestCasas(unittest.TestCase):
    def test_juntar_sem_repetir_e_365_numero(self):
        self.assertEqual(P.juntar_casas(["Stake", " polymarket"], ["stake", "Polymarket", 365.0, "", None, "Nova  Casa"]),
                         ["Stake", "polymarket", "365", "Nova Casa"])

    def test_canonica_usa_grafia_da_lista(self):
        self.assertEqual(P.casa_canonica(" stake ", P.CASAS_BASE), "Stake")
        self.assertEqual(P.casa_canonica("Casa  Nova", P.CASAS_BASE), "Casa Nova")
        self.assertEqual(P.casa_canonica(None, P.CASAS_BASE), "")

    def test_base_tem_as_dele_primeiro(self):
        self.assertEqual(P.CASAS_BASE[:2], ("Stake", "Polymarket"))
        self.assertEqual(len(P.CASAS_BASE), len(P.juntar_casas(P.CASAS_BASE)))

    def test_lista_das_planilhas_e_script_antigo(self):
        urls = {"VIP": "u1", "Free": "u2"}
        resp = {"u1": {"ok": True, "casas": ["Stake", "Kto"]},
                "u2": {"ok": True, "planilha": "x", "feitos": []}}   # script antigo: sem 'casas'
        pedidos = []
        def _env(url, corpo, tempo=0):
            pedidos.append((url, corpo["acao"], corpo["senha"]))
            return resp[url]
        self.assertEqual(P.casas_das_planilhas(urls, "s", enviar_fn=_env), ["Stake", "Kto"])
        self.assertEqual(sorted(pedidos), [("u1", "casas", "s"), ("u2", "casas", "s")])
        self.assertEqual(P.casas_das_planilhas({}, "s", enviar_fn=_env), [])
        def _cai(url, corpo, tempo=0):
            raise OSError("rede")
        self.assertEqual(P.casas_das_planilhas(urls, "s", enviar_fn=_cai), [])


class TestCampoCasa(unittest.TestCase):
    """O campo Casa com um st falso: lista lida 1x, digitada nova vale e vira opcao na sessao."""
    class _St:
        def __init__(self, digitado):
            self.session_state, self.digitado, self.vistos = {}, digitado, []

        def selectbox(self, rotulo, ops, index=None, key=None, accept_new_options=False, placeholder=""):
            self.vistos.append((list(ops), index, accept_new_options))
            return self.digitado if self.digitado is not None else (ops[index] if index is not None else None)

    def test_digitada_nova_e_lembrada(self):
        import app_core.planilhar_core as M
        chamadas = []
        orig = M.casas_das_planilhas
        M.casas_das_planilhas = lambda urls, senha_: chamadas.append(1) or ["Kto"]
        try:
            st = self._St(" casa  nova ")
            self.assertEqual(M.campo_casa(st, st, key="k", padrao="", urls={"VIP": "u"}, senha_="s"), "casa nova")
            ops, index, novas = st.vistos[0]
            self.assertTrue(novas)
            self.assertIsNone(index)
            self.assertEqual(ops[:2], ["Stake", "Polymarket"])
            self.assertIn("Kto", ops)
            M.lembrar_casa(st, "casa nova")
            st.digitado = "STAKE"
            self.assertEqual(M.campo_casa(st, st, key="k", padrao="casa nova", urls={"VIP": "u"}, senha_="s"), "Stake")
            ops2, index2, _ = st.vistos[1]
            self.assertEqual(ops2[index2], "casa nova")   # a ultima digitada virou opcao e padrao
            self.assertEqual(len(chamadas), 1)              # a planilha e lida uma vez por sessao
        finally:
            M.casas_das_planilhas = orig


class _ScriptFalso:
    """Imita o script da planilha (fila nas Propriedades + lancar) para os testes da fila."""
    def __init__(self, velho=False, falha=()):
        self.fila, self.lancadas, self.velho, self.falha, self.pedidos = {}, {}, velho, set(falha), []

    def __call__(self, url, corpo, tempo=0):
        a = corpo["acao"]
        self.pedidos.append((url, a))
        if self.velho or a == "lancar":
            if url in self.falha:
                return {"ok": False, "erro": "Exception: tempo"}
            feitos = []
            for l in corpo.get("linhas") or []:
                ja = self.lancadas.setdefault(url, [])
                rep = l in ja
                if not rep:
                    ja.append(l)
                feitos.append({"ok": not rep, "repetida": rep, "aba": "01", "linha": 8})
            return {"ok": True, "planilha": url, "feitos": feitos}
        if a == "fila_por":
            self.fila[corpo["item"]["id"]] = corpo["item"]
        elif a == "fila_tirar":
            for i in corpo["ids"]:
                self.fila.pop(i, None)
        return {"ok": True, "fila": len(self.fila), "itens": sorted(self.fila.values(), key=lambda i: i["quando"])}


class TestFila(unittest.TestCase):
    URLS = {"VIP": "v", "Pessoal": "p", "Free": "f"}

    def _l(self, odd, esporte="LOL"):
        return {"A": "2027-01-15", "B": esporte, "C": "LEC", "D": "Team Vitality", "E": "GiantX", "F": "Mapa 1",
                "H": "Over Torre", "I": 11.5, "J": "", "O": "Pré", "T": odd, "Z": "Stake"}

    def test_fila_mora_na_pessoal_e_nao_duplica(self):
        sf = _ScriptFalso()
        self.assertEqual(P.hospede_da_fila(self.URLS), "Pessoal")
        self.assertEqual(P.hospede_da_fila({"Free": "f"}), "Free")
        r1 = P.por_na_fila(self._l(1.83), ["VIP", "Free"], self.URLS, "s", agora="1", enviar_fn=sf)
        r2 = P.por_na_fila(self._l(1.83), ["Free", "VIP"], self.URLS, "s", agora="2", enviar_fn=sf)
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["item"]["id"], r2["item"]["id"])   # mesma aposta, mesmos destinos
        self.assertEqual(len(sf.fila), 1)
        self.assertEqual({u for u, _ in sf.pedidos}, {"p"})

    def test_script_antigo_avisa_em_vez_de_fingir_ok(self):
        sf = _ScriptFalso(velho=True)
        r = P.por_na_fila(self._l(1.83), ["VIP"], self.URLS, "s", enviar_fn=sf)
        self.assertFalse(r["ok"])
        self.assertIn("Nova versão", r["erro"])
        self.assertFalse(P.ler_fila(self.URLS, "s", enviar_fn=sf)["ok"])

    def test_lancar_tudo_lol_e_dota_um_post_por_planilha(self):
        sf = _ScriptFalso()
        P.por_na_fila(self._l(1.83), ["VIP", "Free"], self.URLS, "s", agora="1", enviar_fn=sf)
        P.por_na_fila(self._l(2.10, "DOTA2"), ["VIP"], self.URLS, "s", agora="2", enviar_fn=sf)
        itens = P.ler_fila(self.URLS, "s", enviar_fn=sf)["itens"]
        sf.pedidos.clear()
        res = P.lancar_fila(itens, self.URLS, "s", enviar_fn=sf)
        self.assertEqual(sorted(a for _, a in sf.pedidos), ["fila_tirar", "lancar", "lancar"])
        self.assertEqual([l["T"] for l in sf.lancadas["v"]], [1.83, 2.10])
        self.assertEqual([l["B"] for l in sf.lancadas["v"]], ["LOL", "DOTA2"])
        self.assertEqual([l["T"] for l in sf.lancadas["f"]], [1.83])
        self.assertEqual(sorted(res["tirados"]), sorted(i["id"] for i in itens))
        self.assertEqual(sf.fila, {})

    def test_falhou_numa_planilha_fica_na_fila(self):
        sf = _ScriptFalso(falha={"f"})
        P.por_na_fila(self._l(1.83), ["VIP", "Free"], self.URLS, "s", agora="1", enviar_fn=sf)
        P.por_na_fila(self._l(1.90), ["VIP"], self.URLS, "s", agora="2", enviar_fn=sf)
        itens = P.ler_fila(self.URLS, "s", enviar_fn=sf)["itens"]
        res = P.lancar_fila(itens, self.URLS, "s", enviar_fn=sf)
        self.assertEqual(res["erros"], {"Free": "Exception: tempo"})
        self.assertEqual([i["linha"]["T"] for i in sf.fila.values()], [1.83])   # so a que falhou ficou
        sf.falha.clear()   # de novo: o VIP ja tem (repetida, nao duplica), o Free entra
        res2 = P.lancar_fila(P.ler_fila(self.URLS, "s", enviar_fn=sf)["itens"], self.URLS, "s", enviar_fn=sf)
        self.assertEqual(len(res2["tirados"]), 1)
        self.assertEqual(len(sf.lancadas["v"]), 2)
        self.assertEqual(len(sf.lancadas["f"]), 1)
        self.assertEqual(sf.fila, {})

    def test_planilhar_vai_as_planilhas_ao_mesmo_tempo(self):
        import threading
        import time
        ativos, pico = [0], [0]
        trava = threading.Lock()
        def _env(url, corpo, tempo=0):
            with trava:
                ativos[0] += 1
                pico[0] = max(pico[0], ativos[0])
            time.sleep(0.2)
            with trava:
                ativos[0] -= 1
            return {"ok": True, "feitos": [{"ok": True, "aba": "01", "linha": 8}], "u": url}
        r = P.planilhar(self._l(1.83), ["VIP", "Pessoal", "Free"], self.URLS, "s", enviar_fn=_env)
        self.assertEqual(list(r), ["VIP", "Pessoal", "Free"])
        self.assertEqual([x["u"] for x in r.values()], ["v", "p", "f"])
        self.assertEqual(pico[0], 3)
        self.assertEqual(P.planilhar(self._l(1.83), ["VIP"], {}, "s", enviar_fn=_env)["VIP"]["ok"], False)

    def test_tipster_por_planilha(self):
        sf = _ScriptFalso()
        P.planilhar(self._l(1.83), ["VIP", "Pessoal", "Free"], self.URLS, "s", enviar_fn=sf)
        self.assertEqual({u: [l["G"] for l in ls] for u, ls in sf.lancadas.items()},
                         {"v": ["Plessim"], "p": [""], "f": ["Plessim"]})
        sf2 = _ScriptFalso()
        P.por_na_fila(self._l(1.90), ["VIP", "Pessoal"], self.URLS, "s", enviar_fn=sf2)
        item = next(iter(sf2.fila.values()))
        self.assertEqual(item["linha"].get("G", ""), "")   # na fila vai neutro; o Tipster entra no lancar
        P.lancar_fila(P.ler_fila(self.URLS, "s", enviar_fn=sf2)["itens"], self.URLS, "s", enviar_fn=sf2)
        self.assertEqual({u: [l["G"] for l in ls] for u, ls in sf2.lancadas.items()}, {"v": ["Plessim"], "p": [""]})

    def test_resumo_do_item(self):
        txt = P.resumo_do_item({"linha": self._l(1.83), "destinos": ["VIP", "Free"]})
        self.assertEqual(txt, "LOL · 15/01 · Team Vitality x GiantX · Mapa 1 · Over Torre 11,5 · 1,83 · Stake → VIP, Free")


class TestDataDoJogoDaLista(unittest.TestCase):
    def test_clique_na_lista_guarda_a_data(self):
        from datetime import datetime
        from app_core import gaveta_jogos_core as G
        ss = {}
        g = {"id": "x", "casa": "Team Vitality", "fora": "GIANTX", "bo": 3, "quando": datetime(2027, 1, 15, 13, 0)}
        G.abrir_jogo_da_lista(ss, g, "Team Vitality", "GiantX", ["Team Vitality", "GiantX"])
        self.assertEqual(ss["_jogo_da_lista"], {"times": ["GiantX", "Team Vitality"], "data": "2027-01-15"})


if __name__ == "__main__":
    unittest.main()
