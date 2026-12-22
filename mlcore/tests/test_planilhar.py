# -*- coding: utf-8 -*-
"""Planilhar (22/12/2026): a aposta vira a linha da planilha dele, no formato VIP_PLESSIM_TIPS."""
import json
import unittest

from app_core import planilhar_core as P

JOGO = {"liga": "LCK", "casa": "T1", "fora": "Gen.G", "inicio_utc": "2027-01-16T01:00:00Z"}


def _x(**k):
    return {**JOGO, **k}


class TestLinha(unittest.TestCase):
    def test_vencedor_da_serie(self):
        l = P.linha_da_planilha(_x(mercado="Vencedor - serie", tipo="moneyline", periodo=0, lado="home",
                                   odd_casa=1.85), esporte="LOL")
        self.assertEqual((l["A"], l["B"], l["C"], l["D"], l["E"]), ("2027-01-15", "LOL", "LCK", "T1", "Gen.G"))
        self.assertEqual((l["F"], l["H"], l["I"], l["J"], l["O"], l["T"]), ("Serie", "ML", "", "T1", "Pré", 1.85))

    def test_handicap_e_total_de_kills_por_mapa(self):
        h = P.linha_da_planilha(_x(mercado="Handicap - Kills - mapa 2", tipo="spread", periodo=2,
                                   lado="away", pontos=-6.5, unidade="Kills"), esporte="LOL")
        self.assertEqual((h["F"], h["H"], h["I"], h["J"]), ("Mapa 2", "Handicap Kill", -6.5, "Gen.G"))
        t = P.linha_da_planilha(_x(mercado="Total - Kills - mapa 1", tipo="total", periodo=1, lado="under",
                                   pontos=27.5, unidade="Kills"), esporte="LOL")
        self.assertEqual((t["F"], t["H"], t["I"], t["J"]), ("Mapa 1", "Under Kill", 27.5, ""))
        tt = P.linha_da_planilha(_x(mercado="Total do time - Kills - mapa 1", tipo="team_total", periodo=1,
                                    lado="over", time="home", pontos=14.5, unidade="Kills"), esporte="LOL")
        self.assertEqual((tt["H"], tt["J"]), ("Time Over Kill", "T1"))

    def test_handicap_de_mapas_e_dota(self):
        h = P.linha_da_planilha(_x(mercado="Handicap - serie", tipo="spread", periodo=0, lado="home",
                                   pontos=-1.5), esporte="LOL")
        self.assertEqual((h["F"], h["H"], h["I"]), ("Serie", "Handicap Mapa", -1.5))
        r = P.linha_da_planilha(_x(mercado="(Map 1) 1st Roshan", tipo="moneyline", periodo=1, lado="home"),
                                esporte="DOTA2")
        self.assertEqual(r["H"], "Primeiro Roshan")
        b = P.linha_da_planilha(_x(mercado="(Map 1) Total Barons Killed", tipo="total", periodo=1,
                                   lado="over", pontos=1.5), esporte="LOL")
        self.assertEqual(b["H"], "Over Baron")

    def test_liga_e_nome_do_time(self):
        self.assertEqual(P.liga_da_planilha("World Championship"), "WORLDS")
        self.assertEqual(P.liga_da_planilha("LCK Challengers League"), "LCK CL")
        self.assertEqual(P.liga_da_planilha("Liga Nova"), "Liga Nova")
        l = P.linha_da_planilha(_x(mercado="Vencedor - serie", tipo="moneyline", lado="home", casa="Bilibili"),
                                esporte="LOL", nome_do_time=lambda t: {"Bilibili": "Bilibili Gaming"}.get(t, t))
        self.assertEqual((l["D"], l["J"]), ("Bilibili Gaming", "Bilibili Gaming"))


class TestOdd(unittest.TestCase):
    def test_odd_como_ele_digita(self):
        self.assertEqual(P.odd_digitada("1,768"), 1.768)
        self.assertEqual(P.odd_digitada(" 1.85 "), 1.85)
        self.assertEqual(P.odd_digitada("2"), 2.0)
        for ruim in ("", "abc", "0,9", "1", None):
            self.assertIsNone(P.odd_digitada(ruim))


class TestEnvio(unittest.TestCase):
    def test_so_destino_com_endereco_e_senha_vai_junto(self):
        seg = {"planilhar": {"senha": "s", "VIP": "https://a/exec", "Free": "", "Pessoal": "http://x"}}
        urls = P.destinos_configurados(seg)
        self.assertEqual(urls, {"VIP": "https://a/exec"})
        vistos = []
        res = P.planilhar({"A": "2027-01-15"}, ["VIP", "Pessoal"], urls, P.senha(seg),
                          enviar_fn=lambda u, c: vistos.append((u, c)) or {"ok": True})
        self.assertEqual(vistos[0][1]["senha"], "s")
        self.assertTrue(res["VIP"]["ok"])
        self.assertFalse(res["Pessoal"]["ok"])
        self.assertEqual(P.destinos_configurados({}), {})

    def test_forcar_so_quando_ele_confirma(self):
        vistos = []
        f = lambda u, c: vistos.append(c) or {"ok": True}
        P.planilhar({"A": "2027-01-15"}, ["VIP"], {"VIP": "https://a"}, "s", enviar_fn=f)
        P.planilhar({"A": "2027-01-15"}, ["VIP"], {"VIP": "https://a"}, "s", enviar_fn=f, forcar=True)
        self.assertNotIn("forcar", vistos[0]["linhas"][0])
        self.assertTrue(vistos[1]["linhas"][0]["forcar"])

    def test_enviar_nunca_levanta(self):
        def quebra(*a, **k):
            raise OSError("sem rede")
        self.assertFalse(P.enviar("https://a", {}, abrir=quebra)["ok"])

        class R:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return json.dumps({"ok": True, "feitos": [{"ok": True}]}).encode()
        self.assertTrue(P.enviar("https://a", {}, abrir=lambda *a, **k: R())["ok"])
