# -*- coding: utf-8 -*-
"""Planilhar pelo Resumo, no app inteiro (22/12/2026): abre o confronto, vai em Analise de Linha (Consistencia) > Resumo,
escolhe a pick, poe a odd e a casa e planilha -- numa planilha FALSA local (nunca nas dele)."""
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from app_core.streamlit_apptest_core import new_apptest_for_file, quiet_streamlit_bare_mode_warnings, run_apptest_quiet

RECEBIDOS = []
FILA = {}
_ENTRADA = "gabinete_dota_app.py" if (Path(__file__).resolve().parents[2] / "dota_paths.py").exists() else "plays_app.py"


class _Falsa(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        corpo = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
        RECEBIDOS.append(corpo)
        if corpo.get("acao") == "casas":   # a aba Casas da planilha falsa
            resp = {"ok": True, "casas": ["Stake", "Casa Da Planilha"]}
        elif str(corpo.get("acao")).startswith("fila_"):   # fila nas Propriedades do script falso
            if corpo["acao"] == "fila_por":
                FILA[corpo["item"]["id"]] = corpo["item"]
            if corpo["acao"] == "fila_tirar":
                for i in corpo["ids"]:
                    FILA.pop(i, None)
            resp = {"ok": True, "fila": len(FILA), "itens": list(FILA.values())}
        elif corpo.get("acao") == "lancar" and len(corpo.get("linhas") or []) > 1:
            resp = {"ok": True, "feitos": [{"ok": True, "aba": "01", "linha": 8 + i} for i in range(len(corpo["linhas"]))]}
        else:
            resp = {"ok": True, "planilha": "Falsa", "feitos": [{"ok": True, "aba": "01", "linha": 8}]}
        dado = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(dado)))
        self.end_headers()
        self.wfile.write(dado)

    def log_message(self, *a):  # silencio
        pass


_FILHO = "GABINETE_TESTE_PLANILHAR_FILHO"


class TestPlanilharPeloResumo(unittest.TestCase):
    """Roda num PROCESSO SEPARADO: subir o app inteiro (no Dota, o dota_overrides troca rotulos e
    registros globais) contaminava os testes que vinham depois na mesma suite (CI 22/12/2026)."""

    def test_resumo_planilha_a_pick_escolhida(self):
        if os.environ.get(_FILHO) != "1":
            import subprocess
            import sys
            raiz = Path(__file__).resolve().parents[2]
            env = {**os.environ, _FILHO: "1",
                   "PYTHONPATH": str(raiz) + os.pathsep + os.environ.get("PYTHONPATH", "")}
            r = subprocess.run([sys.executable, str(Path(__file__).resolve())], cwd=str(raiz), env=env,
                               capture_output=True, text=True, timeout=900)
            self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-3000:])
            return
        self._fluxo()

    def _fluxo(self):
        quiet_streamlit_bare_mode_warnings()
        srv = HTTPServer(("127.0.0.1", 0), _Falsa)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}/exec"
        antes = os.environ.get("GABINETE_VIEWER")
        os.environ["GABINETE_VIEWER"] = "1"
        self.addCleanup(lambda: os.environ.pop("GABINETE_VIEWER", None) if antes is None
                        else os.environ.__setitem__("GABINETE_VIEWER", antes))
        try:
            import app_core.gaveta_jogos_core as G
        except Exception:
            self.skipTest("sem gaveta de jogos")
        at = new_apptest_for_file(_ENTRADA)
        at.secrets["planilhar"] = {"senha": "teste", "VIP": url}
        run_apptest_quiet(at, 600)
        times = {str(o) for s in at.selectbox if s.key in ("teamA", "teamB") for o in s.options}
        par = next((p for p in (("T1", "Gen.G"), ("Team Spirit", "PVISION"), ("Team Liquid", "Tundra Esports"))
                    if set(p) <= times), None)
        if par is None:
            self.skipTest("base sem os times do teste")
        G.abrir_confronto(at.session_state, par[0], par[1], 3)
        at.session_state["consistency_market_tab"] = "Resumo"
        run_apptest_quiet(at, 600)
        aba = [t.label for t in at.tabs if "Consist" in t.label or "lise de Linha" in t.label]
        if aba:
            at.session_state["abas_principais"] = aba[0]
            run_apptest_quiet(at, 600)
        picks = [s for s in at.selectbox if str(s.key or "").startswith("plres_") and s.key.endswith("_pick")]
        if not picks:
            self.skipTest("Resumo sem picks neste recorte")
        k = picks[0].key[:-len("_pick")]
        sb_casa = at.selectbox(key=f"{k}_casa")
        self.assertIn("Casa Da Planilha", sb_casa.options)   # veio da aba Casas da planilha
        self.assertIn("Polymarket", sb_casa.options)         # base
        sb_casa.set_value("Casa Da Planilha")   # (casa digitada: AppTest nao digita; ver TestCampoCasa)
        odd_box = [t for t in at.text_input if str(t.key or "").startswith(f"{k}_odd_")][0]
        odd_box.set_value("1,83")
        run_apptest_quiet(at, 600)
        at.checkbox(key=f"{k}_dest_VIP").check()
        run_apptest_quiet(at, 600)
        bt = at.button(key=f"{k}_btn")
        self.assertFalse(bt.disabled)
        bt.click()
        run_apptest_quiet(at, 600)
        self.assertEqual(len(at.exception), 0, at.exception)
        acoes = [c["acao"] for c in RECEBIDOS]
        self.assertEqual((acoes.count("casas"), acoes.count("lancar")), (1, 1))   # lista lida 1x por sessao
        corpo = [c for c in RECEBIDOS if c["acao"] == "lancar"][-1]
        self.assertEqual((corpo["senha"], corpo["acao"]), ("teste", "lancar"))
        linha = corpo["linhas"][0]
        self.assertEqual((linha["D"], linha["E"], linha["T"], linha["Z"], linha["O"]), (par[0], par[1], 1.83, "Casa Da Planilha", "Pré"))
        self.assertTrue(linha["H"])
        self.assertTrue(any("VIP: lançada na aba 01, linha 8" in s.value for s in at.success))

        # Fila: poe esta e mais uma (outra odd), depois "Lancar tudo" manda as 2 num POST so
        RECEBIDOS.clear()
        at.button(key=f"{k}_fila").click()
        run_apptest_quiet(at, 600)
        odd_box = [t for t in at.text_input if str(t.key or "").startswith(f"{k}_odd_")][0]
        odd_box.set_value("2,05")
        run_apptest_quiet(at, 600)
        at.button(key=f"{k}_fila").click()
        run_apptest_quiet(at, 600)
        self.assertEqual(len(FILA), 2)
        self.assertTrue(any("Na fila (2)" in s.value for s in at.success))
        self.assertTrue(any("Fila: 2 aposta(s)" in m.value for m in at.markdown))
        at.button(key=f"{k}_flancar").click()
        run_apptest_quiet(at, 600)
        self.assertEqual(len(at.exception), 0, at.exception)
        lanc = [c for c in RECEBIDOS if c["acao"] == "lancar"]
        self.assertEqual(len(lanc), 1)
        self.assertEqual(sorted(l["T"] for l in lanc[0]["linhas"]), [1.83, 2.05])
        self.assertEqual(FILA, {})
        self.assertTrue(any("2 aposta(s) lançada(s)" in s.value for s in at.success))
        self.assertTrue(any("Fila: 0 aposta(s)" in m.value for m in at.markdown))


if __name__ == "__main__":
    unittest.main()
