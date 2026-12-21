# -*- coding: utf-8 -*-
"""O segundo confronto da sessao nao pode usar os jogadores do primeiro (20/12/2026).

Medido no app: T1 x Gen.G e depois Invictus x WE dava Invictus 62,1% (com os jogadores da T1);
o mesmo confronto aberto numa sessao limpa dava 64,9%. Trocar a ordem dos times mudava o %."""
import pandas as pd

from app_core import lineup_state as L
from app_core.lineup_runtime_core import autofill_lineup_state

ROTAS = L.POS_CANON_ML


def _abrir(ss, a, b):
    """O que a Visao Geral faz ao abrir um confronto: carregar o salvo e preencher o que falta."""
    chave = L.lineup_key("", a, b)
    if L.get_lineup_loaded_key(ss) != chave:
        L.load_lineup_for_matchup(ss, chave)
        L.set_lineup_loaded_key(ss, chave)
    autofill_lineup_state(
        session_state=ss, lineup_key=chave, do_auto=False, df_pr=pd.DataFrame({"x": [1]}), team_a=a, team_b=b,
        filters={}, league_fixed_value=None, pos_canon=list(L.POS_CANON), pos_canon_ml=list(ROTAS),
        safe_key_fn=L.safe_key,
        latest_lineup_for_team_fn=lambda df, t, *a, pos_list, **k: {p: f"{t}-{p}" for p in pos_list},
        save_lineup_for_matchup_fn=lambda k: L.save_lineup_for_matchup(ss, k))
    return [L.get_lineup_selected(ss, lado, mode="ml") for lado in "AB"]


def _de(t):
    return {p: f"{t}-{p}" for p in ROTAS}


def test_o_segundo_confronto_usa_os_jogadores_dele():
    ss = {}
    assert _abrir(ss, "T1", "Gen.G") == [_de("T1"), _de("Gen.G")]
    assert _abrir(ss, "Invictus", "WE") == [_de("Invictus"), _de("WE")]


def test_trocar_a_ordem_dos_times_troca_os_jogadores():
    ss = {}
    _abrir(ss, "Invictus", "WE")
    assert _abrir(ss, "WE", "Invictus") == [_de("WE"), _de("Invictus")]


def test_o_campo_da_tela_nao_devolve_o_jogador_do_confronto_anterior():
    """O campo (ui_*) guarda o proprio valor e reescreveria a escalacao nova com a velha."""
    ss = {}
    _abrir(ss, "T1", "Gen.G")
    campo = "ui_lineup_ml_A_" + L.safe_key(ROTAS[0])
    ss[campo] = "T1-" + ROTAS[0]
    _abrir(ss, "Invictus", "WE")
    assert campo not in ss


def test_correcao_manual_volta_quando_o_confronto_reabre():
    ss = {}
    _abrir(ss, "T1", "Gen.G")
    k = "lineup_ml_A_" + L.safe_key(ROTAS[0])
    ss[k] = "reserva"
    L.save_lineup_for_matchup(ss, "T1|Gen.G")
    _abrir(ss, "Invictus", "WE")
    _abrir(ss, "T1", "Gen.G")
    assert ss[k] == "reserva"


def test_voltar_ao_automatico_apaga_a_correcao():
    ss = {}
    _abrir(ss, "T1", "Gen.G")
    ss["lineup_ml_A_" + L.safe_key(ROTAS[0])] = "reserva"
    L.save_lineup_for_matchup(ss, "T1|Gen.G")
    L.esquecer_escalacao(ss, "T1|Gen.G")
    assert _abrir(ss, "T1", "Gen.G") == [_de("T1"), _de("Gen.G")]
