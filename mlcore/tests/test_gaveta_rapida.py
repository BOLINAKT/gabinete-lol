# -*- coding: utf-8 -*-
"""A gaveta de jogos nao pode refazer a normalizacao de nomes a cada clique (20/12/2026)."""
from app_core import gaveta_jogos_core as G
from app_core import schedule_import_core as S


def test_resolvedor_com_memoria_responde_igual_e_pergunta_uma_vez_por_nome():
    perguntas = []

    def cru(n):
        perguntas.append(n)
        return {"PVISION": "PARIVISION", "Spirit": "Team Spirit"}.get(n, "")
    r = G._com_memoria(cru)
    assert [r(n) for n in ("PVISION", "Spirit", "PVISION", "nada", "nada")] == [
        "PARIVISION", "Team Spirit", "PARIVISION", "", ""]
    assert perguntas == ["PVISION", "Spirit", "nada"]
    assert G._com_memoria(None) is None


def test_normalizacao_guardada_da_a_mesma_chave_que_a_conta_crua():
    crua = S.normalize_schedule_team_key.__wrapped__
    for n in ("LØS", "Team Spirit", "  OG  ", "Níðhöggr", "MOUZ", "9Pandas", "", None, "xG #123"):
        assert S.normalize_schedule_team_key(n) == crua(n) == S.normalize_schedule_team_key(n)


def test_a_memoria_guarda_a_base_inteira_de_times():
    assert S.normalize_schedule_team_key.cache_info().maxsize >= 20000


def test_troca_de_id_so_dos_dois_times_da_o_mesmo_que_filtrar_todos():
    """Na base de verdade: olhar so os times pedidos tem de achar exatamente os mesmos pares."""
    from pathlib import Path

    from app_core import identidade_time_core as I
    raiz = Path(__file__).resolve().parents[2]
    h = I.historico(raiz, "dota" if (raiz / "dota_paths.py").exists() else "lol")
    if not h:
        return
    todos = I.suspeitos_de_troca(h)
    alvos = [p["novo"] for p in todos[:5]] + [p["velho"] for p in todos[5:10]] + sorted(h)[:3]
    chave = lambda ps: sorted((p["velho"], p["novo"], p["comum"]) for p in ps)
    for t in alvos:
        assert chave(I.suspeitos_de_troca(h, so=[t, ""])) == chave(
            p for p in todos if t in (p["velho"], p["novo"]))
