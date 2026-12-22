# -*- coding: utf-8 -*-
"""A GAVETA DE JOGOS da aba "Modelo x Mercado" (24/10/2026).

Pedido dele: "ao inves de eu selecionar o jogo e ir para ele, de forma
unitaria, ser uma especie de gaveta, como se fosse uma aba do google, onde eu
clico no jogo que foi achado e ele me mostra as estatisticas tanto das casas
(poly + pinnacle) quanto as analises de linha ... e uma para eu escolher os
dois times, sendo separado por dia".

O DESENHO:
  - DIAS como abas (Hoje, Amanha, ...), pelo horario de Brasilia;
  - dentro do dia, um botao por JOGO achado (Pinnacle e/ou Polymarket), em
    ordem de horario -- as "abas do navegador";
  - montar o confronto na mao e nas caixas Time 1 / Time 2 da tela (o "+ Escolher
    times" daqui saiu em 21/12/2026: fazia a mesma coisa).
Clicar num jogo ABRE o confronto (o mesmo caminho do "Analisar confronto" da
agenda): o modelo completo so e calculado para o confronto aberto, entao a
gaveta troca o confronto e o app recalcula. Leva alguns segundos por clique.

Este modulo tem as contas puras (agrupar, rotular) e o desenho do seletor.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional

_DIAS_SEMANA = ("seg", "ter", "qua", "qui", "sex", "sab", "dom")


def _br(iso: Any) -> Optional[datetime]:
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00").replace(" ", "T"))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (dt.astimezone(timezone.utc) - timedelta(hours=3)).replace(tzinfo=None)


def rotulo_do_dia(d: date, hoje: date) -> str:
    if d == hoje:
        return "Hoje {:%d/%m}".format(d)
    if d == hoje + timedelta(days=1):
        return "Amanha {:%d/%m}".format(d)
    return "{} {:%d/%m}".format(_DIAS_SEMANA[d.weekday()], d)


def _chave_nome(n: str) -> str:
    from app_core.schedule_import_core import normalize_schedule_team_key
    return normalize_schedule_team_key(str(n or ""))


def _parecido(a: Any, b: Any) -> bool:
    ka, kb = _chave_nome(a), _chave_nome(b)
    return bool(ka and kb) and (ka == kb or ka in kb or kb in ka)


def _mesmo_par(a1: Any, b1: Any, a2: Any, b2: Any) -> bool:
    return (_parecido(a1, a2) and _parecido(b1, b2)) or (_parecido(a1, b2) and _parecido(b1, a2))


JANELA_MESMO_JOGO_S = 3 * 3600
ATRASO_PINNACLE = timedelta(minutes=15)


def _par_resolvido(resolver: Optional[Callable[[str], str]], a1: Any, b1: Any, a2: Any, b2: Any) -> bool:
    """O mesmo confronto pelos nomes ja casados com o time da base (16/11/2026: a Pinnacle diz
    "PVISION x Spirit" e a Polymarket "PARIVISION x Team Spirit" -- o mesmo jogo aparecia duas
    vezes na gaveta). Sem resolvedor, ou nome que nao casa, vale so a comparacao dos nomes crus."""
    if _mesmo_par(a1, b1, a2, b2):
        return True
    if resolver is None:
        return False
    try:
        r = [resolver(str(x or "")) for x in (a1, b1, a2, b2)]
    except Exception:
        return False
    if not all(r) or r[0] == r[1]:
        return False
    return {r[0], r[1]} == {r[2], r[3]}


def _com_memoria(resolver: Optional[Callable[[str], str]]) -> Optional[Callable[[str], str]]:
    """O mesmo resolvedor, sem refazer nome repetido no mesmo desenho da tela (20/12/2026: a gaveta
    perguntava ~900 vezes por ~150 nomes, 12 s por confronto aberto no Dota)."""
    if resolver is None:
        return None
    vistos: Dict[str, str] = {}

    def _r(nome: str) -> str:
        if nome not in vistos:
            vistos[nome] = resolver(nome)
        return vistos[nome]
    return _r


def jogos_da_gaveta(odds: Mapping[str, Any], poly: Mapping[str, Any],
                    agenda: Optional[Mapping[str, Any]] = None,
                    resolver: Optional[Callable[[str], str]] = None) -> List[Dict[str, Any]]:
    """Os jogos da Pinnacle e os da Polymarket que a Pinnacle nao tem, com
    data/hora de Brasilia. Pura.

    O HORARIO (25/10/2026): as fontes discordam. Medido no Mundial:
      - agenda oficial (lolesports): CFO x T1 14:00;
      - Pinnacle: 15 min DEPOIS do inicio em todos os jogos (e a hora em que
        ela fecha a aposta) -- menos 15 min, bate com a agenda;
      - Polymarket: as vezes 1 h ou mais fora (T1 x CFO 15:00).
    Entao o MESMO JOGO e o mesmo par de nomes ate 3 h de distancia (antes era
    30 min e o jogo aparecia duas vezes), e a hora mostrada e a da agenda; sem
    ela, a da Pinnacle menos 15 min; so por ultimo a da Polymarket."""
    fora: List[Dict[str, Any]] = []
    for j in odds.get("jogos") or []:
        quando = _br(j.get("inicio_utc"))
        if quando is None:
            continue
        fora.append({"id": j.get("id"), "casa": str(j.get("casa") or ""), "fora": str(j.get("fora") or ""),
                     "liga": str(j.get("liga") or ""), "bo": j.get("bo"), "quando": quando - ATRASO_PINNACLE,
                     "fontes": ["Pinnacle"]})
    for p in poly.get("partidas") or []:
        quando = _br(p.get("inicio_utc"))
        if quando is None:
            continue
        igual = next((g for g in fora if "Pinnacle" in g["fontes"]
                      and abs((g["quando"] - quando).total_seconds()) <= JANELA_MESMO_JOGO_S
                      and _par_resolvido(resolver, g["casa"], g["fora"], p.get("time_a"), p.get("time_b"))), None)
        if igual is not None:
            if "Polymarket" not in igual["fontes"]:
                igual["fontes"].append("Polymarket")
            continue
        fora.append({"id": "poly:" + str(p.get("evento") or ""), "casa": str(p.get("time_a") or ""),
                     "fora": str(p.get("time_b") or ""), "liga": str(p.get("torneio") or ""),
                     "bo": p.get("bo"), "quando": quando, "fontes": ["Polymarket"]})
    for a in (agenda or {}).get("jogos") or []:
        oficial = _br(a.get("inicio_utc"))
        if oficial is None:
            continue
        achou = False
        for g in fora:
            if (abs((g["quando"] - oficial).total_seconds()) <= JANELA_MESMO_JOGO_S
                    and _par_resolvido(resolver, g["casa"], g["fora"], a.get("teamA_raw"), a.get("teamB_raw"))):
                g["quando"] = oficial
                achou = True
        # 17/11/2026 (REGRA: jogo nunca falta): jogo da agenda que nenhuma casa abriu ainda entra
        # na lista do mesmo jeito ("sem odd ainda"). Antes so corrigia a hora e o jogo sumia --
        # no Dota, sem agenda, a European Pro League 41 inteira nao aparecia.
        if not achou and a.get("teamA_raw") and a.get("teamB_raw"):
            fora.append({"id": "agenda:{}|{}|{}".format(a.get("teamA_raw"), a.get("teamB_raw"), a.get("inicio_utc")),
                         "casa": str(a.get("teamA_raw") or ""), "fora": str(a.get("teamB_raw") or ""),
                         "liga": str(a.get("league") or ""), "bo": a.get("bo"), "quando": oficial,
                         "fontes": ["Agenda"]})
    return sorted(fora, key=lambda g: g["quando"])


def por_dia(jogos: List[Mapping[str, Any]], hoje: Optional[date] = None) -> Dict[str, List[Mapping[str, Any]]]:
    hoje = hoje or (datetime.now(timezone.utc) - timedelta(hours=3)).date()
    dias: Dict[str, List[Mapping[str, Any]]] = {}
    for g in jogos:
        dias.setdefault(rotulo_do_dia(g["quando"].date(), hoje), []).append(g)
    return dias


def rotulo_do_jogo(g: Mapping[str, Any]) -> str:
    return "{:%H:%M}   {}  x  {}".format(g["quando"], g["casa"], g["fora"])


def _agenda() -> Dict[str, Any]:
    """LoL: agenda oficial (agenda_coletada.json, lolesports). Dota: agenda da Liquipedia
    (agenda_dota.json, tools/agenda_dota.py, desde 17/11/2026), no mesmo formato."""
    import json
    from pathlib import Path
    raiz = Path(__file__).resolve().parents[1]
    try:
        if (raiz / "dota_paths.py").exists():
            d = json.loads((raiz / "agenda_dota.json").read_text(encoding="utf-8")) or {}
            return {"gerado_em": d.get("coletado_em"),
                    "jogos": [{"teamA_raw": j.get("time_a"), "teamB_raw": j.get("time_b"),
                               "inicio_utc": str(j.get("inicio_utc") or "").replace(" ", "T").replace("+00", "Z"),
                               "league": j.get("pagina", "").replace("/", " ") or j.get("torneio"), "bo": j.get("bo")}
                              for j in d.get("partidas") or []]}
        return json.loads((raiz / "agenda_coletada.json").read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        return {}


# AS ABAS (25/10/2026, ele: "esta horrivel o design"). Por baixo continua o
# st.radio (o unico seletor que o testador do Streamlit reroda), mas com cara
# de abas: sem a bolinha, cada opcao vira uma ficha no tema da Linha justa
# (azul-petroleo #2daac4 no selecionado). Os seletores pegam o container pela
# chave (st-key-...), entao nao vazam para outros radios do app.
CSS_GAVETA = """
<style>
.st-key-gaveta_dias div[role="radiogroup"], .st-key-gaveta_jogos div[role="radiogroup"],
.st-key-gaveta_jogos_sem_aberto div[role="radiogroup"] { gap: 8px; flex-wrap: wrap; }
.st-key-gaveta_dias label, .st-key-gaveta_jogos label, .st-key-gaveta_jogos_sem_aberto label {
  margin: 0 !important; padding: 7px 14px; border-radius: 10px; cursor: pointer;
  border: 1px solid rgba(128,128,128,0.35); background: rgba(128,128,128,0.06);
  transition: border-color .12s, background .12s; }
.st-key-gaveta_dias label > div:first-child, .st-key-gaveta_jogos label > div:first-child,
.st-key-gaveta_jogos_sem_aberto label > div:first-child { display: none; }
/* 22/12/2026: no 1.69 o 1o filho do label e o input escondido; a bolinha fica
   em label > div > div (a que nao e o texto). Esconde a bolinha nas duas versoes. */
.st-key-gaveta_dias label > div > div:first-child:not([data-testid]),
.st-key-gaveta_jogos label > div > div:first-child:not([data-testid]),
.st-key-gaveta_jogos_sem_aberto label > div > div:first-child:not([data-testid]) { display: none; }
.st-key-gaveta_dias label p, .st-key-gaveta_jogos label p, .st-key-gaveta_jogos_sem_aberto label p {
  font-size: 13.5px; font-weight: 600; white-space: pre; }
.st-key-gaveta_dias label:hover, .st-key-gaveta_jogos label:hover,
.st-key-gaveta_jogos_sem_aberto label:hover { border-color: rgba(45,170,196,0.55); }
.st-key-gaveta_dias label:has(input:checked), .st-key-gaveta_jogos label:has(input:checked),
.st-key-gaveta_jogos_sem_aberto label:has(input:checked) {
  border-color: #2daac4; background: rgba(45,170,196,0.16); }
.st-key-gaveta_dias label:has(input:checked) p, .st-key-gaveta_jogos label:has(input:checked) p { color: #2daac4; }
.st-key-gaveta_dias { border-bottom: 1px solid rgba(128,128,128,0.25); padding-bottom: 8px; margin-bottom: 4px; }
/* 22/12/2026: no Streamlit 1.69 cada opcao fica numa caixa propria, e a regra antiga (primeiro label de cada tipo) escondia
   TODOS os jogos (lista vazia). Esconde so a 1a opcao do grupo ("(nenhum aberto)"), nas duas versoes. */
.st-key-gaveta_jogos_sem_aberto div[role="radiogroup"] > :first-child { display: none; }
/* celular: jogo com nome longo (ligas do Dota) quebra linha em vez de sair da tela */
@media (max-width: 640px) {
  .st-key-gaveta_jogos label, .st-key-gaveta_jogos_sem_aberto label { max-width: 100%; }
  .st-key-gaveta_jogos label p, .st-key-gaveta_jogos_sem_aberto label p { white-space: pre-wrap; }
}
</style>
"""


def e_o_confronto_aberto(g: Mapping[str, Any], confronto: Mapping[str, Any],
                         resolver: Optional[Callable[[str], str]]) -> bool:
    def _r(n):
        try:
            return (resolver(n) if resolver else n) or n
        except Exception:
            return n
    a, b = str(confronto.get("teamA") or ""), str(confronto.get("teamB") or "")
    if not (a and b):
        return False
    par = {_chave_nome(_r(g["casa"])), _chave_nome(_r(g["fora"]))}
    return par == {_chave_nome(a), _chave_nome(b)}


def abrir_confronto(session_state: Any, time_a: str, time_b: str, bo: Any) -> None:
    """O mesmo caminho do botao "Analisar confronto" da agenda."""
    from app_core.flow_runtime_core import set_pending_auto_analyze, set_pending_load
    try:
        bo_i = int(bo or 1)
    except (TypeError, ValueError):
        bo_i = 1
    set_pending_load(session_state, {"_reset_flow": True, "teamA": time_a, "teamB": time_b,
                                     "bo": bo_i if bo_i in (1, 3, 5) else 1})
    set_pending_auto_analyze(session_state, {"lines": {}})


def abrir_jogo_da_lista(session_state: Any, g: Mapping[str, Any], a: str, b: str, times: List[str]) -> None:
    """Clique num jogo. Os dois nomes casaram: abre analisado. Se nao, faz o que so o painel antigo
    ("Selecionar jogo salvo") fazia: tenta o outro lado pela liga do que casou e, no que faltar, a tela
    pergunta qual time e e guarda o apelido (matchup_selection_core). 21/12/2026."""
    from app_core.flow_runtime_core import set_pending_load
    from app_core.matchup_selection_core import set_pending_unresolved
    set_pending_unresolved(session_state, [])
    session_state["_casados_sozinhos"] = []
    # 22/12/2026: a data do jogo clicado vai para o Planilhar do Resumo (la nao ha horario do jogo)
    session_state["_jogo_da_lista"] = {"times": sorted([str(a or g.get("casa") or ""), str(b or g.get("fora") or "")]),
                                       "data": g["quando"].strftime("%Y-%m-%d") if hasattr(g.get("quando"), "strftime")
                                       else ""}
    if a and b:
        abrir_confronto(session_state, a, b, g.get("bo"))
        return
    auto: List[Any] = []
    try:
        from app_core.casar_time_core import completar_par
        a, b, auto = completar_par(g["casa"], a, g["fora"], b, list(times),
                                   session_state.get("_ligas_por_time") or {},
                                   session_state.get("_ultimo_jogo_por_time") or {})
    except Exception:  # noqa: BLE001 -- sem o palpite, a tela pergunta
        auto = []
    session_state["_casados_sozinhos"] = list(auto)
    set_pending_unresolved(session_state, [(r, n) for r, n, t in (("Time 1", g["casa"], a), ("Time 2", g["fora"], b))
                                           if not t])
    session_state["_agenda_liga_do_jogo"] = str(g.get("liga") or "").strip()
    try:
        bo = int(g.get("bo") or 1)
    except (TypeError, ValueError):
        bo = 1
    pedido: Dict[str, Any] = {"_reset_flow": True, "bo": bo if bo in (1, 3, 5) else 1}
    if a:
        pedido["teamA"] = a
    if b:
        pedido["teamB"] = b
    set_pending_load(session_state, pedido)


def aviso_agenda_velha(agenda: Mapping[str, Any], limite_h: float = 24.0) -> str:
    """Calendario parado oferece os jogos de ontem sem dizer nada: o aviso mora onde os jogos aparecem.
    (Vivia no "Selecionar jogo salvo", que saiu em 21/12/2026.) Sem data de coleta nao afirma nada."""
    from app_core.agenda_coletada_core import _idade_em_horas
    h = _idade_em_horas(agenda.get("gerado_em"))
    if h is None or h <= limite_h:
        return ""
    return ("A coleta do calendario tem {:.0f} horas: alguma corrida do robo falhou e pode faltar "
            "jogo novo aqui.").format(h)


def render_gaveta(st: Any, *, odds: Mapping[str, Any], poly: Mapping[str, Any],
                  confronto: Mapping[str, Any], resolver: Optional[Callable[[str], str]],
                  times: List[str]) -> Optional[Mapping[str, Any]]:
    """Desenha dias + jogos. Devolve o jogo da gaveta que esta aberto (ou None)."""
    ss = st.session_state
    resolver = _com_memoria(resolver)
    st.markdown(CSS_GAVETA, unsafe_allow_html=True)
    dias = por_dia(jogos_da_gaveta(odds, poly, _agenda(), resolver))
    if not dias:
        st.caption("Nenhum jogo na agenda nem nas casas agora.")
    rotulos_dias = list(dias)
    aberto_dia, aberto_jogo = None, None
    for d, gs in dias.items():
        for g in gs:
            if e_o_confronto_aberto(g, confronto, resolver):
                aberto_dia, aberto_jogo = d, g
    if rotulos_dias:
        # radio horizontal, nao segmented_control/pills: o testador do Streamlit
        # (AppTest 1.52) nao reroda tela com pills de valor unico -- e sem
        # teste o "clicar abre o jogo" ficaria sem prova.
        _i_dia = rotulos_dias.index(aberto_dia) if aberto_dia in rotulos_dias else 0
        with st.container(key="gaveta_dias"):
            dia = st.radio("Dia", rotulos_dias, index=_i_dia, horizontal=True,
                           key="gaveta_dia_" + "|".join(rotulos_dias), label_visibility="collapsed")
        dia = dia or rotulos_dias[_i_dia]
        jogos = dias.get(dia) or []
    else:
        jogos = []

    if not jogos:
        return aberto_jogo
    opcoes = [str(g["id"]) for g in jogos]
    nomes = {str(g["id"]): rotulo_do_jogo(g) for g in jogos}
    por_id = {str(g["id"]): g for g in jogos}
    atual = str(aberto_jogo["id"]) if aberto_jogo and str(aberto_jogo["id"]) in opcoes else None
    chave = "gaveta_jogo_" + str(dia if rotulos_dias else "") + "_g" + str(ss.get("_gaveta_geracao") or 0)

    def _ao_trocar():
        esc = ss.get(chave)
        g = por_id.get(str(esc))
        if not g:
            return
        # 23/11/2026 (bug reportado): clicar "Trocar confronto" com o app ainda
        # calculando fazia o navegador reenviar o jogo da lista; o confronto
        # reabria do zero e o clique no Trocar se perdia. Jogo ja aberto: nada.
        if ss.get("flow_stage") in ("lines", "results") and e_o_confronto_aberto(
                g, {"teamA": ss.get("teamA"), "teamB": ss.get("teamB")}, resolver):
            return
        a = resolver(g["casa"]) if resolver else g["casa"]
        b = resolver(g["fora"]) if resolver else g["fora"]
        abrir_jogo_da_lista(ss, g, a if a in times else "", b if b in times else "", times)

    _sem = "__nenhum__"
    _opcoes_r = ([] if atual else [_sem]) + opcoes
    nomes[_sem] = "(nenhum aberto)"
    with st.container(key="gaveta_jogos_sem_aberto" if not atual else "gaveta_jogos"):
        escolha = st.radio("Jogos", _opcoes_r, index=_opcoes_r.index(atual) if atual else 0,
                           format_func=lambda k: nomes.get(k, k), key=chave, horizontal=True,
                           on_change=_ao_trocar, label_visibility="collapsed")
    escolhido = por_id.get(str(escolha))
    # sem "Abrindo..." quando o nome nao casou: a tela dizia as duas coisas (27/10/2026)
    if escolhido and not ss.get("_agenda_times_nao_resolvidos") and not e_o_confronto_aberto(escolhido, confronto, resolver):
        st.info("Abrindo {} x {}...".format(escolhido["casa"], escolhido["fora"]))
    return aberto_jogo


def resolver_padrao(times: List[str], raiz: Any = None) -> Callable[[str], str]:
    """Nome da casa -> time do CSV, pelos apelidos salvos e pelo nome
    normalizado. Para a tela inicial, que roda antes do resolver do app."""
    import json
    from pathlib import Path
    from app_core.schedule_import_core import resolve_schedule_team
    base = Path(raiz) if raiz else Path(__file__).resolve().parents[1]
    try:
        apelidos = json.loads((base / "user_team_aliases.json").read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        apelidos = {}
    lista = [str(x) for x in times or []]

    def _r(nome: str) -> str:
        time, ok = resolve_schedule_team(str(nome or ""), lista, apelidos)
        return time if ok else ""
    return _r


def render_gaveta_inicial(st: Any, *, raiz: Any, times: List[str]) -> None:
    """A gaveta na tela inicial (antes de qualquer confronto): clicar num jogo
    ja abre o confronto analisado e leva para o resto do app (24/10/2026)."""
    from pathlib import Path
    from app_core.mercado_vencedor_core import carregar_polymarket
    from app_core.odds_coletadas_core import carregar_odds_coletadas
    odds = carregar_odds_coletadas(Path(raiz))
    poly = carregar_polymarket(Path(raiz))
    st.markdown("#### Jogos encontrados")
    st.caption("Clique num jogo para abrir o confronto, ou escolha os times acima.")
    velha = aviso_agenda_velha(_agenda())
    if velha:
        st.warning(velha)
    render_gaveta(st, odds={} if odds.get("motivo") else odds, poly=poly, confronto={},
                  resolver=resolver_padrao(times, raiz), times=list(times or []))


def jogo_aberto(odds: Mapping[str, Any], poly: Mapping[str, Any], confronto: Mapping[str, Any],
                resolver: Optional[Callable[[str], str]]) -> Optional[Mapping[str, Any]]:
    """O jogo das casas que e o confronto aberto (sem desenhar nada)."""
    for g in jogos_da_gaveta(odds, poly, _agenda(), resolver):
        if e_o_confronto_aberto(g, confronto, resolver):
            return g
    return None


def render_gaveta_topo(st: Any, *, raiz: Any, times: List[str], confronto: Mapping[str, Any]) -> None:
    """A gaveta no topo da tela do confronto (25/10/2026, ele: "seria
    interessante nessa tela ter alguma coisa que eu consiga voltar para
    selecionar os outros jogos/times"). O jogo aberto fica destacado; clicar
    em outro troca o confronto."""
    from pathlib import Path
    from app_core.mercado_vencedor_core import carregar_polymarket
    from app_core.odds_coletadas_core import carregar_odds_coletadas
    odds = carregar_odds_coletadas(Path(raiz))
    poly = carregar_polymarket(Path(raiz))
    render_gaveta(st, odds={} if odds.get("motivo") else odds, poly=poly, confronto=confronto,
                  resolver=resolver_padrao(times, raiz), times=list(times or []))
