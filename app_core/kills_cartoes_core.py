"""KILLS DE JOGADOR EM CARTOES, NO FIM DO CONFRONTO (11/12/2026). Arquivo IDENTICO no LoL e no Dota.

Ele (no CS, depois "faz o mesmo de kills no LoL e no Dota"): "como se fosse uma casa mesmo, vai aparecer ali o
nome do jogador, a linha embaixo, o over e o under do lado, e vai mostrar uma odd; a odd que for menor e a que eu
sei que tenho que entrar, e embaixo dessa, uma da casa em questao (Stake etc.)". E: "as kills sao por mapa".

Numeros: o MESMO motor da tabela de props da aba Players (player_props_confronto_core, medido no cego no LoL:
kills +0,028 de NLL sobre a media do recorte, internacionais +0,016 IC95 [+0,011; +0,021]). Kills POR MAPA (jogo):
fatia do jogador nas kills do time x ritmo do confronto x parte do time pela chance do mapa; binomial negativa
(tamanho 6). Nada novo de modelo aqui -- so a tela.

Dota (18/12/2026): o motor e outro, o medido no cego para o Dota (app_core/kills_jogadores_dota_core.py, binomial
de tamanho 3,52); render() recebe a projecao pronta (projecao=) e o tamanho (r_nb=). No LoL nada muda.
O duelo (quem mata mais) supoe os dois independentes: NAO foi medido (fica escrito na tela).
"""
from __future__ import annotations

import math
from html import escape
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

R_NB = 6.0          # o tamanho da binomial negativa do motor (player_props_confronto_core.TAMANHO_NB)
KMAX = 60
DESTAQUE = 1.72     # odd justa abaixo disso: estrela (regra dele, igual nos 3 apps)
DESCONFIA = 15.0    # vantagem acima disso (%): confira escalacao antes


# ----------------------------------------------------------------- contas (puras)
def nb_pmf(lam: float, r: float = R_NB, kmax: int = KMAX) -> List[float]:
    lam = max(1e-6, float(lam))
    p = r / (r + lam)
    out = [p ** r]
    for k in range(1, kmax + 1):
        out.append(out[-1] * (k - 1 + r) / k * (1 - p))
    s = sum(out)
    return [x / s for x in out]


def lados(lam: float, linha: float, r: float = R_NB) -> Tuple[float, float, float]:
    """(P over, P devolve, P under). Linha inteira: empate devolve."""
    pmf = nb_pmf(lam, r)
    k = math.floor(float(linha))
    if float(linha) == k:
        return sum(pmf[k + 1:]), (pmf[k] if 0 <= k < len(pmf) else 0.0), sum(pmf[:max(k, 0)])
    return sum(pmf[k + 1:]), 0.0, sum(pmf[:k + 1])


def linha_justa(lam: float, r: float = R_NB) -> float:
    """A linha .5 em que over e under ficam mais perto de 50%."""
    pmf = nb_pmf(lam, r)
    return min((k + 0.5 for k in range(KMAX)), key=lambda L: abs(sum(pmf[int(L) + 1:]) - 0.5))


def vantagem(p_ganha: float, p_devolve: float, odd: Optional[float]) -> Optional[float]:
    if not odd or odd <= 1:
        return None
    return p_ganha * odd + p_devolve - 1


def duelo(lam_a: float, lam_b: float, r: float = R_NB) -> Tuple[float, float, float]:
    """(A mata mais, empate, B mata mais), supondo independencia (NAO medido)."""
    pa, pb = nb_pmf(lam_a, r), nb_pmf(lam_b, r)
    acum_b = [0.0]
    for x in pb:
        acum_b.append(acum_b[-1] + x)
    ga = sum(pa[i] * acum_b[min(i, len(pb))] for i in range(len(pa)))
    em = sum(pa[i] * pb[i] for i in range(min(len(pa), len(pb))))
    return ga, em, max(0.0, 1 - ga - em)


def cartao(jogador: str, pos: str, lam: float, manual: Optional[Tuple[float, float, float]] = None,
           n: Optional[int] = None, r: float = R_NB) -> Dict[str, Any]:
    """Um cartao: linha (a da Stake digitada, senao a justa), odd justa de cada lado, o lado que entra (menor)
    e, se digitou, a odd da Stake com a vantagem."""
    L = float(manual[0]) if manual else linha_justa(lam, r)
    po, pdv, pu = lados(lam, L, r)
    out = {}
    for i, (nome, p) in enumerate((("Over", po), ("Under", pu))):
        sem = p / (1 - pdv) if pdv < 1 else p
        casa = None
        if manual and manual[1 + i] and manual[1 + i] > 1:
            casa = ("Stake", float(manual[1 + i]), vantagem(p, pdv, float(manual[1 + i])))
        out[nome] = {"justa": (1 / sem) if sem > 0 else None, "casa": casa}
    entra = min(out, key=lambda k: out[k]["justa"] or 99)
    return {"jogador": jogador, "pos": pos, "lam": lam, "linha": L, "origem": "Stake" if manual else "modelo",
            "lados": out, "entra": entra, "n": n}


# ----------------------------------------------------------------- projecao (o motor da aba Players)
def projecoes(df_pl: pd.DataFrame, time_a: str, time_b: str, p_time_a: Optional[float],
              lineup_a: List[Tuple[str, str]], lineup_b: List[Tuple[str, str]], priors=None) -> Dict[str, Any]:
    """{ok, motivo, total, times: [(time, [(pos, jogador, lam, n)])]} -- kills esperadas POR MAPA."""
    from app_core import player_props_confronto_core as ppc
    if df_pl is None or df_pl.empty or "player" not in df_pl.columns:
        return {"ok": False, "motivo": "sem linhas de JOGADOR nos dados"}
    if not all(c in df_pl.columns for c in ("kills", "teamkills", "teamdeaths")):
        return {"ok": False, "motivo": "os dados não têm kills/kills do time por jogador"}
    try:
        pa = float(p_time_a)
    except (TypeError, ValueError):
        pa = float("nan")
    if not (0.0 < pa < 1.0):
        return {"ok": False, "motivo": "sem a chance do mapa do ML para este confronto"}
    tot = ppc.total_do_confronto(df_pl, time_a, time_b)
    if not tot:
        return {"ok": False, "motivo": "menos de 3 jogos de um dos times para medir o ritmo do confronto"}
    priors = priors if priors is not None else ppc.priors_por_rota(df_pl)
    times = []
    for tm, lineup, p in ((time_a, lineup_a, pa), (time_b, lineup_b, 1 - pa)):
        js = []
        for pos, pl in lineup:
            tx = ppc.taxas_do_jogador(df_pl, pl, pos, priors)
            if tx:
                js.append((pos, pl, float(ppc.projecao(tx, "kills", tot, p)), int(tx.get("n") or 0)))
        times.append((tm, js))
    return {"ok": True, "total": tot, "times": times}


# ----------------------------------------------------------------- HTML (o visual dos cartoes do CS)
CSS = """<style>
  :root { --texto:#e6e6e6; --fraco:#9aa0a6; --painel:rgba(255,255,255,0.035); --borda:rgba(255,255,255,0.12);
          --cab:rgba(255,255,255,0.06); --linha:rgba(255,255,255,0.07); --modelo:#2daac4; --pin:#d9a441;
          --boa:#3fb950; --ruim:#c9736a; --verde-fundo:rgba(63,185,80,0.14); --verde-borda:rgba(63,185,80,0.55); }
  @media (prefers-color-scheme: light) {
    :root { --texto:#1f2328; --fraco:#6a737d; --painel:rgba(0,0,0,0.025); --borda:rgba(0,0,0,0.12);
            --cab:rgba(0,0,0,0.045); --linha:rgba(0,0,0,0.07); } }
  * { box-sizing:border-box; }
  body { margin:0; background:transparent; color:var(--texto);
         font-family:"Source Sans Pro","Segoe UI",Arial,sans-serif; font-size:13.5px; }
  .nota { color:var(--fraco); font-size:11.5px; padding:8px 2px 0; line-height:1.45; }
  .nada { color:var(--fraco); font-size:11.5px; }
  .kt { display:flex; gap:14px; flex-wrap:wrap; }
  .kcol { flex:1 1 320px; min-width:280px; }
  .kcol h3 { margin:0 0 6px; font-size:12px; font-weight:800; letter-spacing:.07em; text-transform:uppercase;
             color:var(--modelo); }
  .kc { display:grid; grid-template-columns:1.15fr 1fr 1fr; gap:6px; align-items:stretch; padding:7px 8px;
        background:var(--painel); border:1px solid var(--borda); border-radius:10px; margin-bottom:6px; height:92px; }
  .kc.stake { border-color:rgba(217,164,65,0.55); }
  .kn { display:flex; flex-direction:column; justify-content:center; min-width:0; }
  .kn b { font-size:14px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .kn .ln { color:var(--fraco); font-size:12px; margin-top:3px; }
  .kn .ln b { font-size:13px; color:var(--texto); }
  .kn .ou { color:var(--fraco); font-size:10.5px; margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .ks { border:1px solid var(--linha); border-radius:8px; display:flex; flex-direction:column; align-items:center;
        justify-content:center; gap:1px; background:var(--cab); min-width:0; }
  .ks .lab { font-size:11px; color:var(--fraco); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:100%; }
  .ks .o { font-size:17px; font-weight:800; color:var(--fraco); }
  .ks.entra { box-shadow:inset 0 0 0 2px var(--modelo); }
  .ks.entra .o { color:var(--modelo); }
  .ks.forte .o::after { content:" ★"; font-size:12px; }
  .ks .cs { font-size:11px; color:var(--fraco); }
  .ks .cs b { color:var(--pin); }
  .ks.valor { background:var(--verde-fundo); box-shadow:inset 0 0 0 2px var(--verde-borda); }
  .ks .vv { font-size:10.5px; font-weight:800; color:var(--boa); }
  .ks .vv.dx { color:var(--pin); }
  .ks .vv.neg { color:var(--ruim); font-weight:700; }
  .duelo { display:grid; grid-template-columns:1fr 1fr; gap:6px; padding:7px 8px; background:var(--painel);
           border:1px solid var(--borda); border-radius:10px; height:78px; }
</style>"""


def _pagina(corpo: str) -> str:
    return "<!doctype html><html><head><meta charset='utf-8'>" + CSS + "</head><body>" + corpo + "</body></html>"


def _html_cartao(c: Dict[str, Any]) -> str:
    caixas = []
    for lado in ("Over", "Under"):
        x = c["lados"][lado]
        classe = "ks"
        if lado == c["entra"]:
            classe += " entra" + (" forte" if x["justa"] and x["justa"] < DESTAQUE else "")
        casa_txt = '<span class="cs">sem odd da casa</span>'
        if x["casa"]:
            nome_c, pag, v = x["casa"]
            casa_txt = f'<span class="cs">{escape(nome_c)} <b>{pag:.2f}</b></span>'
            if v is not None and v >= 0.01:
                classe += " valor"
                dx = 100 * v > DESCONFIA
                casa_txt += f'<span class="vv{" dx" if dx else ""}">{"⚠ " if dx else ""}+{100 * v:.0f}%</span>'
            elif v is not None:
                casa_txt += f'<span class="vv neg">{100 * v:+.0f}%</span>'
        justa = f'{x["justa"]:.2f}' if x["justa"] else "—"
        caixas.append(f'<div class="{classe}"><span class="lab">{lado} {c["linha"]:g}</span>'
                      f'<span class="o">{justa}</span>{casa_txt}</div>')
    ln = f'linha <b>{c["linha"]:g}</b>' + (" · Stake" if c["origem"] == "Stake" else " · justa do modelo")
    sub = f'{escape(str(c["pos"]).upper())} · esperado {c["lam"]:.1f} kills/mapa'
    if c.get("n") is not None and c["n"] < 5:
        sub = f'⚠ só {c["n"]} jogo(s) na base · ' + sub
    return (f'<div class="kc{" stake" if c["origem"] == "Stake" else ""}"><div class="kn"><b>{escape(c["jogador"])}</b>'
            f'<span class="ln">{ln}</span><span class="ou">{sub}</span></div>{"".join(caixas)}</div>')


def html_cartoes(times_cart: List[Tuple[str, List[Dict[str, Any]]]]) -> str:
    cols = []
    for nome, cs in times_cart:
        cards = "".join(_html_cartao(c) for c in cs)
        cols.append(f'<div class="kcol"><h3>{escape(str(nome))}</h3>{cards or "<div class=nada>sem escalação</div>"}</div>')
    nota = ('<div class="nota">Kills POR MAPA. Odd grande = <b>justa do modelo</b>; a de borda azul (a menor) é o '
            'lado que entra (★ abaixo de 1,72). Embaixo, a odd da Stake que você digitou (borda dourada); '
            '<b style="color:var(--boa)">verde</b> = a casa paga acima da justa. ⚠ = vantagem acima de 15%: confira a '
            'escalação antes. Motor da aba Players (medido no cego contra a média do jogador; ainda não contra a '
            'linha da casa).</div>')
    return _pagina('<div class="kt">' + "".join(cols) + "</div>" + nota)


def html_duelo(na: str, nb: str, ga: float, em: float, gb: float) -> str:
    sem = ga + gb
    caixas = []
    for nome, p in ((na, ga / sem if sem else 0.5), (nb, gb / sem if sem else 0.5)):
        o = 1 / p if p > 0 else None
        entra = p >= 0.5
        caixas.append(f'<div class="ks{" entra" if entra else ""}{" forte" if entra and o and o < DESTAQUE else ""}">'
                      f'<span class="lab">{escape(str(nome))} mata mais</span><span class="o">'
                      f'{"—" if o is None else f"{o:.2f}"}</span><span class="cs">{100 * p:.0f}%</span></div>')
    return _pagina(f'<div class="duelo">{"".join(caixas)}</div><div class="nota">Empate {100 * em:.1f}% (costuma '
                   'devolver; as odds já tiram o empate). Estimativa: o duelo ainda não foi medido.</div>')


# ----------------------------------------------------------------- tela
_ESTILO = """<style>
  div[class*="st-key-kstake_"], div[class*="st-key-kduelo_"] {
    background:rgba(255,255,255,0.035); border:1px solid rgba(255,255,255,0.12); border-radius:12px;
    padding:10px 12px 4px; }
  div[class*="st-key-kstake_"] { border-top:3px solid #d9a441; }
  div[class*="st-key-kduelo_"] { border-top:3px solid #2daac4; }
  div[class*="st-key-kstake_"] label p, div[class*="st-key-kduelo_"] label p { font-size:11.5px; opacity:.8; }
  .ktit { font-weight:800; letter-spacing:.07em; font-size:12px; text-transform:uppercase; margin:0 0 2px; }
</style>"""


def _marcar(estado: Any, chave: str) -> None:
    estado[chave] = True


def _priors_cache(st: Any, df_pl: pd.DataFrame):
    from app_core import player_props_confronto_core as ppc
    ch = ("_kc_priors", len(df_pl), str(df_pl["date"].max()) if "date" in df_pl.columns else "")
    memo = st.session_state.get("_kc_priors_memo")
    if not memo or memo[0] != ch:
        memo = (ch, ppc.priors_por_rota(df_pl))
        st.session_state["_kc_priors_memo"] = memo
    return memo[1]


def render(st: Any, *, df_pl: pd.DataFrame, time_a: str, time_b: str, p_time_a: Any,
           lineup_a: List[Tuple[str, str]], lineup_b: List[Tuple[str, str]], chave: str = "kc",
           projecao: Optional[Dict[str, Any]] = None, r_nb: float = R_NB, nota: str = "") -> None:
    """projecao: a pronta (Dota); sem ela, o motor da aba Players (LoL). r_nb: o tamanho da binomial."""
    import streamlit.components.v1 as components
    st.markdown("##### Kills de jogadores")
    if projecao is not None:
        pr = projecao
    elif df_pl is None or df_pl.empty or "player" not in getattr(df_pl, "columns", []):
        st.info("Este app ainda não tem kills por JOGADOR nos dados (só por time).")
        return
    else:
        pr = projecoes(df_pl, time_a, time_b, p_time_a, lineup_a, lineup_b, _priors_cache(st, df_pl))
    if not pr["ok"]:
        st.info(f"Kills de jogadores indisponíveis neste confronto: {pr['motivo']}.")
        return
    st.markdown(_ESTILO, unsafe_allow_html=True)
    (ta, ja), (tb, jb) = pr["times"]
    manual = st.session_state.setdefault(f"{chave}_manual", {})
    todos = [(f"{pl} ({tm})", pl, lam) for tm, js in pr["times"] for _, pl, lam, _ in js]
    c_st, c_du = st.columns([3, 2])
    with c_st, st.container(key=f"kstake_{chave}"):
        st.markdown('<div class="ktit" style="color:#d9a441">Linha da Stake (por mapa)</div>', unsafe_allow_html=True)
        if todos:
            rot = {pl: r for r, pl, _ in todos}
            lam_de = {pl: lam for _, pl, lam in todos}
            c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1])
            with c1:
                pl = st.selectbox("Jogador", list(rot), format_func=rot.get, key=f"{chave}_pl")
            ant = manual.get(pl) or (linha_justa(lam_de[pl], r_nb), 0.0, 0.0)
            # 21/12/2026 (ele: "mudei a linha do Naak Nako e continua igual"): mexer SO na linha ja leva o
            # cartao para ela (antes so trocava depois de digitar uma odd).
            tocou = f"{chave}_Ltocou_{pl}"
            with c2:
                L = st.number_input("Linha (mapa)", min_value=0.5, max_value=59.5, step=1.0, value=float(ant[0]),
                                    key=f"{chave}_L_{pl}", on_change=_marcar, args=(st.session_state, tocou))
            with c3:
                oo = st.number_input("Odd over", min_value=0.0, value=float(ant[1]), step=0.01, key=f"{chave}_oo_{pl}")
            with c4:
                ou = st.number_input("Odd under", min_value=0.0, value=float(ant[2]), step=0.01, key=f"{chave}_ou_{pl}")
            if oo > 1 or ou > 1 or st.session_state.get(tocou):
                manual[pl] = (L, oo, ou)
            else:
                manual.pop(pl, None)
            st.caption("Mude a linha ou digite a odd: o cartão do jogador passa para a linha da Stake (borda dourada).")
    with c_du, st.container(key=f"kduelo_{chave}"):
        st.markdown('<div class="ktit" style="color:#2daac4">Duelo · quem mata mais</div>', unsafe_allow_html=True)
        if ja and jb:
            ra = {pl: lam for _, pl, lam, _ in ja}
            rb = {pl: lam for _, pl, lam, _ in jb}
            c1, c2 = st.columns(2)
            with c1:
                pa_ = st.selectbox(str(ta), list(ra), key=f"{chave}_pa")
            with c2:
                pb_ = st.selectbox(str(tb), list(rb), key=f"{chave}_pb")
            ga, em, gb = duelo(ra[pa_], rb[pb_], r_nb)
            components.html(html_duelo(pa_, pb_, ga, em, gb), height=122, scrolling=False)
    times_cart = [(tm, [cartao(pl, pos, lam, manual.get(pl), n, r_nb) for pos, pl, lam, n in js]) for tm, js in pr["times"]]
    n_lin = max([len(c) for _, c in times_cart] or [1])
    components.html(html_cartoes(times_cart), height=74 + 104 * n_lin, scrolling=False)
    st.caption(f"Ritmo do confronto: {pr['total']:.1f} kills por mapa (média dos dois times nos últimos 20 jogos). "
               + (nota or "A escalação é a mesma do laboratório da aba Players."))
