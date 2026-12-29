"""Aba Planilha (22/12/2026, pedido dele: "uma coisa so aberta"): a tela da planilha dele dentro do app.

Le o mes da planilha (VIP / Pessoal / Free, Google Sheets) pelo mesmo script do Planilhar, mostra no
formato dela, deixa editar como planilha (copiar/colar, acrescentar e apagar linha, marcar W/L) e salva
de volta. Os dados continuam so na planilha dele (privada); o app nao guarda nada."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Callable, Dict, List, Mapping, Optional

import pandas as pd

from app_core import planilhar_core as P

# Escondidas na tela (22/12/2026, decisao dele): Lado nao se sabe no pre e no live nao rende leitura com
# o volume dele. A coluna continua na planilha e o que estiver nela e preservado (fica nos dados).
ESCONDIDAS = ("Lado", "Dragões", "Ouro")
# coluna da planilha -> titulo (o mesmo da linha 7 dela)
COLUNAS = [("A", "Data"), ("B", "Esporte"), ("C", "Liga"), ("D", "Blue/Casa"), ("E", "Red/Fora"),
           ("F", "Mapa"), ("G", "Tipster"), ("H", "Aposta"), ("I", "Linha"), ("J", "Equipe"), ("L", "Lado"),
           ("M", "Jogador(a)"), ("O", "Tipo"), ("P", "Tempo(Entrada)"), ("Q", "Dragões"), ("R", "Ouro"),
           ("S", "Stake (R$)"), ("T", "Odd"), ("U", "W/L"), ("Z", "CASA")]
_NUM = {"I", "S", "T"}
MESES = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"]


def _num(v: Any) -> Any:
    try:
        f = float(str(v).replace(",", "."))
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def tabela(linhas: List[Mapping[str, Any]]) -> pd.DataFrame:
    rows = []
    for l in linhas:
        r = {}
        for c, t in COLUNAS:
            v = l.get(c, "")
            if c == "A":
                try:
                    v = date.fromisoformat(str(v)[:10]) if v else None
                except ValueError:
                    v = None
            elif c in _NUM:
                f = _num(v)
                v = "" if f is None else (f"{f:.2f}" if c == "S" else f"{f:g}").replace(".", ",")
            else:
                v = "" if v is None else str(v)
            r[t] = v
        rows.append(r)
    df = pd.DataFrame(rows, columns=[t for _, t in COLUNAS])
    df["Data"] = pd.to_datetime(df["Data"], errors="coerce").dt.date
    return df


def _linha(r: Mapping[str, Any]) -> Dict[str, Any]:
    """Uma linha da tabela -> linha da planilha (colunas pela letra)."""
    l: Dict[str, Any] = {}
    for c, t in COLUNAS:
        v = r.get(t)
        if c == "A":
            v = v.isoformat() if isinstance(v, (date, datetime)) else (str(v)[:10] if v and v == v else "")
        elif c in _NUM:
            v = "" if _num(v) is None else _num(v)
        else:
            v = "" if v is None or (isinstance(v, float) and v != v) else str(v).strip()
            if c == "U":
                v = v.upper() if v.upper() in ("W", "L") else ""
        l[c] = v
    return l


def _vazia(l: Mapping[str, Any]) -> bool:
    return all(v in ("", None) for v in l.values())


def de_volta(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Tabela editada -> linhas da planilha (colunas pela letra). Linha toda vazia sai."""
    fora = [_linha(r) for _, r in df.iterrows()]
    return [l for l in fora if not _vazia(l)]


def mudancas(lidas: List[Mapping[str, Any]], df: pd.DataFrame, editado: pd.DataFrame) -> List[Dict[str, Any]]:
    """So o que ELE mudou, linha a linha (indice = linha lida; indice novo = linha acrescentada).
    'de' vai como a planilha devolveu, para o script achar a linha mesmo que o colega tenha
    planilhado outra coisa no meio do caminho."""
    ops: List[Dict[str, Any]] = []
    for i, orig in enumerate(lidas):
        antes = _linha(df.iloc[i]) if i < len(df) else None
        if i not in editado.index:
            if antes is not None and not _vazia(antes):
                ops.append({"op": "apagar", "de": dict(orig)})
            continue
        agora = _linha(editado.loc[i])
        if agora != antes:
            ops.append({"op": "trocar", "de": dict(orig), "para": agora})
    for i in editado.index:
        try:
            k = int(i)
        except (TypeError, ValueError):
            k = -1
        if not 0 <= k < len(lidas):
            agora = _linha(editado.loc[i])
            if not _vazia(agora):
                ops.append({"op": "novo", "para": agora})
    return ops


def _col_num(s: Any) -> pd.Series:
    """Coluna da tela (texto com virgula: '1,768') -> numeros."""
    if s is None:
        return pd.Series(dtype="float64")
    return pd.Series([_num(v) for v in s], index=s.index, dtype="float64")


def resumo(df: pd.DataFrame, unidade: Any) -> Dict[str, Any]:
    """O mesmo resumo do topo da aba do mes dela (Entradas, Vitorias, Perdidas, WR, Odd media, P/L)."""
    wl = df["W/L"].astype(str).str.strip().str.upper() if not df.empty else pd.Series(dtype=str)
    st_ = _col_num(df.get("Stake (R$)")).fillna(0.0) if not df.empty else pd.Series(dtype=float)
    od = _col_num(df.get("Odd")) if not df.empty else pd.Series(dtype=float)
    pl = (st_ * (od - 1)).where(wl == "W", 0.0) - st_.where(wl == "L", 0.0) if not df.empty else pd.Series(dtype=float)
    w, l_ = int((wl == "W").sum()), int((wl == "L").sum())
    u = _num(unidade)
    return {"entradas": int(len(df)), "vitorias": w, "perdidas": l_,
            "wr": (w / (w + l_)) if (w + l_) else None,
            "odd_media": float(od[wl == "W"].mean()) if w else None,
            "pl_rs": float(pl.sum()) if len(pl) else 0.0,
            "pl_u": (float(pl.sum()) / u) if u else None}


NOMES_MES = ["Janeiro", "Fevereiro", "Março", "Abril", "Maio", "Junho", "Julho", "Agosto", "Setembro",
             "Outubro", "Novembro", "Dezembro"]
# as cores da planilha dele (fundo da aba, cabecalho azul, verde/vermelho do P/L)
COR_FUNDO, COR_CAB, COR_CELULA = "#282828", "#2B4E77", "#394240"
COR_VERDE, COR_VERMELHO = "#34A853", "#EA4335"


def pl_por_linha(df: pd.DataFrame, unidade: Any) -> pd.DataFrame:
    """As colunas V e W da planilha dele: P/L (R$) e P/L (U) de cada aposta (vazio sem W/L)."""
    wl = df["W/L"].astype(str).str.strip().str.upper()
    stake = _col_num(df["Stake (R$)"])
    odd = _col_num(df["Odd"])
    rs = pd.Series([None] * len(df), index=df.index, dtype="float64")
    rs[wl == "W"] = (stake * (odd - 1))[wl == "W"]
    rs[wl == "L"] = (-stake)[wl == "L"]
    u = _num(unidade)
    return pd.DataFrame({"P/L (R$)": rs, "P/L (U)": (rs / u) if u else rs * float("nan")}, index=df.index)


def _br(v: Any, casas: int = 2, sufixo: str = "") -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "–"
    return (f"{v:+.{casas}f}" if sufixo != "%" else f"{v:.{casas}f}").replace(".", ",") + sufixo


def _cor(v: Any) -> str:
    try:
        return COR_VERDE if float(v) > 0 else (COR_VERMELHO if float(v) < 0 else "#E8EAED")
    except (TypeError, ValueError):
        return "#E8EAED"


def cabecalho_html(titulo: str, sub: str, r: Mapping[str, Any]) -> str:
    """O painel do topo, no visual da planilha dele (fundo escuro, rotulo azul, numero grande)."""
    def card(rotulo: str, valor: str, cor: str = "#FFFFFF") -> str:
        return (f'<div style="flex:1 1 120px;min-width:110px;background:{COR_CELULA};border-radius:8px;'
                f'overflow:hidden;text-align:center">'
                f'<div style="background:{COR_CAB};color:#fff;font-size:12px;letter-spacing:.04em;'
                f'padding:5px 6px;font-weight:600">{rotulo}</div>'
                f'<div style="color:{cor};font-size:24px;font-weight:700;padding:10px 6px;'
                f'font-variant-numeric:tabular-nums">{valor}</div></div>')
    wr = "–" if r.get("wr") is None else _br(100 * r["wr"], 1, "%")
    om = "–" if r.get("odd_media") is None else f"{r['odd_media']:.2f}".replace(".", ",")
    cards = "".join([
        card("ENTRADAS", str(r.get("entradas", 0))),
        card("VITÓRIAS", str(r.get("vitorias", 0)), COR_VERDE),
        card("PERDIDAS", str(r.get("perdidas", 0)), COR_VERMELHO),
        card("WR %", wr), card("ODD MÉDIA (W)", om),
        card("P/L (R$)", _br(r.get("pl_rs")), _cor(r.get("pl_rs"))),
        card("P/L (U)", _br(r.get("pl_u")), _cor(r.get("pl_u"))),
    ])
    return (f'<div style="background:{COR_FUNDO};border-radius:12px;padding:14px 16px 16px;margin:4px 0 10px">'
            f'<div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;'
            f'gap:6px;margin-bottom:12px"><span style="color:#fff;font-size:20px;font-weight:700">{titulo}</span>'
            f'<span style="color:#9AA0A6;font-size:13px">{sub}</span></div>'
            f'<div style="display:flex;gap:10px;flex-wrap:wrap">{cards}</div></div>')


def por_grupo(df: pd.DataFrame, pl: pd.DataFrame, coluna: str) -> pd.DataFrame:
    """Resumo como o da direita da aba dele: entradas, green, red e P/L por dia ou por mercado."""
    if df.empty:
        return pd.DataFrame()
    wl = df["W/L"].astype(str).str.strip().str.upper()
    base = pd.DataFrame({"g": df[coluna], "w": wl == "W", "l": wl == "L",
                         "rs": pl["P/L (R$)"].fillna(0.0), "u": pl["P/L (U)"].fillna(0.0)})
    base = base[base["g"].notna() & (base["g"].astype(str) != "")]
    if base.empty:
        return pd.DataFrame()
    g = base.groupby("g", sort=True).agg(Entradas=("g", "size"), Green=("w", "sum"), Red=("l", "sum"),
                                         PLrs=("rs", "sum"), PLu=("u", "sum")).reset_index()
    g = g.rename(columns={"g": coluna, "PLrs": "P/L (R$)", "PLu": "P/L (U)"})
    if coluna == "Data":
        g["Data"] = pd.to_datetime(g["Data"]).dt.strftime("%d/%m")
    return g


def _estilo_pl(df: pd.DataFrame):
    cols = [c for c in ("P/L (R$)", "P/L (U)") if c in df.columns]

    def cor(v):
        try:
            f = float(str(v).replace(",", "."))
        except (TypeError, ValueError):
            return ""
        if f != f or f == 0:
            return ""
        return f"color: {COR_VERDE if f > 0 else COR_VERMELHO}; font-weight: 700"
    st_ = df.style.map(cor, subset=cols).format({c: (lambda v: v if isinstance(v, str) else _br(v)) for c in cols}, na_rep="")
    return st_.set_properties(**{"text-align": "center"})


def render_planilha_tab(*, st: Any, enviar_fn: Optional[Callable[..., Dict[str, Any]]] = None) -> None:
    enviar_fn = enviar_fn or P.enviar
    urls = P.destinos_configurados(getattr(st, "secrets", {}))
    if not urls:
        st.info("Planilhas ainda não ligadas. O passo a passo está no começo de "
                "tools/planilhar_apps_script.gs (uma vez por planilha).")
        return
    senha = P.senha(getattr(st, "secrets", {}))
    c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    dest = c1.segmented_control("Planilha", list(urls), default=list(urls)[0], key="planilha_dest") \
        if hasattr(c1, "segmented_control") else c1.radio("Planilha", list(urls), horizontal=True, key="planilha_dest")
    dest = dest or list(urls)[0]
    mes = c2.selectbox("Mês", MESES, index=datetime.now(P.FUSO_BR).month - 1, key="planilha_mes",
                       format_func=lambda m: NOMES_MES[int(m) - 1])
    chave = f"_planilha_{dest}_{mes}"
    if c3.button("↻ Recarregar", key="planilha_recarregar", width="stretch") or chave not in st.session_state:
        st.session_state[chave] = enviar_fn(urls[dest], {"senha": senha, "acao": "ler", "mes": mes})
        # tabela nova = editor novo (o estado do editor guarda as edicoes e as reaplicaria por cima)
        st.session_state["_planilha_versao"] = int(st.session_state.get("_planilha_versao", 0)) + 1
    aviso = st.session_state.pop("_planilha_aviso", None)
    if aviso:
        st.success(aviso)
    lido = st.session_state[chave]
    if not lido.get("ok"):
        st.error(f"Não consegui ler a planilha {dest} ({lido.get('erro') or 'sem resposta'}).")
        return
    df = tabela(lido.get("linhas") or [])
    pl = pl_por_linha(df, lido.get("unidade"))
    grade = pd.concat([df, pl.apply(lambda c: c.map(lambda v: "" if v != v else _br(v)))], axis=1)
    chave_ed = f"planilha_editor_{dest}_{mes}_{st.session_state.get('_planilha_versao', 0)}"

    topo = st.empty()   # o painel sai com os numeros do que esta NA TELA (ja com as edicoes)
    centro = {"alignment": "center"}
    cfg = {
        "Data": st.column_config.DateColumn("Data", format="DD/MM/YYYY", pinned=True, **centro),
        "Esporte": st.column_config.TextColumn("Esporte", **centro),
        "Liga": st.column_config.TextColumn("Liga", **centro),
        "Blue/Casa": st.column_config.TextColumn("Blue/Casa", **centro),
        "Red/Fora": st.column_config.TextColumn("Red/Fora", **centro),
        "Mapa": st.column_config.TextColumn("Mapa", **centro),
        "Tipster": st.column_config.TextColumn("Tipster", **centro),
        "Aposta": st.column_config.TextColumn("Aposta", **centro),
        "Linha": st.column_config.TextColumn("Linha", **centro),
        "Equipe": st.column_config.TextColumn("Equipe", **centro),
        "Lado": st.column_config.TextColumn("Lado", **centro),
        "Jogador(a)": st.column_config.TextColumn("Jogador(a)", **centro),
        "Tipo": st.column_config.TextColumn("Tipo", **centro),
        "Tempo(Entrada)": st.column_config.TextColumn("Tempo", **centro),
        "Dragões": st.column_config.TextColumn("Dragões", **centro),
        "Ouro": st.column_config.TextColumn("Ouro", **centro),
        "Stake (R$)": st.column_config.TextColumn("Stake (R$)", **centro),
        "Odd": st.column_config.TextColumn("Odd", **centro),   # como ele digitou (1,768)
        "W/L": st.column_config.TextColumn("W/L", help="W ou L", **centro),
        "CASA": st.column_config.TextColumn("Casa", **centro),
        "P/L (R$)": st.column_config.TextColumn("P/L (R$)", disabled=True, **centro),
        "P/L (U)": st.column_config.TextColumn("P/L (U)", disabled=True, **centro),
    }
    editado = st.data_editor(_estilo_pl(grade), num_rows="dynamic", hide_index=True, width="stretch",
                             column_config=cfg, disabled=["P/L (R$)", "P/L (U)"], key=chave_ed,
                             column_order=[c for c in grade.columns if c not in ESCONDIDAS],
                             height=min(38 + 35 * (len(grade) + 2), 720))
    editado = editado[[t for _, t in COLUNAS]]
    novas = de_volta(editado)
    ops = mudancas(lido.get("linhas") or [], df, editado)
    mudou = bool(ops)
    r = resumo(editado, lido.get("unidade"))
    sub = f"{lido.get('planilha', dest)} · aba {mes}" + (" · alterações não salvas" if mudou else "")
    topo.html(cabecalho_html(f"{NOMES_MES[int(mes) - 1]} · {dest}", sub, r))

    b1, b2 = st.columns([1, 3], vertical_alignment="center")
    if b1.button("💾 Salvar na planilha", key="planilha_salvar", disabled=not mudou, type="primary",
                 width="stretch"):
        resp = enviar_fn(urls[dest], {"senha": senha, "acao": "salvar", "mes": mes,
                                      "mudancas": ops})
        if resp.get("ok"):
            st.session_state.pop(chave, None)
            st.session_state["_planilha_aviso"] = f"Salvo: {resp.get('salvas', len(novas))} apostas na aba {mes}."
            st.rerun()
        else:
            st.error(f"Não salvou ({resp.get('erro') or 'sem resposta'}).")
            if resp.get("conflito"):
                st.caption("Outra pessoa mexeu nessas mesmas linhas. Clique em ↻ Recarregar e refaça só essas.")
    b2.caption("Edite como planilha: copiar/colar (Ctrl+C / Ctrl+V), **+** no fim acrescenta linha, "
               "selecione a linha e Delete apaga. A planilha só muda ao salvar, e salva só o que você mexeu "
               "(o que o colega planilhou nesse meio-tempo fica). O P/L de cada linha "
               "recalcula depois de salvar.")

    pl_ed = pl_por_linha(editado, lido.get("unidade"))
    d1, d2 = st.columns(2)
    for col, titulo, campo in ((d1, "Por dia", "Data"), (d2, "Por mercado", "Aposta")):
        t = por_grupo(editado, pl_ed, campo)
        with col:
            st.markdown(f"**{titulo}**")
            if t.empty:
                st.caption("Sem apostas ainda.")
            else:
                st.dataframe(_estilo_pl(t), hide_index=True, width="stretch",
                             column_config={c: st.column_config.Column(c, **centro) for c in t.columns})
