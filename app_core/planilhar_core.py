"""Planilhar (22/12/2026, pedido dele): um clique nas Melhores Apostas lanca a aposta PRE-JOGO nas
planilhas dele (Google Sheets: VIP, Free e Pessoal), no formato da planilha VIP_PLESSIM_TIPS.

Planilha: uma aba por mes ('01'..'12'), cabecalho na linha 7, apostas da linha 8 em diante:
  A Data | B Esporte | C Liga | D Blue/Casa | E Red/Fora | F Mapa | G Tipster | H Aposta | I Linha |
  J Equipe | L Lado | M Jogador(a) | O Tipo | ... | T Odd | U W/L | V..Y formulas | Z Casa
Aqui so se monta a linha e se manda; quem escreve na planilha e o script dela
(tools/planilhar_apps_script.gs), que poe a aposta na altura da data do jogo.

As apostas dele NUNCA passam pelo GitHub (os repositorios sao publicos): vao direto do app para a
planilha, com o endereco e a senha guardados nos Secrets do Streamlit ([planilhar])."""
from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional

DESTINOS = ("VIP", "Pessoal", "Free")
# Coluna G (Tipster) por planilha (22/12/2026, ele): VIP e Free = "Plessim"; Pessoal = vazio.
TIPSTER = {"VIP": "Plessim", "Free": "Plessim", "Pessoal": ""}


def _para(destino: str, linha: Mapping[str, Any]) -> Dict[str, Any]:
    """A linha como vai para ESTA planilha (o Tipster muda por planilha)."""
    return {**dict(linha), "G": TIPSTER.get(destino, linha.get("G", ""))}
FUSO_BR = timezone(timedelta(hours=-3))

# Nome da liga na Pinnacle -> nome na lista dele (Esporte&Liga!F). Trecho, sem diferenciar maiuscula.
# Ordem importa: o mais especifico primeiro. Liga que nao casar vai com o nome da casa (o script
# acrescenta na lista dele).
_LIGAS = (
    ("lck challengers", "LCK CL"), ("lck cl", "LCK CL"), ("lck", "LCK"),
    ("ldl", "LDL"), ("lpl", "LPL"), ("lec", "LEC"), ("lcs", "LCS"), ("lcp", "LCP"),
    ("cblol", "CBLOL"), ("lta south", "LTA SUL"), ("lta sul", "LTA SUL"),
    ("lta north", "LTA NORTE"), ("lta norte", "LTA NORTE"),
    ("world championship", "WORLDS"), ("worlds", "WORLDS"), ("mid-season", "MSI"), ("msi", "MSI"),
    ("first stand", "FIRST STAND"), ("emea masters", "EMEA"), ("lfl", "LFL"), ("prime league", "PRIME"),
    ("superliga", "LVP"), ("tcl", "TCL"), ("ultraliga", "ULTRALIGA"), ("rift legends", "RIFT LEGENDS"),
    ("northern league", "NLC"), ("nlc", "NLC"), ("hitpoint", "HITPOINT"), ("esports world cup", "EWC"),
    ("the international", "TI"),
)


def liga_da_planilha(liga: Any) -> str:
    txt = str(liga or "").strip()
    baixo = txt.lower()
    for trecho, nome in _LIGAS:
        if trecho in baixo:
            return nome
    return txt


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _data_do_jogo(inicio_utc: Any) -> str:
    """AAAA-MM-DD no horario de Brasilia (jogo da madrugada cai no dia certo)."""
    s = str(inicio_utc or "").strip()
    if not s:
        return datetime.now(FUSO_BR).strftime("%Y-%m-%d")
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return s[:10]
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(FUSO_BR).strftime("%Y-%m-%d")


def _mercado_e_mapa(x: Mapping[str, Any], dota: bool) -> tuple:
    """(nome do mercado na lista dele, mapa: 'Serie' | 'Mapa N')."""
    from app_core.mercado_pinnacle_core import entender_mercado
    e = entender_mercado(x.get("mercado") or x.get("nome_pt"))
    per = x.get("periodo")
    mapa_n = e.get("mapa")
    if mapa_n is None and _num(per) is not None:
        mapa_n = int(_num(per))
    mapa = "Serie" if not mapa_n else f"Mapa {int(mapa_n)}"
    met, forma = e.get("metrica"), e.get("forma")
    tipo = str(x.get("tipo") or "")
    lado = str(x.get("lado") or "").strip().lower()
    un = str(x.get("unidade") or "").strip().lower()
    over = lado == "over"
    if met is None:   # rotulo que a tabela nao conhece: pelo tipo e unidade da linha
        met = {"kills": "kills", "": "ml"}.get(un, un)
        forma = {"moneyline": "vence", "spread": "handicap", "total": "total",
                 "team_total": "total_time"}.get(tipo)
    ou = "Over" if over else "Under"
    if met == "ml":
        if forma == "handicap":
            return "Handicap Mapa", mapa
        if forma == "total":
            return ("Overmapas" if over else "Undermapas"), mapa
        return "ML", mapa
    if met == "kills":
        return {"handicap": "Handicap Kill", "total": f"{ou} Kill", "total_time": f"Time {ou} Kill",
                "vence": "Mais Kills", "par_impar": "Kills Par/Impar",
                "corrida": f"Primeiro a {e.get('alvo') or '?'} Kills"}.get(forma, e.get("nome_pt") or ""), mapa
    nomes = {
        "towers": ("Torre", "Barracas"), "dragons": ("Dragão", "Dragão"), "barons": ("Baron", "Roshan"),
        "inhibitors": ("Inibidores", "Barracas"),
    }
    if met in nomes:
        base = nomes[met][1 if dota else 0]
        if forma == "total":
            return f"{ou} {base}", mapa
        if forma == "handicap":
            return f"Handicap {base}", mapa
        if forma == "primeiro":
            return {"barons": "Primeiro Roshan" if dota else "Primeiro Baron",
                    "inhibitors": "Primeira Barraca" if dota else "Primeiro Inibi"}.get(met, f"Primeiro {base}"), mapa
    if met == "firstblood":
        return "First Blood", mapa
    return str(e.get("nome_pt") or x.get("nome_pt") or x.get("mercado") or ""), mapa


def linha_da_planilha(x: Mapping[str, Any], *, esporte: str,
                      nome_do_time: Optional[Callable[[str], str]] = None) -> Dict[str, Any]:
    """A aposta como linha da planilha dele (colunas pela letra). Funcao pura: testavel."""
    dota = esporte.upper().startswith("DOTA")
    nome = (lambda t: str(t or "")) if nome_do_time is None else (
        lambda t: str((nome_do_time(str(t or "")) or t) if t else ""))
    casa, fora = nome(x.get("casa")), nome(x.get("fora"))
    mercado, mapa = _mercado_e_mapa(x, dota)
    lado = str(x.get("lado") or "").strip().lower()
    time = str(x.get("time") or "").strip().lower()
    equipe = ""
    if lado in ("home", "away"):
        equipe = casa if lado == "home" else fora
    elif time in ("home", "away"):
        equipe = casa if time == "home" else fora
    pontos = _num(x.get("pontos"))
    linha: Any = ""
    if pontos is not None and str(x.get("tipo") or "") != "moneyline":
        linha = pontos
    odd = _num(x.get("odd_casa"))
    return {
        "A": _data_do_jogo(x.get("inicio_utc")), "B": esporte, "C": liga_da_planilha(x.get("liga")),
        "D": casa, "E": fora, "F": mapa, "G": "", "H": mercado, "I": linha, "J": equipe,
        "L": "", "M": "", "O": "Pré", "T": odd if odd is not None else "", "U": "", "Z": "Pinnacle",
    }


# 22/12/2026 (ele: "planilhar tambem na aba Resumo, la eu consigo gerar a odd"): a pick do Resumo da
# Consistencia nao vem da Pinnacle -- metrica e lado ja vem do proprio Resumo.
_RESUMO_BASE = {   # metrica do Resumo -> nome na lista dele (LoL, Dota)
    "kills": ("Kill", "Kill"), "towers": ("Torre", "Torre"), "dragons": ("Dragão", "Dragão"),
    "barons": ("Baron", "Roshan"), "inhibitors": ("Inibidores", "Barracas"), "time": ("Tempo", "Tempo"),
}
MAPAS = ("Serie", "Mapa 1", "Mapa 2", "Mapa 3", "Mapa 4", "Mapa 5")


def mercado_do_resumo(row: Mapping[str, Any], *, time_a: str, time_b: str, dota: bool = False) -> tuple:
    """(mercado na lista dele, linha, equipe) de uma linha do Resumo. Mercado vazio = nao sabe."""
    met = str(row.get("_metric") or "").strip()
    lado = str(row.get("Lado") or "").strip().lower()
    over = lado.startswith("acima") or lado.startswith("over") or "acima" in lado
    ou = "Over" if over else "Under"
    linha_txt = str(row.get("Linha") or "").strip()
    ln = _num(row.get("_line"))

    def _linha(m: str) -> Any:
        if m == "time":   # tempo vai como ele le: 32:30
            return linha_txt if linha_txt not in ("", "-") else (ln if ln is not None else "")
        return ln if ln is not None else (linha_txt if linha_txt not in ("", "-") else "")

    if met.endswith("_ml_A") or met.endswith("_ml_B") or met in ("ml_A", "ml_B"):
        return "ML", "", (time_a if met.endswith("A") else time_b)
    if met.startswith("zz_mltot_"):
        resto = met[len("zz_mltot_"):]
        quem, _, m = resto.partition("_")
        base = _RESUMO_BASE.get(m)
        if not base:
            return "", "", ""
        return f"ML - {ou} {base[1 if dota else 0]}", _linha(m), (time_a if quem == "A" else time_b)
    base = _RESUMO_BASE.get(met)
    if base:
        return f"{ou} {base[1 if dota else 0]}", _linha(met), ""
    return "", "", ""


def linha_do_resumo(row: Mapping[str, Any], *, esporte: str, liga: Any, time_a: str, time_b: str,
                    mapa: str, data: str, odd: Any, casa: str) -> Dict[str, Any]:
    """A pick do Resumo como linha da planilha (mesmas colunas de linha_da_planilha). Funcao pura."""
    mercado, linha, equipe = mercado_do_resumo(row, time_a=time_a, time_b=time_b,
                                               dota=esporte.upper().startswith("DOTA"))
    o = _num(odd)
    return {
        "A": str(data), "B": esporte, "C": liga_da_planilha(liga), "D": time_a, "E": time_b,
        "F": mapa if mapa in MAPAS else "Serie", "G": "", "H": mercado, "I": linha, "J": equipe,
        "L": "", "M": "", "O": "Pré", "T": o if o is not None else "", "U": "", "Z": str(casa or "").strip(),
    }


# Casas (22/12/2026, pedido dele): o campo Casa mostra opcoes e aceita digitar uma nova. As opcoes sao
# as da aba Casas das planilhas dele (lidas uma vez por sessao) + esta base (a aba Casas da planilha
# de 2027, com as casas que ele usa primeiro). Casa nova digitada: o script da planilha acrescenta na
# aba Casas (a validacao da coluna Z so aceita o que esta la).
CASAS_BASE = ("Stake", "Polymarket", "Pinnacle", "365", "BetBoom", "EstrelaBet", "Betano", "Rei do Pitaco",
              "Vbet", "Superbet", "Esportiva", "Betvip", "Seguro", "Bingo", "ThunderPick", "Cassino",
              "GanheiBet", "H2", "1win", "Betfair", "Betesporte", "Clutch")


def _nome_casa(v: Any) -> str:
    if isinstance(v, float) and v.is_integer():
        v = int(v)   # a planilha guarda "365" como numero
    return " ".join(str(v if v is not None else "").split())


def juntar_casas(*listas: Any) -> List[str]:
    """Junta listas de casas sem repetir (maiuscula/minuscula e espacos nao contam), na ordem."""
    vistas, fora = set(), []
    for lista in listas:
        for v in lista or ():
            n = _nome_casa(v)
            if n and n.lower() not in vistas:
                vistas.add(n.lower())
                fora.append(n)
    return fora


def casa_canonica(txt: Any, opcoes: Any) -> str:
    """'stake ' -> 'Stake' se ja existe nas opcoes (a validacao da planilha nao aceita outra grafia);
    casa nova volta so limpa de espacos."""
    n = _nome_casa(txt)
    for o in opcoes or ():
        if _nome_casa(o).lower() == n.lower():
            return _nome_casa(o)
    return n


def casas_das_planilhas(urls: Mapping[str, str], senha_: str, *, tempo: float = 8.0,
                        enviar_fn: Optional[Callable[..., Dict[str, Any]]] = None) -> List[str]:
    """Lista da aba Casas de cada planilha ligada (acao 'casas' do script). Script antigo, rede fora ou
    resposta estranha: lista vazia (o app fica com a CASAS_BASE). Nunca levanta."""
    from concurrent.futures import ThreadPoolExecutor
    enviar_fn = enviar_fn or enviar
    destinos = [d for d in DESTINOS if d in urls]
    if not destinos:
        return []
    corpo = {"senha": senha_, "acao": "casas"}
    try:
        with ThreadPoolExecutor(max_workers=len(destinos)) as ex:
            resps = list(ex.map(lambda d: enviar_fn(urls[d], corpo, tempo=tempo), destinos))
    except Exception:  # noqa: BLE001
        return []
    return juntar_casas(*[r.get("casas") for r in resps
                          if isinstance(r, dict) and r.get("ok") and isinstance(r.get("casas"), list)])


def campo_casa(st: Any, alvo: Any, *, key: str, padrao: Any, urls: Mapping[str, str], senha_: str) -> str:
    """Campo Casa: escolhe da lista OU digita uma nova (vai para a aba Casas da planilha)."""
    ss = st.session_state
    if "_planilhar_casas" not in ss:
        ss["_planilhar_casas"] = juntar_casas(CASAS_BASE, casas_das_planilhas(urls, senha_))
    ops = juntar_casas(ss["_planilhar_casas"], ss.get("_planilhar_casas_novas"))
    p = casa_canonica(padrao, ops)
    if p and p not in ops:
        ops.append(p)
    sel = alvo.selectbox("Casa", ops, index=ops.index(p) if p else None, key=key, accept_new_options=True,
                         placeholder="Escolha ou digite uma casa nova")
    return casa_canonica(sel, ops)


def lembrar_casa(st: Any, casa: Any) -> None:
    """Casa nova planilhada vira opcao no resto da sessao."""
    n = _nome_casa(casa)
    if n:
        ss = st.session_state
        ss["_planilhar_casas_novas"] = juntar_casas(ss.get("_planilhar_casas_novas"), [n])


def rodar_so_esta_parte(st: Any, fn: Callable[[], None]) -> None:
    """Roda a caixinha do Planilhar como fragmento do Streamlit (22/12/2026, ele: "a tela ficou
    carregando" ao escolher a casa): mexer nos campos recarrega SO a caixinha (medido 5,8 s -> ver
    teste), nao a pagina inteira. Sem st.fragment (stub de teste), roda normal."""
    frag = getattr(st, "fragment", None)
    (frag(fn) if callable(frag) else fn)()


def odd_digitada(txt: Any) -> Optional[float]:
    """'1,768' / '1.85' / '2' -> float (ate 3 casas, como ele digitou). None se nao for odd (> 1)."""
    t = str(txt or "").strip().replace(" ", "").replace(",", ".")
    try:
        v = float(t)
    except ValueError:
        return None
    return round(v, 3) if 1.0 < v < 1000 else None


def destinos_configurados(segredos: Any) -> Dict[str, str]:
    """{destino: endereco} do bloco [planilhar] dos Secrets; so os preenchidos."""
    try:
        bloco = segredos.get("planilhar") if hasattr(segredos, "get") else None
    except Exception:  # noqa: BLE001 - sem secrets.toml o Streamlit levanta
        bloco = None
    if not bloco:
        return {}
    fora = {}
    for d in DESTINOS:
        url = str(bloco.get(d, "") or "").strip()
        if url.startswith("https://") or url.startswith("http://127.0.0.1:"):   # local: so teste
            fora[d] = url
    return fora


def senha(segredos: Any) -> str:
    try:
        return str((segredos.get("planilhar") or {}).get("senha", "") or "")
    except Exception:  # noqa: BLE001
        return ""


def enviar(url: str, corpo: Mapping[str, Any], *, tempo: float = 30.0,
           abrir: Callable[..., Any] = urllib.request.urlopen) -> Dict[str, Any]:
    """POST para o script da planilha. Nunca levanta: devolve {ok, erro?, ...}."""
    try:
        req = urllib.request.Request(url, data=json.dumps(corpo).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with abrir(req, timeout=tempo) as r:
            txt = r.read().decode("utf-8", "replace")
        try:
            resp = json.loads(txt)
        except ValueError:
            return {"ok": False, "erro": "a planilha respondeu algo que nao e JSON (script implantado?)"}
        return resp if isinstance(resp, dict) else {"ok": False, "erro": "resposta estranha"}
    except Exception as e:  # noqa: BLE001 - rede, endereco errado, tempo esgotado
        return {"ok": False, "erro": f"{type(e).__name__}: {e}"[:200]}


def planilhar(linha: Mapping[str, Any], destinos: List[str], urls: Mapping[str, str], senha_: str,
              *, enviar_fn: Optional[Callable[..., Dict[str, Any]]] = None,
              forcar: bool = False) -> Dict[str, Dict[str, Any]]:
    """Lanca a mesma linha em cada destino marcado. {destino: resposta}.
    Sem forcar, a planilha recusa a MESMA aposta ja lancada (mesma casa e odd) e o app pergunta."""
    enviar_fn = enviar_fn or enviar
    extra = {"forcar": True} if forcar else {}
    return _em_paralelo({d: {"senha": senha_, "acao": "lancar", "linhas": [{**_para(d, linha), **extra}]}
                         for d in destinos}, urls, enviar_fn)


def _em_paralelo(corpos: Mapping[str, Mapping[str, Any]], urls: Mapping[str, str],
                 enviar_fn: Callable[..., Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Um POST por planilha, todas ao mesmo tempo (antes: uma depois da outra)."""
    from concurrent.futures import ThreadPoolExecutor
    fora: Dict[str, Dict[str, Any]] = {d: {"ok": False, "erro": "sem endereco"} for d in corpos if d not in urls}
    vao = [d for d in corpos if d in urls]
    if vao:
        with ThreadPoolExecutor(max_workers=len(vao)) as ex:
            for d, r in zip(vao, ex.map(lambda d: enviar_fn(urls[d], corpos[d]), vao)):
                fora[d] = r
    return {d: fora[d] for d in corpos}


# ---- Fila (22/12/2026, pedido dele): escolhe a aposta, poe na fila, vai para o proximo jogo; no fim,
# "Lancar tudo". A fila mora no script de UMA planilha (Propriedades do script, invisivel na planilha):
# o app do LoL e o do Dota usam a mesma (mesmos Secrets), e ela sobrevive a recarga do app.
HOSPEDE_FILA = ("Pessoal", "VIP", "Free")
VERSAO_SCRIPT = "2026-12-22c"
SCRIPT_VELHO = ("o script da planilha {} é o antigo: cole o planilhar_script.txt novo e, em Implantar > "
                "Gerenciar implantações > lápis > Versão: Nova versão > Implantar")


def hospede_da_fila(urls: Mapping[str, str]) -> str:
    return next((d for d in HOSPEDE_FILA if d in urls), "")


def id_da_aposta(linha: Mapping[str, Any], destinos: List[str]) -> str:
    """Mesma aposta para os mesmos destinos = mesmo id (por 2x na fila nao duplica)."""
    import hashlib
    txt = json.dumps([{k: linha[k] for k in sorted(linha)}, sorted(destinos)], ensure_ascii=False, default=str)
    return hashlib.sha1(txt.encode("utf-8")).hexdigest()[:16]


def _fila(acao: str, urls: Mapping[str, str], senha_: str, enviar_fn: Optional[Callable[..., Dict[str, Any]]] = None,
          **extra: Any) -> Dict[str, Any]:
    h = hospede_da_fila(urls)
    if not h:
        return {"ok": False, "erro": "nenhuma planilha ligada"}
    r = (enviar_fn or enviar)(urls[h], {"senha": senha_, "acao": acao, **extra})
    if r.get("ok") and "fila" not in r:   # script antigo cai no 'lancar' vazio e diz ok
        return {"ok": False, "erro": SCRIPT_VELHO.format(h)}
    return r


def por_na_fila(linha: Mapping[str, Any], destinos: List[str], urls: Mapping[str, str], senha_: str, *,
                agora: Optional[str] = None, enviar_fn: Optional[Callable[..., Dict[str, Any]]] = None) -> Dict[str, Any]:
    item = {"id": id_da_aposta(linha, destinos), "linha": dict(linha), "destinos": list(destinos),
            "quando": agora or datetime.now(FUSO_BR).strftime("%Y-%m-%d %H:%M:%S")}
    r = _fila("fila_por", urls, senha_, enviar_fn, item=item)
    return {**r, "item": item} if r.get("ok") else r


def ler_fila(urls: Mapping[str, str], senha_: str, *,
             enviar_fn: Optional[Callable[..., Dict[str, Any]]] = None) -> Dict[str, Any]:
    r = _fila("fila_ler", urls, senha_, enviar_fn)
    if r.get("ok"):
        r["itens"] = [i for i in (r.get("itens") or []) if isinstance(i, dict) and i.get("id") and i.get("linha")]
    return r


def tirar_da_fila(ids: List[str], urls: Mapping[str, str], senha_: str, *,
                  enviar_fn: Optional[Callable[..., Dict[str, Any]]] = None) -> Dict[str, Any]:
    return _fila("fila_tirar", urls, senha_, enviar_fn, ids=list(ids))


def lancar_fila(itens: List[Mapping[str, Any]], urls: Mapping[str, str], senha_: str, *,
                enviar_fn: Optional[Callable[..., Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Lanca a fila inteira: um POST por planilha com todas as linhas dela, as planilhas ao mesmo tempo.
    Sai da fila o item que entrou em TODOS os destinos dele (ou ja estava la: 'repetida').
    Devolve {"por_item": {id: {destino: feito}}, "tirados": [...], "erros": {destino: erro}}."""
    enviar_fn = enviar_fn or enviar
    por_dest: Dict[str, List[Mapping[str, Any]]] = {}
    for it in itens:
        for d in it.get("destinos") or []:
            por_dest.setdefault(d, []).append(it)
    corpos = {d: {"senha": senha_, "acao": "lancar", "linhas": [_para(d, it["linha"]) for it in its]}
              for d, its in por_dest.items()}
    resps = _em_paralelo(corpos, urls, enviar_fn)
    por_item: Dict[str, Dict[str, Any]] = {it["id"]: {} for it in itens}
    erros: Dict[str, str] = {}
    for d, its in por_dest.items():
        r = resps.get(d) or {}
        feitos = r.get("feitos") if r.get("ok") else None
        if not isinstance(feitos, list) or len(feitos) != len(its):
            erros[d] = str(r.get("erro") or "resposta sem as linhas")
            feitos = [{"ok": False, "erro": erros[d]}] * len(its)
        for it, f in zip(its, feitos):
            por_item[it["id"]][d] = f if isinstance(f, dict) else {"ok": False}
    tirados = [i for i, fs in por_item.items()
               if fs and all(f.get("ok") or f.get("repetida") for f in fs.values())]
    if tirados:
        tirar_da_fila(tirados, urls, senha_, enviar_fn=enviar_fn)
    return {"por_item": por_item, "tirados": tirados, "erros": erros}


def resumo_do_item(it: Mapping[str, Any]) -> str:
    l = it.get("linha") or {}
    a = "/".join(reversed(str(l.get("A", "")).split("-")))[:5]
    odd = str(l.get("T", "")).replace(".", ",")
    lin = str(l.get("I", "") if l.get("I") not in (None, "") else "").replace(".", ",")
    eq = f" {l.get('J')}" if l.get("J") else ""
    return (f"{l.get('B', '')} · {a} · {l.get('D', '')} x {l.get('E', '')} · {l.get('F', '')} · "
            f"{l.get('H', '')} {lin}{eq} · {odd} · {l.get('Z', '')} → {', '.join(it.get('destinos') or [])}")


# ---- Tela da fila (dentro da caixinha do Planilhar, que roda como fragmento) ----
def _fila_carregar(st: Any, urls: Mapping[str, str], senha_: str) -> None:
    r = ler_fila(urls, senha_)
    st.session_state["_fila_itens"] = list(r.get("itens") or []) if r.get("ok") else []
    st.session_state["_fila_erro"] = "" if r.get("ok") else str(r.get("erro") or "fila indisponível")


def _fila_cb_tirar(st: Any, urls: Mapping[str, str], senha_: str, id_: str) -> None:
    r = tirar_da_fila([id_], urls, senha_)
    ss = st.session_state
    if r.get("ok"):
        ss["_fila_itens"] = [i for i in ss.get("_fila_itens") or [] if i.get("id") != id_]
        ss["_fila_msg"] = [("info", "Tirada da fila.")]
    else:
        ss["_fila_msg"] = [("error", f"Não tirou: {r.get('erro')}")]


def _fila_cb_lancar(st: Any, urls: Mapping[str, str], senha_: str) -> None:
    ss = st.session_state
    r = ler_fila(urls, senha_)   # fresca: pega o que foi posto no outro app (LoL/Dota)
    if not r.get("ok"):
        ss["_fila_msg"] = [("error", f"Não leu a fila: {r.get('erro')}")]
        return
    itens = r["itens"]
    if not itens:
        ss["_fila_itens"], ss["_fila_msg"] = [], [("info", "A fila está vazia.")]
        return
    res = lancar_fila(itens, urls, senha_)
    msgs, ok, rep = [], 0, 0
    for it in itens:
        fs = res["por_item"].get(it["id"]) or {}
        if it["id"] in res["tirados"]:
            if any(f.get("repetida") for f in fs.values()):
                rep += 1
                msgs.append(("warning", "Já estava na planilha (não duplicou): " + resumo_do_item(it)))
            else:
                ok += 1
        else:
            ruins = ", ".join(f"{d}: {f.get('erro') or 'falhou'}" for d, f in fs.items() if not (f.get("ok") or f.get("repetida")))
            msgs.append(("error", f"Ficou na fila ({ruins}): " + resumo_do_item(it)))
    if ok:
        msgs.insert(0, ("success", f"{ok} aposta(s) lançada(s) nas planilhas."))
    for d in list(ss.keys()):
        if str(d).startswith("_planilha_"):
            ss.pop(d, None)   # a aba Planilha rele
    ss["_fila_itens"] = [i for i in itens if i["id"] not in res["tirados"]]
    ss["_fila_msg"] = msgs


def botao_por_na_fila(st: Any, alvo: Any, *, linha: Mapping[str, Any], destinos: List[str],
                      urls: Mapping[str, str], senha_: str, key: str, habilitado: bool) -> bool:
    """True se pos na fila."""
    if alvo.button("➕ Pôr na fila", key=key, disabled=not habilitado,
                   help="Guarda a aposta e você segue para o próximo jogo; no fim, 'Lançar tudo' (vale LoL e Dota)."):
        r = por_na_fila(linha, destinos, urls, senha_)
        ss = st.session_state
        if r.get("ok"):
            if "_fila_itens" in ss:
                ss["_fila_itens"] = [i for i in ss["_fila_itens"] if i.get("id") != r["item"]["id"]] + [r["item"]]
            st.success(f"Na fila ({r.get('fila')}). Pode ir para o próximo jogo; no fim, Lançar tudo.")
            return True
        st.error(f"Não pôs na fila: {r.get('erro')}")
    return False


def secao_fila(st: Any, *, urls: Mapping[str, str], senha_: str, k: str) -> None:
    ss = st.session_state
    if "_fila_itens" not in ss:
        _fila_carregar(st, urls, senha_)
    itens = list(ss.get("_fila_itens") or [])
    st.markdown(f"**🧺 Fila: {len(itens)} aposta(s)** · LoL e Dota juntos")
    if ss.get("_fila_erro"):
        st.caption(ss["_fila_erro"])
    for it in itens:
        c1, c2 = st.columns([14, 1])
        c1.caption(resumo_do_item(it))
        c2.button("✖", key=f"{k}_fx_{it['id']}", help="Tirar da fila",
                  on_click=_fila_cb_tirar, args=(st, urls, senha_, it["id"]))
    b1, b2 = st.columns(2)
    b1.button(f"🚀 Lançar tudo ({len(itens)})" if itens else "🚀 Lançar tudo", key=f"{k}_flancar",
              disabled=not itens, type="primary", on_click=_fila_cb_lancar, args=(st, urls, senha_),
              help="Lança todas as apostas da fila (as do LoL e as do Dota) de uma vez.")
    b2.button("🔄 Atualizar fila", key=f"{k}_fatual", on_click=_fila_carregar, args=(st, urls, senha_),
              help="Relê a fila (ex.: para ver o que você pôs no outro app).")
    for tipo, txt in ss.pop("_fila_msg", None) or []:
        getattr(st, tipo)(txt)
