# -*- coding: utf-8 -*-
"""SUCESSAO DE TIMES NO LOL (20/12/2026) -- time que troca de NOME mantendo o elenco nao pode perder o historico.

Ele (19/12): "prepare tudo para receber os dados de 2027, mudanca de jogador, de nome de time... para o modelo
nao ficar maluco com poucos jogos". Regra fixa dele: o historico de um mesmo time NUNCA fica partido.

O que estava errado (achado no ensaio da virada 2025->2026):
  - o Oracle's Elixir troca o nome quando o time troca de patrocinador/organizacao (DRX -> Kiwoom DRX em
    jan/2026, LEO -> Lund Esports Organization, Los Ratones -> Witchcraft). O modelo chaveia pelo NOME, entao o
    time "novo" comecava do zero e a DRX de 2025 ficava num historico separado o ano INTEIRO;
  - pior: time sem historico tinha rating 0 = o fundo da tabela mundial. A Kiwoom DRX (5 dos 5 jogadores da
    DRX) aparecia com 2% contra a Gen.G e com 3% contra o T1.

Regra (igual a do Dota, tools/vigia_trocas_id_dota.py): nome NOVO cujo elenco dos 3 primeiros jogos tem 4+ dos
5 jogadores do elenco dos 3 ultimos jogos de um time que PAROU antes dele (nunca jogou depois do 1o jogo do
novo). 3 de 5 vai para evidence/sucessao_suspeitos_lol.json (so aviso: quase sempre e time diferente -- medido
em 2024-2026, 83 pares com 2-3 jogadores, ex. Navi x Rogue, Shifters x BDS).

O que faz, nesta ordem (no robo de retreino, ANTES do incremental):
  1. acha as sucessoes novas e acrescenta em sucessao_times_lol.json (versionado; o que entrou NUNCA sai -- os
     CSVs que ele sobe depois continuam vindo com o nome velho nas linhas antigas);
  2. reescreve a coluna teamname dos CSVs (CSV_HISTORICO e CSV_DIARIO): linhas do nome velho ATE o ultimo jogo
     dele viram o nome novo. Depois disso, o mesmo nome reaproveitado por OUTRO time fica como esta. So a coluna
     teamname muda (o resto do arquivo sai identico byte a byte);
  3. no modelo ja treinado (ml_artifact.json), o nome novo herda o rating do velho -- o incremental do dia nao
     refaz o historico, e sem isso o time novo esperaria o retreino de domingo;
  4. user_team_aliases.json: apelido que apontava para o nome velho passa a apontar para o novo.

Uso: python tools/sucessao_times_lol.py [--so-achar]
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ARQ = ROOT / "sucessao_times_lol.json"
SUSPEITOS = ROOT / "evidence" / "sucessao_suspeitos_lol.json"
MIN_COMUNS = 4


# ------------------------------------------------------------------ leitura
def _chave_jogador(playerid: str, playername: str) -> str:
    pid = str(playerid or "").strip()
    if len(pid) > 3 and pid.lower() != "nan":
        return pid
    return "nome:" + str(playername or "").strip().lower()


def jogos_por_time(linhas: Iterable[Mapping[str, str]]) -> Dict[str, List[Tuple[str, str, str, frozenset]]]:
    """Pura. Linhas de JOGADOR do OE -> {time: [(data, gameid, liga, elenco), ...]} em ordem de data."""
    acc: Dict[Tuple[str, str], dict] = {}
    for r in linhas:
        if str(r.get("position", "")).strip().lower() == "team":
            continue
        t = str(r.get("teamname", "") or "").strip()
        gid = str(r.get("gameid", "") or "").strip()
        dt = str(r.get("date", "") or "").strip()
        if not t or not gid or not dt or t.lower() == "nan":
            continue
        k = (t, gid)
        a = acc.setdefault(k, {"data": dt, "liga": str(r.get("league", "") or ""), "jog": set()})
        a["jog"].add(_chave_jogador(r.get("playerid", ""), r.get("playername", "")))
    out: Dict[str, list] = collections.defaultdict(list)
    for (t, gid), a in acc.items():
        out[t].append((a["data"], gid, a["liga"], frozenset(a["jog"])))
    for t in out:
        out[t].sort()
    return dict(out)


def _elenco(jogos: list, inicio: bool) -> frozenset:
    """Os 5 jogadores mais frequentes nos 3 primeiros (inicio) ou 3 ultimos jogos."""
    sel = jogos[:3] if inicio else jogos[-3:]
    c = collections.Counter(p for j in sel for p in j[3])
    return frozenset(p for p, _ in c.most_common(5))


def achar_sucessoes(por_time: Mapping[str, list], conhecidas: Iterable[str] = ()) -> Tuple[List[dict], List[dict]]:
    """Pura. Devolve (sucessoes 4+/5, suspeitos 3/5). `conhecidas` = nomes velhos ja tratados (nao repete)."""
    ja = set(conhecidas)
    primeiro = {t: j[0][0] for t, j in por_time.items() if j}
    ultimo = {t: j[-1][0] for t, j in por_time.items() if j}
    fim = {t: _elenco(j, False) for t, j in por_time.items() if j}
    suc, sus = [], []
    usados = set()
    for novo in sorted(por_time, key=lambda t: primeiro[t]):
        ini = _elenco(por_time[novo], True)
        if len(ini) < 4:
            continue
        melhor = None
        for velho, el in fim.items():
            if velho == novo or velho in ja or velho in usados:
                continue
            if ultimo[velho] >= primeiro[novo]:      # jogou depois (ou junto) do novo: sao times diferentes
                continue
            c = len(ini & el)
            if c >= 3 and (melhor is None or c > melhor[0] or (c == melhor[0] and ultimo[velho] > ultimo[melhor[1]])):
                melhor = (c, velho)
        if melhor is None:
            continue
        c, velho = melhor
        item = {"antigo": velho, "novo": novo, "ate": ultimo[velho][:10], "comuns": int(c),
                "liga_antigo": por_time[velho][-1][2], "liga_novo": por_time[novo][0][2],
                "primeiro_jogo_novo": primeiro[novo][:10],
                "prova": f"{c} de 5 jogadores do elenco final de '{velho}' (ultimo jogo {ultimo[velho][:10]}) "
                         f"no elenco inicial de '{novo}' (1o jogo {primeiro[novo][:10]}); nunca jogaram juntos no tempo."}
        if c >= MIN_COMUNS:
            suc.append(item)
            usados.add(velho)
        else:
            sus.append(item)
    return suc, sus


def regras_de(sucessoes: Iterable[Mapping]) -> Dict[str, List[Tuple[str, str]]]:
    """Pura. {antigo: [(ate, novo_final), ...]} com as cadeias resolvidas (A->B->C vira A->C)."""
    direto: Dict[str, List[Tuple[str, str]]] = collections.defaultdict(list)
    for s in sucessoes:
        direto[str(s["antigo"])].append((str(s["ate"])[:10], str(s["novo"])))

    def final(nome: str, depois_de: str, vistos=()) -> str:
        # o novo pode ter virado outro nome mais tarde (so conta a regra que comeca depois desta)
        for ate, nv in sorted(direto.get(nome, [])):
            if ate >= depois_de and nome not in vistos:
                return final(nv, ate, tuple(vistos) + (nome,))
        return nome

    out: Dict[str, List[Tuple[str, str]]] = {}
    for velho, lst in direto.items():
        out[velho] = sorted((ate, final(nv, ate, (velho,))) for ate, nv in lst)
    return out


def novo_nome(nome: str, data: str, regras: Mapping[str, List[Tuple[str, str]]]) -> str:
    """Pura. Nome canonico da linha (time `nome` jogando em `data` 'YYYY-MM-DD...')."""
    for ate, nv in regras.get(nome, ()):
        if str(data)[:10] <= ate:
            return nv
    return nome


# ------------------------------------------------------------------ escrita
def reescrever_csv(caminho: Path, regras: Mapping[str, List[Tuple[str, str]]]) -> int:
    """Troca so a coluna teamname. Devolve quantas linhas mudaram (0 = arquivo intocado)."""
    if not regras:
        return 0
    raw = Path(caminho).read_bytes()
    bom = raw[:3] == b"\xef\xbb\xbf"
    txt = raw[3:].decode("utf-8") if bom else raw.decode("utf-8")
    fim = "\r\n" if "\r\n" in txt[:20000] else "\n"
    leitor = csv.reader(io.StringIO(txt, newline=""))
    cab = next(leitor)
    try:
        it, idt = cab.index("teamname"), cab.index("date")
    except ValueError:
        return 0
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator=fim)
    w.writerow(cab)
    n = 0
    for row in leitor:
        if len(row) > max(it, idt) and row[it] in regras:
            nv = novo_nome(row[it], row[idt], regras)
            if nv != row[it]:
                row[it] = nv
                n += 1
        w.writerow(row)
    if n:
        sai = buf.getvalue()
        if not txt.endswith(fim) and sai.endswith(fim):
            sai = sai[: -len(fim)]
        tmp = Path(str(caminho) + ".tmp")
        tmp.write_bytes((b"\xef\xbb\xbf" if bom else b"") + sai.encode("utf-8"))
        os.replace(tmp, caminho)
    return n


def passar_rating(artefato: Path, sucessoes: Iterable[Mapping]) -> List[str]:
    """No modelo treinado: o nome novo sem rating herda o do velho (rating, jogos, liga, volatilidade)."""
    from mlcore.artifact import MLArtifact
    if not Path(artefato).exists():
        return []
    art = MLArtifact.load_json(str(artefato))
    m = art.model
    feito = []
    for s in sorted(sucessoes, key=lambda s: str(s["ate"])):
        v, nv = str(s["antigo"]), str(s["novo"])
        if v in m.ratings and nv not in m.ratings:
            m.ratings[nv] = float(m.ratings[v])
            m.games_played[nv] = int(m.games_played.get(v, 0))
            if v in getattr(m, "team_volatility", {}):
                m.team_volatility[nv] = m.team_volatility[v]
            if v in getattr(m, "team_meta", {}) and nv not in m.team_meta:
                m.team_meta[nv] = dict(m.team_meta[v])
            feito.append(f"{nv} herdou o rating de {v} ({m.ratings[nv]:.0f}, {m.games_played[nv]} jogos)")
    if feito:
        art.save_json(str(artefato))
    return feito


def atualizar_apelidos(caminho: Path, sucessoes: Iterable[Mapping]) -> List[str]:
    """Apelido (Pinnacle/lolesports) que apontava para o nome velho passa para o novo."""
    if not Path(caminho).exists():
        return []
    d = json.loads(Path(caminho).read_text(encoding="utf-8"))
    regras = regras_de(sucessoes)
    hoje = "9999-12-31"
    feito = []
    for k, v in list(d.items()):
        if isinstance(v, str) and v in regras:
            # so o nome que nao existe mais depois da ultima regra (o velho nao foi reaproveitado)
            nv = novo_nome(v, max(a for a, _ in regras[v]), regras)
            if nv != v:
                d[k] = nv
                feito.append(f"apelido '{k}': {v} -> {nv}")
    if feito:
        Path(caminho).write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return feito


# ------------------------------------------------------------------ main
def _csvs() -> List[Path]:
    from app_core.virada_ano_core import arquivos
    return arquivos(ROOT / "CSV_HISTORICO", "lol") + arquivos(ROOT / "CSV_DIARIO", "lol")


def _linhas(caminhos: Iterable[Path]):
    cols = ("gameid", "date", "league", "position", "playername", "playerid", "teamname")
    for p in caminhos:
        with open(p, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                yield {c: r.get(c, "") for c in cols}


def carregar() -> dict:
    if ARQ.exists():
        return json.loads(ARQ.read_text(encoding="utf-8"))
    return {"sucessoes": []}


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--so-achar", action="store_true", help="So lista; nao grava nada.")
    a = ap.parse_args(argv)
    reg = carregar()
    conhecidas = {s["antigo"] for s in reg["sucessoes"]}
    csvs = _csvs()
    por_time = jogos_por_time(_linhas(csvs))
    suc, sus = achar_sucessoes(por_time, conhecidas)
    for s in suc:
        print(f"[sucessao] NOVA: {s['antigo']} -> {s['novo']} ({s['comuns']}/5, ate {s['ate']})")
    print(f"[sucessao] {len(reg['sucessoes'])} ja conhecidas, {len(suc)} novas, {len(sus)} suspeitas (3/5, so aviso)")
    if a.so_achar:
        for s in sus:
            print(f"[suspeito] {s['antigo']} -> {s['novo']} ({s['comuns']}/5)")
        return 0
    if suc or not ARQ.exists():   # sempre existe depois da 1a rodada (o robo faz git add dele)
        hoje = date.today().isoformat()
        for s in suc:
            s["achado_em"] = hoje
        reg["sucessoes"].extend(suc)
        reg["atualizado_em"] = hoje
        ARQ.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    SUSPEITOS.parent.mkdir(exist_ok=True)
    SUSPEITOS.write_text(json.dumps({"suspeitos": sus}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    regras = regras_de(reg["sucessoes"])
    for p in csvs:
        n = reescrever_csv(p, regras)
        if n:
            print(f"[sucessao] {p.name}: {n} linhas com o nome novo")
    for f in passar_rating(ROOT / "ml_artifact.json", reg["sucessoes"]):
        print(f"[sucessao] {f}")
    for f in atualizar_apelidos(ROOT / "user_team_aliases.json", reg["sucessoes"]):
        print(f"[sucessao] {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
