# -*- coding: utf-8 -*-
"""VIRADA DO ANO (08/12/2026) -- um lugar so que responde "qual e o CSV do ano atual" e que move o ano velho
para o historico. Identico no LoL e no Dota.

Ele (08/12): "as coisas tem que funcionar quando virar o ano, e eu comecar a alimentar com o csv novo".
O que quebrava (achado lendo o codigo antes do ensaio):
  - "2026_..." escrito em ~15 arquivos que rodam em producao (workflows, app, completude, faixa de confianca);
  - LoL: o "Enviar CSV novo" do site gravava o arquivo enviado com o nome do CSV ATIVO (2026) e recusava
    arquivo com menos jogos -- o CSV de 2027 em janeiro seria recusado como "regressao" ou sobrescreveria 2026;
  - Dota: o adaptador grava o ano novo no CSV_DIARIO e o velho no CSV_HISTORICO, mas a copia velha de 2026
    FICAVA no CSV_DIARIO.
Regras:
  - o CSV do ano atual e o de MAIOR ano no CSV_DIARIO (sem relogio: quem manda e o dado que chegou);
  - virar(): todo arquivo de ano menor no CSV_DIARIO vai para o CSV_HISTORICO; se la ja existe o mesmo ano,
    fica o de MAIS jogos (o outro e apagado) -- nunca dois arquivos do mesmo ano (o retreino completo le as
    duas pastas e contaria em dobro).
Uso: python -m app_core.virada_ano_core lol --atual | --virar | --recentes 2
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path
from typing import List, Optional

PADRAO = {
    "lol": "{ano}_LoL_esports_match_data_from_OraclesElixir.csv",
    "dota": "{ano}_Dota_match_data_oe_like.csv",
}


def _regex(esporte: str) -> re.Pattern:
    return re.compile("^" + re.escape(PADRAO[esporte]).replace(re.escape("{ano}"), r"(\d{4})") + "$")


def nome_do_ano(esporte: str, ano: int) -> str:
    """Pura."""
    return PADRAO[esporte].format(ano=int(ano))


def ano_do_nome(nome: str, esporte: str) -> Optional[int]:
    """Pura. '2027_LoL_...csv' -> 2027; outro nome -> None."""
    m = _regex(esporte).match(Path(str(nome)).name)
    return int(m.group(1)) if m else None


def arquivos(pasta: Path, esporte: str) -> List[Path]:
    """Os CSVs de ano da pasta, do mais velho ao mais novo."""
    if not Path(pasta).is_dir():
        return []
    achados = [(ano_do_nome(p.name, esporte), p) for p in Path(pasta).iterdir() if p.is_file()]
    return [p for a, p in sorted((a, p) for a, p in achados if a)]


def ano_atual(raiz: Path, esporte: str, padrao: int = 2026) -> int:
    """O maior ano com CSV no CSV_DIARIO (senao no CSV_HISTORICO; senao `padrao`)."""
    for pasta in ("CSV_DIARIO", "CSV_HISTORICO"):
        fs = arquivos(Path(raiz) / pasta, esporte)
        if fs:
            return int(ano_do_nome(fs[-1].name, esporte))
    return int(padrao)


def csv_atual(raiz: Path, esporte: str) -> Path:
    """Caminho do CSV do ano atual. Se ainda nao existe nenhum, o nome que ELE teria no CSV_DIARIO."""
    fs = arquivos(Path(raiz) / "CSV_DIARIO", esporte)
    if fs:
        return fs[-1]
    return Path(raiz) / "CSV_DIARIO" / nome_do_ano(esporte, ano_atual(raiz, esporte))


def csvs_recentes(raiz: Path, esporte: str, n: int = 2) -> List[Path]:
    """Os CSVs dos `n` anos mais recentes (historico + diario), do mais velho ao mais novo. Era o "2025 + 2026"
    escrito a mao; em 2027 vira 2026 + 2027 sozinho."""
    por_ano = {}
    for pasta in ("CSV_HISTORICO", "CSV_DIARIO"):   # o do diario vence se o ano estiver nos dois
        for p in arquivos(Path(raiz) / pasta, esporte):
            por_ano[ano_do_nome(p.name, esporte)] = p
    return [por_ano[a] for a in sorted(por_ano)[-int(n):]]


def _jogos(p: Path) -> int:
    try:
        with open(p, "rb") as f:
            return sum(1 for _ in f)
    except OSError:
        return -1


def virar(raiz: Path, esporte: str, log=print) -> List[str]:
    """Move os anos velhos do CSV_DIARIO para o CSV_HISTORICO. Devolve o que fez (para o log/commit)."""
    raiz = Path(raiz)
    diario, hist = raiz / "CSV_DIARIO", raiz / "CSV_HISTORICO"
    fs = arquivos(diario, esporte)
    feito: List[str] = []
    for p in fs[:-1]:   # o de maior ano fica
        hist.mkdir(exist_ok=True)
        alvo = hist / p.name
        if alvo.exists():
            if _jogos(p) > _jogos(alvo):
                shutil.move(str(p), str(alvo))
                feito.append(f"{p.name}: CSV_DIARIO -> CSV_HISTORICO (substituiu o de la, que tinha menos linhas)")
            else:
                p.unlink()
                feito.append(f"{p.name}: copia velha apagada do CSV_DIARIO (o CSV_HISTORICO ja tem o ano completo)")
        else:
            shutil.move(str(p), str(alvo))
            feito.append(f"{p.name}: CSV_DIARIO -> CSV_HISTORICO")
    for f in feito:
        log(f"[virada] {f}")
    return feito


def ano_dos_dados(df) -> Optional[int]:
    """Pura. Ano CIVIL de um CSV do Oracle's Elixir: o ano mais comum da coluna date (o arquivo do OE e por ano
    civil). A coluna year NAO serve: e o ano da TEMPORADA -- o CSV real de 2026 ja traz 2.292 linhas com
    year=2027 (achado no ensaio de 08/12). So sem date usa year (o mais comum)."""
    import pandas as pd
    if "date" in df.columns:
        d = pd.to_datetime(df["date"], errors="coerce").dropna()
        if len(d):
            return int(d.dt.year.mode().iloc[0])
    if "year" in df.columns:
        a = pd.to_numeric(df["year"], errors="coerce").dropna()
        if len(a):
            return int(a.mode().iloc[0])
    return None


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in PADRAO:
        print(__doc__)
        return 2
    esporte, raiz = argv[0], Path.cwd()
    if "--virar" in argv:
        virar(raiz, esporte)
    if "--recentes" in argv:   # para o shell: --csv A --csv B
        i = argv.index("--recentes")
        n = int(argv[i + 1]) if len(argv) > i + 1 and argv[i + 1].isdigit() else 2
        print(" ".join(f"--csv {q.relative_to(raiz).as_posix()}" for q in csvs_recentes(raiz, esporte, n)))
    if "--atual" in argv:
        p = csv_atual(raiz, esporte)
        print(p.relative_to(raiz).as_posix() if p.is_absolute() and str(p).startswith(str(raiz)) else p.as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
