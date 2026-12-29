/**
 * Planilhar — recebe a aposta do app (Gabinete LoL / Dota) e lança na aba do mês, na altura da data.
 *
 * COMO LIGAR (uma vez por planilha):
 *  1. Na planilha: Extensões > Apps Script. Apague o que tiver e cole este arquivo inteiro. Salve.
 *  2. Engrenagem (Configurações do projeto) > Propriedades do script > Adicionar:
 *       nome  SENHA   valor  (uma senha qualquer, a mesma que vai nos Secrets do app)
 *  3. Implantar > Nova implantação > tipo "App da Web":
 *       Executar como: Eu      Quem pode acessar: Qualquer pessoa
 *     Autorize. Copie o endereço que termina em /exec.
 *  4. No Streamlit (Settings > Secrets) do app:
 *       [planilhar]
 *       senha = "a mesma senha"
 *       VIP = "https://script.google.com/macros/s/.../exec"
 *       Pessoal = "..."
 *       Free = "..."
 *
 * O script SÓ escreve nas colunas de dado (A-J, L-M, O-U, Z). As fórmulas (V-Y) e os resumos da
 * direita não são tocados. Para pôr a aposta no dia certo, ele reescreve as linhas de baixo uma
 * posição para baixo (só os valores), sem inserir linha — inserir quebraria os resumos e o ROI acumulado.
 */
var PRIMEIRA = 8, ULTIMA = 2000;
var BLOCOS = [[1, 10], [12, 13], [15, 21], [26, 26]];   // A-J, L-M, O-U, Z (K e N são mesclas)
var COLS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
var VERSAO = '2026-12-22c';   // o app confere esta versão (ping) para saber se a implantação nova pegou

function doPost(e) {
  var lock = LockService.getScriptLock();
  try {
    lock.waitLock(20000);
    var req = JSON.parse(e.postData.contents);
    var senha = PropertiesService.getScriptProperties().getProperty('SENHA');
    if (!senha || req.senha !== senha) return saida({ok: false, erro: 'senha errada'});
    var ss = SpreadsheetApp.getActiveSpreadsheet();
    if (req.acao === 'ping') return saida({ok: true, planilha: ss.getName(), versao: VERSAO});
    if (req.acao === 'fila_por') return saida(filaPor(req.item));
    if (req.acao === 'fila_ler') return saida(filaLer());
    if (req.acao === 'fila_tirar') return saida(filaTirar(req.ids || []));
    if (req.acao === 'ler') return saida(ler(ss, req.mes));
    if (req.acao === 'casas') return saida({ok: true, casas: lista(ss, 'Casas', 'A')});
    if (req.acao === 'salvar') return saida(salvar(ss, req.mes, req.mudancas || []));
    var feitos = [];
    (req.linhas || []).forEach(function (l) { feitos.push(lancar(ss, l)); });
    return saida({ok: true, planilha: ss.getName(), feitos: feitos});
  } catch (err) {
    return saida({ok: false, erro: String(err)});
  } finally {
    try { lock.releaseLock(); } catch (x) {}
  }
}

function saida(o) {
  return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON);
}

/** Fuso DA PLANILHA (não o do script): meia-noite do dia 15 no fuso do script podia virar
 *  dia 14 na planilha (22/12/2026). Datas entram e saem sempre no fuso dela. */
var _FUSO = null;
function fuso() {
  if (!_FUSO) _FUSO = SpreadsheetApp.getActiveSpreadsheet().getSpreadsheetTimeZone();
  return _FUSO;
}

function paraData(txt) {
  return Utilities.parseDate(String(txt).slice(0, 10), fuso(), 'yyyy-MM-dd');
}

/* ---- Fila (22/12/2026): ele junta as apostas do LoL e do Dota e lança tudo de uma vez no fim.
 * Fica nas Propriedades do script (não aparece na planilha). Item: {id, linha, destinos, quando}. */
function filaPor(item) {
  if (!item || !item.id || !item.linha) return {ok: false, erro: 'item sem id/linha'};
  var props = PropertiesService.getScriptProperties();
  props.setProperty('fila_' + item.id, JSON.stringify(item));
  return {ok: true, fila: filaLer().itens.length};
}

function filaLer() {
  var tudo = PropertiesService.getScriptProperties().getProperties(), itens = [];
  for (var k in tudo) {
    if (k.indexOf('fila_') !== 0) continue;
    try { itens.push(JSON.parse(tudo[k])); } catch (x) {}
  }
  itens.sort(function (a, b) { return String(a.quando || '') < String(b.quando || '') ? -1 : 1; });
  return {ok: true, fila: itens.length, itens: itens};
}

function filaTirar(ids) {
  var props = PropertiesService.getScriptProperties();
  ids.forEach(function (id) { props.deleteProperty('fila_' + id); });
  return {ok: true, fila: filaLer().itens.length};
}

/** Os nomes de uma lista (ex.: aba Casas, coluna A), sem vazios. */
function lista(ss, aba, col) {
  var sh = ss.getSheetByName(aba);
  if (!sh) return [];
  return sh.getRange(col + '2:' + col + sh.getMaxRows()).getValues()
    .map(function (r) { return String(r[0]).trim(); }).filter(function (v) { return v !== ''; });
}

/** Garante o nome na lista (validação estrita da planilha): acrescenta no fim se faltar.
 *  Devolve o nome como está na lista ('stake' -> 'Stake'), para a célula passar na validação. */
function naLista(ss, aba, col, valor) {
  if (valor === '' || valor === null || valor === undefined) return valor;
  var sh = ss.getSheetByName(aba);
  if (!sh) return valor;
  var n = sh.getMaxRows();
  var vals = sh.getRange(col + '2:' + col + n).getValues();
  var ultimo = 0;
  for (var i = 0; i < vals.length; i++) {
    var v = vals[i][0];
    if (v !== '' && v !== null) {
      if (String(v).trim().toLowerCase() === String(valor).trim().toLowerCase()) return v;
      ultimo = i + 1;
    }
  }
  if (ultimo + 2 > n) sh.insertRowsAfter(n, 50);
  sh.getRange(col + (ultimo + 2)).setValue(valor);
  return valor;
}

function lancar(ss, l) {
  var data = paraData(l.A);
  var mes = String(l.A).slice(5, 7);   // o mês do texto (o getMonth() usaria o fuso do script)
  var sh = ss.getSheetByName(mes);
  if (!sh) return {ok: false, erro: 'aba ' + mes + ' não existe'};
  if (!l.forcar) {
    var ja = repetida(ler(ss, mes).linhas, l);
    if (ja >= 0) return {ok: false, repetida: true, aba: mes, linha: PRIMEIRA + ja,
                         erro: 'essa aposta já está na aba ' + mes + ', linha ' + (PRIMEIRA + ja) + ' (mesma casa e odd)'};
  }
  delete l.forcar;
  naLista(ss, 'Esporte&Liga', 'A', l.B);
  naLista(ss, 'Esporte&Liga', 'F', l.C);
  naLista(ss, 'Tipster', 'A', l.G);
  naLista(ss, 'Equipes', 'C', l.D);
  naLista(ss, 'Equipes', 'C', l.E);
  naLista(ss, 'Equipes', 'C', l.J);
  naLista(ss, 'Mercados', 'A', l.H);
  naLista(ss, 'Jogadores', 'C', l.M);
  l.Z = naLista(ss, 'Casas', 'A', l.Z);

  var alt = ULTIMA - PRIMEIRA + 1;
  var tudo = sh.getRange(PRIMEIRA, 1, alt, 26).getValues();
  var usadas = 0;
  for (var i = 0; i < alt; i++) {
    if (temDado(tudo[i])) usadas = i + 1;
  }
  if (usadas >= alt) return {ok: false, erro: 'aba ' + mes + ' cheia'};
  // posição: depois da última aposta com data <= a do jogo
  var pos = 0;
  for (var j = 0; j < usadas; j++) {
    var d = tudo[j][0];
    if (d instanceof Date && d.getTime() <= data.getTime()) pos = j + 1;
    else if (!(d instanceof Date) && temDado(tudo[j])) pos = j + 1;   // linha sem data fica onde está
  }
  var nova = [];
  for (var c = 0; c < 26; c++) nova.push('');
  for (var k in l) {
    var idx = COLS.indexOf(k);
    if (idx >= 0) nova[idx] = l[k];
  }
  nova[0] = data;
  var linhas = tudo.slice(0, usadas);
  linhas.splice(pos, 0, nova);
  var trecho = linhas.slice(pos);
  BLOCOS.forEach(function (b) {
    var vals = trecho.map(function (r) { return r.slice(b[0] - 1, b[1]); });
    sh.getRange(PRIMEIRA + pos, b[0], vals.length, b[1] - b[0] + 1).setValues(vals);
  });
  return {ok: true, aba: mes, linha: PRIMEIRA + pos};
}

function temDado(r) {
  for (var b = 0; b < BLOCOS.length; b++) {
    for (var c = BLOCOS[b][0] - 1; c < BLOCOS[b][1]; c++) {
      if (r[c] !== '' && r[c] !== null) return true;
    }
  }
  return false;
}

function txtData(d) {
  if (!(d instanceof Date)) return d === null ? '' : d;
  return Utilities.formatDate(d, fuso(), 'yyyy-MM-dd');
}

function assinatura(linhas) {
  var bytes = Utilities.computeDigest(Utilities.DigestAlgorithm.MD5, JSON.stringify(linhas));
  return bytes.map(function (b) { return ('0' + (b & 0xff).toString(16)).slice(-2); }).join('');
}

/** As apostas do mês (só colunas de dado) + a unidade em R$ (AJ20) e a banca (AH9). */
function ler(ss, mes) {
  var sh = ss.getSheetByName(mes);
  if (!sh) return {ok: false, erro: 'aba ' + mes + ' não existe'};
  var alt = ULTIMA - PRIMEIRA + 1;
  var tudo = sh.getRange(PRIMEIRA, 1, alt, 26).getValues();
  var usadas = 0;
  for (var i = 0; i < alt; i++) if (temDado(tudo[i])) usadas = i + 1;
  var linhas = tudo.slice(0, usadas).map(function (r) {
    var o = {};
    BLOCOS.forEach(function (b) { for (var c = b[0] - 1; c < b[1]; c++) o[COLS[c]] = txtData(r[c]); });
    return o;
  });
  return {ok: true, planilha: ss.getName(), mes: mes, linhas: linhas, base: assinatura(linhas),
          unidade: sh.getRange('AJ20').getValue(), banca: sh.getRange('AH9').getValue()};
}

function txt(v) {
  if (v === null || v === undefined) return '';
  var t = String(v).trim().toLowerCase().replace(',', '.');
  var n = Number(t);
  return (t !== '' && !isNaN(n)) ? String(Math.round(n * 1000) / 1000) : t;
}

/** Duas linhas iguais nos campos de dado (número 1,85 = 1.85; maiúscula não importa). */
function igual(a, b) {
  for (var x = 0; x < BLOCOS.length; x++) {
    for (var c = BLOCOS[x][0] - 1; c < BLOCOS[x][1]; c++) {
      if (txt(a[COLS[c]]) !== txt(b[COLS[c]])) return false;
    }
  }
  return true;
}

/** Mesma aposta já lançada: mesmo dia, times, mapa, mercado, linha, equipe, jogador, CASA e ODD.
 *  Casa ou odd diferente = outra ordem (dois girando em lugares/momentos diferentes): não avisa. */
function repetida(linhas, l) {
  var campos = ['A', 'D', 'E', 'F', 'H', 'I', 'J', 'M', 'T', 'Z'];
  for (var i = 0; i < linhas.length; i++) {
    var ok = true;
    for (var c = 0; c < campos.length && ok; c++) ok = txt(linhas[i][campos[c]]) === txt(l[campos[c]]);
    if (ok) return i;
  }
  return -1;
}

function linhaVazia(o) {
  for (var k in o) if (txt(o[k]) !== '') return false;
  return true;
}

/** Salva só o que a pessoa MUDOU ({op:'trocar'|'apagar', de, para} / {op:'novo', para}), em cima da
 *  planilha como ela está AGORA. Assim, se o colega planilhou outra aposta no meio do caminho, nada se
 *  perde. Só recusa se a própria linha mexida foi mudada/apagada por outra pessoa (aí: recarregar). */
function salvar(ss, mes, mudancas) {
  var atual = ler(ss, mes);
  if (!atual.ok) return atual;
  var sh = ss.getSheetByName(mes);
  var rows = atual.linhas.slice(), usada = rows.map(function () { return false; }), conflitos = 0;
  mudancas.forEach(function (m) {
    if (!m.de) return;
    m._k = -1;
    for (var i = 0; i < rows.length; i++) {
      if (!usada[i] && igual(rows[i], m.de)) { m._k = i; usada[i] = true; break; }
    }
    if (m._k < 0) conflitos++;
  });
  if (conflitos) return {ok: false, conflito: true,
                         erro: conflitos + ' linha(s) que você mexeu foram mudadas por outra pessoa; recarregue e refaça'};
  mudancas.forEach(function (m) {
    if (m.op === 'trocar') rows[m._k] = m.para;
    else if (m.op === 'apagar') rows[m._k] = null;
  });
  var novas = rows.filter(function (r) { return r !== null && !linhaVazia(r); });
  mudancas.forEach(function (m) { if (m.op === 'novo' && m.para) novas.push(m.para); });
  novas.forEach(function (l) {
    naLista(ss, 'Esporte&Liga', 'A', l.B); naLista(ss, 'Esporte&Liga', 'F', l.C); naLista(ss, 'Tipster', 'A', l.G);
    naLista(ss, 'Equipes', 'C', l.D); naLista(ss, 'Equipes', 'C', l.E); naLista(ss, 'Equipes', 'C', l.J);
    naLista(ss, 'Mercados', 'A', l.H); naLista(ss, 'Jogadores', 'C', l.M); naLista(ss, 'Casas', 'A', l.Z);
  });
  var linhas = novas.map(function (l, i) { return {l: l, i: i}; });
  linhas.sort(function (p, q) {
    var a = String(p.l.A || '9999'), b = String(q.l.A || '9999');
    return a < b ? -1 : (a > b ? 1 : p.i - q.i);
  });
  var n = Math.max(linhas.length, atual.linhas.length);
  if (n > ULTIMA - PRIMEIRA + 1) return {ok: false, erro: 'aba ' + mes + ' cheia'};
  if (n === 0) return {ok: true, salvas: 0};
  var grade = [];
  for (var r = 0; r < n; r++) {
    var row = [];
    for (var c = 0; c < 26; c++) row.push('');
    if (r < linhas.length) {
      var l = linhas[r].l;
      for (var k in l) {
        var idx = COLS.indexOf(k);
        if (idx >= 0) row[idx] = (k === 'A' && l[k]) ? paraData(l[k]) : (l[k] === null ? '' : l[k]);
      }
    }
    grade.push(row);
  }
  BLOCOS.forEach(function (b) {
    var vals = grade.map(function (r) { return r.slice(b[0] - 1, b[1]); });
    sh.getRange(PRIMEIRA, b[0], vals.length, b[1] - b[0] + 1).setValues(vals);
  });
  return {ok: true, salvas: linhas.length};
}
