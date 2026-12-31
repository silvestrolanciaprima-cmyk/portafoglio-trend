// Piano operativo con i turbo Vontobel a scadenza (closed-end) + ETF/ETC a leva 1.
// Caricato dopo lo script principale di index.html: ridefinisce aggiornaPiano, quindi
// vale sia per il piano del mese corrente sia per i portafogli dei mesi passati
// (con la colonna Rend. calcolata sui rendimenti degli strumenti).
//
// Ogni gamba con turbo (value, growth, oro, argento) e' divisa in due pezzi:
// una parte in ETF/ETC 1x e una parte nel turbo. La quota di capitale in turbo
// (f) e' la stessa per tutte le gambe con turbo e si sceglie in modo che il
// capitale investito sia uguale a A = NAV + prestito.

const TURBO_T = {
  dji_t:    { nome: "Vontobel Turbo Certificate Dow Jones", isin: "DE000BE73M19", ticker: "Vontobel · Turbo Certificate",
              leva: 6.03, scad: "17/06/2027", ko: 42000, sotto: "Dow Jones Industrial Average" },
  ndx_t:    { nome: "Vontobel Turbo Certificate Nasdaq 100", isin: "DE000BE5BED5", ticker: "Vontobel · Turbo Certificate",
              leva: 3.80, scad: "17/06/2027", ko: 20800, sotto: "Nasdaq-100" },
  gold_t:   { nome: "Vontobel Turbo Certificate Oro", isin: "DE000BE6DHK7", ticker: "Vontobel · Turbo Certificate",
              leva: 3.88, scad: "18/06/2027", ko: 2740, sotto: "Oro (Troy Ounce)" },
  silver_t: { nome: "Vontobel Turbo Certificate Argento", isin: "DE000BE44NQ2", ticker: "Vontobel · Turbo Certificate",
              leva: 2.87, scad: "18/06/2027", ko: 28, sotto: "Argento (Troy Ounce)" },
  rut:      { nome: "SPDR Russell 2000 US Small Cap", isin: "IE00BJ38QD84", ticker: "R2US (Milano)" },
  sgold:    { nome: "Invesco Physical Gold ETC", isin: "IE00B579F325", ticker: "SGLD (Milano)" },
  ssilv:    { nome: "WisdomTree Physical Silver", isin: "JE00B1VS3333", ticker: "PHAG (Milano)" },
  lng:      { nome: "long", isin: "—", ticker: "—" },
  sht:      { nome: "short", isin: "—", ticker: "—" },
};

// Chiave del rendimento in rendimenti.json per gli strumenti che non ne hanno una propria.
const TURBO_BASE = { sgold: "oro1", ssilv: "argento1", brk: "brk1" };

// Ogni giorno il robot verifica su Vontobel il certificato in uso (e, se serve, lo cambia):
// turbo.json riporta ISIN, nome, barriera e scadenza di quello scelto. Qui si aggiornano
// i dati del piano con quelli di turbo.json.
function applicaTurbo(d) {
  if (!d) return;
  for (const k of Object.keys(TURBO_T)) {
    const t = d[k];
    if (!t || TURBO_T[k].scad === undefined) continue;
    if (t.isin) TURBO_T[k].isin = t.isin;
    if (t.nome) TURBO_T[k].nome = t.nome;
    const b = Number(t.barriera);
    if (Number.isFinite(b) && b > 0) TURBO_T[k].ko = b;
    if (t.scadenza) {
      const p = String(t.scadenza).split("-");
      if (p.length === 3) TURBO_T[k].scad = p[2] + "/" + p[1] + "/" + p[0];
    }
  }
}

function scadenzeTurbo() {
  const s = [...new Set(Object.values(TURBO_T).filter(t => t.scad).map(t => t.scad))];
  return s.length ? s.join(", ") : "giugno 2027";
}

// Leva di oggi: il robot la scrive ogni giorno in turbo.json con l'ultimo prezzo del
// sottostante (leva = sottostante / (sottostante - barriera)); se manca, resta quella fissa.
function levaTurbo(k) {
  if (typeof turboLeve !== "undefined" && turboLeve && turboLeve[k]) {
    const v = Number(turboLeve[k].leva);
    if (Number.isFinite(v) && v > 1) return v;
  }
  return TURBO_T[k].leva;
}

// Semaforo di rischio dei turbo: distanza del sottostante dalla barriera in % del sottostante
// (distanza = (prezzo - barriera) / prezzo = 1 / leva). Sotto il 5% e' rosso: arriva
// anche una email di avviso (notifiche.py).
const TURBO_SOGLIA_ALERT = 5;
function distanzaTurbo(k) {
  if (typeof turboLeve !== "undefined" && turboLeve && turboLeve[k]) {
    const t = turboLeve[k];
    const p = Number(t.prezzo), b = Number(t.barriera);
    if (Number.isFinite(p) && p > 0 && Number.isFinite(b)) return 100 * (p - b) / p;
  }
  const lv = levaTurbo(k);
  return Number.isFinite(lv) && lv > 0 ? 100 / lv : null;
}
function semaforoTurbo(k) {
  if (!TURBO_T[k] || TURBO_T[k].scad === undefined) return null;
  const d = distanzaTurbo(k);
  if (d === null || !Number.isFinite(d)) return null;
  const colore = d < TURBO_SOGLIA_ALERT ? "#dc2626" : (d < 10 ? "#d97706" : "#16a34a");
  const testo = (d <= 0 ? "barriera toccata" : fmt(Math.max(0, d), 1) + "%") + " ●";
  return { distanza: d, colore, testo };
}

function calcolaPianoTurbo(d) {
  const A = leggiNumero("totale", 0), L = leggiNumero("prestito", 0), G = leggiNumero("garanzia", 0);
  const nav = Math.max(0, A - L);
  const w = {};
  for (const p of d.posizioni) w[p.voce] = p.peso_pct;
  const T = k => nav * (w[k] || 0) / 100;
  const tValue = T("azioni - value"), tGrowth = T("azioni - growth");
  const tStaples = T("azioni - staples"), tHealth = T("azioni - healthcare");
  const tEnergy = T("azioni - energy"), tUtil = T("azioni - utilities");
  const tBrk = T("azioni - BRK-B"), tGold = T("metallo - oro"), tSilver = T("metallo - argento");
  const tBond = T("bond EM710"), tBtc = T("bitcoin - BTC"), tEth = T("bitcoin - ETH");

  const merciPos = [], merciNeg = [];
  let tMerciPos = 0;
  for (const p of d.posizioni) {
    if (!p.voce.startsWith("trend - ")) continue;
    const k = p.voce.slice(8);
    if (!STRUMENTI[k]) continue;
    const importo = nav * (p.peso_pct || 0) / 100;
    if (importo > 0.5) { merciPos.push({ voce: p.voce, chiave: k, importo }); tMerciPos += importo; }
    else if (importo < -0.5) merciNeg.push({ voce: p.voce, chiave: k, importo });
  }
  const tMerciNeg = merciNeg.reduce((s, m) => s + m.importo, 0);
  const tBondNeg = Math.min(0, tBond);
  const shortProc = -(tMerciNeg + tBondNeg);

  // Core efficiente al posto del bond: in regime value i bond sono comprati con NTSG
  // (90% MSCI World + 60% bond), in regime growth con NTSX (90% S&P 500 + 60% bond).
  // Ogni euro di core dà 0,60 € di bond (il totale non supera il bond target) e 0,90 €
  // di azioni, che prendono il posto della gamba value/growth. L'eventuale bond che
  // resta è EM710 1x.
  const coreBudget = Math.max(0, tBond) / 0.6;
  let ntsg = 0, ntsx = 0;
  if (coreBudget > 0.5) {
    if (tValue > 0.5 && tGrowth > 0.5) {
      const qv = tValue / (tValue + tGrowth);
      ntsg = Math.min(coreBudget * qv, tValue / 0.9);
      ntsx = Math.min(coreBudget - ntsg, tGrowth / 0.9);
    } else if (tValue > 0.5) {
      ntsg = Math.min(coreBudget, tValue / 0.9);
    } else if (tGrowth > 0.5) {
      ntsx = Math.min(coreBudget, tGrowth / 0.9);
    }
  }
  const bond1x = Math.max(0, tBond - 0.6 * (ntsg + ntsx));

  const gambe = [];
  const eValue = tValue - 0.9 * ntsg, eGrowth = tGrowth - 0.9 * ntsx;
  if (tValue > 0.5 && eValue > 0.5) gambe.push({ nome: "value", turbo: "dji_t", etf: "rut", E: eValue,
    voce1: "Azioni value - Russell 2000 1x", voceT: "Azioni value - Turbo Dow Jones" });
  if (tGrowth > 0.5 && eGrowth > 0.5) gambe.push({ nome: "growth", turbo: "ndx_t", etf: "csspx", E: eGrowth,
    voce1: "Azioni growth - S&P 500 1x", voceT: "Azioni growth - Turbo Nasdaq 100" });
  if (tGold > 0.5) gambe.push({ nome: "oro", turbo: "gold_t", etf: "sgold", E: tGold,
    voce1: "Oro 1x", voceT: "Oro - Turbo" });
  if (tSilver > 0.5) gambe.push({ nome: "argento", turbo: "silver_t", etf: "ssilv", E: tSilver,
    voce1: "Argento 1x", voceT: "Argento - Turbo" });
  for (const g of gambe) g.Lt = levaTurbo(g.turbo);

  const eOneX = tStaples + tHealth + tEnergy + tUtil + tBrk + ntsg + ntsx + bond1x + tBtc + tEth + tMerciPos;
  const capNeed = f => gambe.reduce((s, g) => s + g.E / (1 + f * (g.Lt - 1)), 0) + eOneX - shortProc;
  let f = 0;
  if (gambe.length) {
    if (capNeed(1) >= A) f = 1;           // nemmeno tutta la leva basta
    else if (capNeed(0) <= A) f = 0;      // i soldi bastano anche senza turbo
    else {
      let lo = 0, hi = 1;
      for (let i = 0; i < 60; i++) {
        const mid = (lo + hi) / 2;
        if (capNeed(mid) > A) lo = mid; else hi = mid;
      }
      f = (lo + hi) / 2;
    }
  }
  for (const g of gambe) {
    g.C = g.E / (1 + f * (g.Lt - 1));
    g.y = f * g.C;           // capitale nel turbo
    g.x = g.C - g.y;         // capitale nell'ETF/ETC 1x
  }

  const righe = [];
  const add = (voce, str, importo, esposizione, tipo, chiave) => {
    if (importo > 0.5) righe.push({ voce, str, importo, esposizione, tipo, chiave });
  };
  add("Settori - staples", STRUMENTI.xlps, tStaples, tStaples, "garanzia 1x", "xlps");
  add("Settori - healthcare", STRUMENTI.xlvs, tHealth, tHealth, "garanzia 1x", "xlvs");
  add("Settori - energy", STRUMENTI.xles, tEnergy, tEnergy, "garanzia 1x", "xles");
  add("Settori - utilities", STRUMENTI.xlus, tUtil, tUtil, "garanzia 1x", "xlus");
  if (tBrk > 0.5) add("Azioni - BRK-B", TURBO_T.lng, tBrk, tBrk, "long 1x", "brk");
  for (const g of gambe) {
    add(g.voce1, g.etf === "csspx" ? STRUMENTI.csspx : TURBO_T[g.etf], g.x, g.x, "1x", g.etf);
    add(g.voceT, TURBO_T[g.turbo], g.y, g.Lt * g.y, "turbo " + fmt(g.Lt) + "x", g.turbo);
  }
  add("Core value (NTSG)", STRUMENTI.ntsg, ntsg, 1.5 * ntsg, "garanzia 1x", "ntsg");
  add("Core growth (NTSX)", STRUMENTI.ntsx, ntsx, 1.5 * ntsx, "garanzia 1x", "ntsx");
  add("Bond EM710 1x", STRUMENTI.em710, bond1x, bond1x, "1x", "em710");
  if (tBond < -0.5) righe.push({ voce: "Bond EM710", str: TURBO_T.sht, importo: tBond, esposizione: tBond, tipo: "short", chiave: "em710" });
  for (const m of merciPos) add("Merci - " + m.voce.slice(8), STRUMENTI[m.chiave], m.importo, m.importo, "1x", m.chiave);
  for (const m of merciNeg) righe.push({ voce: "Merci - " + m.voce.slice(8), str: TURBO_T.sht, importo: m.importo, esposizione: m.importo, tipo: "short", chiave: m.chiave });
  add("Bitcoin 1x", STRUMENTI.bitc, tBtc, tBtc, "1x", "bitc");
  add("Ethereum 1x", STRUMENTI.ceth, tEth, tEth, "1x", "ceth");

  const used = righe.reduce((s, r) => s + r.importo, 0);
  const gross = righe.reduce((s, r) => s + r.esposizione, 0);
  const cash = A - used;
  if (cash > 0.5) righe.push({ voce: "Cassa", str: null, importo: cash, esposizione: 0, tipo: "cassa", chiave: null });
  const oneXTotal = tStaples + tHealth + tEnergy + tUtil + tBrk + ntsg + ntsx + bond1x + tBtc + tEth + tMerciPos
    + gambe.reduce((s, g) => s + g.x, 0) + Math.max(0, cash);
  return { A, L, G, nav, righe, f, used, gross, cash, oneXTotal, tValue, tGrowth, ntsg, ntsx, bond1x, sostituitoSp: 0, gambe };
}

function rendimentoRiga(r, rend) {
  if (!rend || !r.chiave) return null;
  const v = rend[TURBO_BASE[r.chiave] || r.chiave];
  if (v === null || v === undefined) return null;
  return r.tipo === "short" ? -v : v;
}

// Ridefinisce aggiornaPiano: usata dal mese corrente (senza rend) e dai mesi passati (con rend).
function aggiornaPiano(d, ids = {}) {
  const id = (k, def) => ids[k] || def;
  const rend = ids.rend || null;
  const p = calcolaPianoTurbo(d);
  const fmtPct = (v, dec = 2) => (v >= 0 ? "+" : "") + fmt(v, dec) + "%";

  const corpo = document.getElementById(id("corpo", "piano-corpo"));
  corpo.innerHTML = "";
  for (const r of p.righe) {
    const tr = document.createElement("tr");
    const td = (txt, cls) => {
      const c = document.createElement("td");
      if (cls) c.className = cls;
      c.textContent = txt;
      return c;
    };
    tr.appendChild(td(r.voce));
    tr.appendChild(td(eur(r.importo), "num"));
    tr.appendChild(td(eur(r.esposizione), "num"));
    tr.appendChild(td(r.str ? r.str.nome : "—"));
    tr.appendChild(td(r.str ? r.str.isin : "—", "isin"));
    tr.appendChild(td(r.str ? r.str.ticker : "—", "tick"));
    tr.appendChild(td(r.tipo, "tipo"));
    const sem = semaforoTurbo(r.chiave);
    if (sem) {
      const c = td(sem.testo, "num");
      c.style.color = sem.colore;
      c.style.fontWeight = "600";
      c.title = "Distanza del sottostante dalla barriera: " + fmt(Math.max(0, sem.distanza), 1) + "%" +
        (sem.distanza < TURBO_SOGLIA_ALERT ? " (sotto il 5%: arriva una email di avviso)" : "");
      tr.appendChild(c);
    } else {
      tr.appendChild(td("—", "num"));
    }
    if (rend) {
      const rv = rendimentoRiga(r, rend);
      const c = td(rv === null ? "—" : fmtPct(rv), "num");
      if (rv !== null) c.style.color = rv >= 0 ? "#16a34a" : "#dc2626";
      tr.appendChild(c);
    }
    corpo.appendChild(tr);
  }
  const tot = document.createElement("tr");
  tot.className = "total";
  const mkTd = txt => { const c = document.createElement("td"); c.textContent = txt; return c; };
  tot.appendChild(mkTd("Totale investito"));
  tot.appendChild(mkTd(eur(p.used)));
  tot.appendChild(mkTd(eur(p.gross)));
  for (let i = 0; i < 5; i++) tot.appendChild(mkTd(""));
  if (rend) {
    let somma = 0;
    for (const r of p.righe) {
      if (r.tipo === "cassa") continue;
      const v = rendimentoRiga(r, rend);
      // short: importo ed esposizione sono negativi, il guadagno si misura sul valore assoluto
      if (v !== null) somma += Math.abs(r.importo) * v / 100;
    }
    const totPct = p.nav > 0 ? 100 * somma / p.nav : 0;
    const c = mkTd(fmtPct(totPct));
    c.style.color = totPct >= 0 ? "#16a34a" : "#dc2626";
    tot.appendChild(c);
  }
  corpo.appendChild(tot);

  const leva = p.nav > 0 ? p.gross / p.nav : 0;
  document.getElementById(id("leva", "piano-leva")).textContent = fmt(leva) + "× NAV";
  document.getElementById(id("riepilogo", "piano-riepilogo")).textContent =
    "NAV " + eur(p.nav) + " € · esposizione lorda " + eur(p.gross) + " € · " +
    "attività a leva 1 (garanzia) " + eur(p.oneXTotal) + " € su " + eur(p.G) + " € · " +
    "cassa " + eur(Math.abs(p.cash) < 0.5 ? 0 : p.cash) + " € · quota in turbo " +
    fmt(100 * p.f, 0) + "% del capitale investito";

  const avvisi = [];
  if (p.nav <= 0) avvisi.push("Il prestito è maggiore o uguale al totale disponibile.");
  if (p.G > p.A + 0.5) avvisi.push("La garanzia è maggiore del totale disponibile.");
  if (p.cash < -0.5) avvisi.push("Mancano " + eur(-p.cash) + " € per completare il piano: anche con tutti i turbo non basta.");
  if (p.oneXTotal < p.G - 0.5) avvisi.push("Garanzia non coperta: attività a leva 1 per " + eur(p.oneXTotal) + " €, mancano " + eur(p.G - p.oneXTotal) + " €.");
  if (!rend) {
    for (const g of p.gambe) {
      const sg = semaforoTurbo(g.turbo);
      if (sg && sg.distanza < TURBO_SOGLIA_ALERT)
        avvisi.push("Turbo " + TURBO_T[g.turbo].sotto + " a " + fmt(Math.max(0, sg.distanza), 1) +
          "% dalla barriera: valuta di ridurre o uscire.");
    }
  }
  const box = document.getElementById(id("avvisi", "piano-avvisi"));
  box.textContent = avvisi.join(" ");
  box.hidden = avvisi.length === 0;

  const stile = p.tValue > 0 && p.tGrowth > 0 ? "value + growth" : (p.tGrowth > 0 ? "growth" : "value");
  document.getElementById(id("titolo", "piano-titolo")).textContent =
    ids.titoloTesto || ("Cosa comprare · regime " + stile);
  document.getElementById(id("nota", "piano-nota")).innerHTML =
    "Turbo Vontobel a scadenza + ETF/ETC a leva 1. " +
    "Value: Russell 2000 1x + turbo sul Dow Jones; growth: S&P 500 1x + turbo sul Nasdaq 100; " +
    "oro e argento: ETC 1x + turbo. I turbo sono long, in euro, con scadenza " + scadenzeTurbo() + "; " +
    "la leva indicata è aggiornata ogni giorno con l'ultimo prezzo del sottostante " +
    "(leva = sottostante / (sottostante − barriera))" +
    (typeof turboData !== "undefined" && turboData ? " al " + fmtData(turboData) : "") +
    " e varia col prezzo del sottostante. " +
    "La quota di capitale investita in turbo è la stessa per tutte le gambe con turbo ed è scelta " +
    "così che il capitale investito sia uguale a totale disponibile (NAV + prestito): il resto va in ETF/ETC 1x. " +
    "Al posto del bond c'è il core efficiente: NTSG in regime value (90% MSCI World + 60% bond), " +
    "NTSX in regime growth (90% S&P 500 + 60% bond); ogni euro di core dà 0,60 € di bond e 0,90 € di azioni, " +
    "che prendono il posto della gamba value/growth, e il totale non supera il bond target. " +
    "L'eventuale bond che resta è EM710 1x. " +
    "Settori, bitcoin ed ethereum sono ETF/ETP a leva 1; BRK-B è segnato long (nessun ETF); " +
    "le merci del trend sono ETC 1x per il peso positivo e short per il negativo. " +
    "La colonna 'Distanza barriera' dice di quanto il sottostante è sopra la barriera: " +
    "verde oltre il 10%, giallo tra il 5% e il 10%, rosso sotto il 5% (in quel caso arriva una email di avviso). " +
    "La garanzia Lombard resta in attività a leva 1. Importi arrotondati all'euro.";
  document.getElementById(id("card", "piano")).hidden = false;
}

function aggiornaPianoTurbo(d) {
  aggiornaPiano(d);
}

// Mesi passati: stesso piano turbo, con la colonna Rend. del mese selezionato.
function mostraMeseStorico() {
  const sel = document.getElementById("mese-storico");
  const m = storicoMesi[Number(sel.value)];
  if (!m) return;
  const chiave = chiaveMese(m.dati_fino_al);
  const rend = rendDati ? rendDati[chiave] || null : null;
  aggiornaPiano(m, Object.assign({}, IDS_STORICO, { rend }));
  let nota = "Piano con turbo Vontobel a scadenza + ETF/ETC a leva 1, con le regole attuali " +
    "(ricalcolato sui dati chiusi a fine mese precedente). " +
    "Rendimenti del mese = rendimento degli strumenti del piano, apertura-apertura in euro " +
    "(dal primo giorno di borsa del mese al primo del mese dopo). " +
    "Per i turbo il rendimento è stimato con la formula del certificato: " +
    "(sottostante − barriera) a inizio mese dopo diviso (sottostante − barriera) a inizio mese, meno 1; " +
    "le barriere sono quelle dei certificati scelti oggi (scadenza " + scadenzeTurbo() + "), quindi per i mesi passati " +
    "i rendimenti dei turbo sono una stima. " +
    "Oro e argento 1x usano il prezzo spot in euro; BRK-B usa Berkshire in euro. " +
    "NTSG e NTSX usano i rendimenti degli ETF in euro. " +
    "Bond e merci short = rendimento cambiato di segno. Totale = rendimento del piano sul NAV.";
  if (rendMese && rendMese === chiave && rendUltimo)
    nota += " Mese in corso: rendimenti fino al " + fmtData(rendUltimo) + ".";
  document.getElementById("storico-nota").textContent = nota;
}

document.getElementById("mese-storico").addEventListener("change", mostraMeseStorico);

// Limite bond nell'anteprima del mese successivo ("Prossimo mese · anteprima"):
// il bond esce dal trend following sopra il 4% del decennale in euro (SOGLIA_BOND_TREND
// in prova_trend.py) e va in cash sotto l'1% (SOGLIA_BOND in overlay_short68.py).
// Le soglie arrivano da anteprima.json se presenti; altrimenti restano 4% e 1%.
const BOND_LIMITE_TREND = 4;
const BOND_LIMITE_CASH = 1;
function _bondSoglia(d, chiave, def) {
  const n = Number(d[chiave]);
  return Number.isFinite(n) && n > 0 ? n : def;
}
function mostraLimiteBond() {
  const d = anteprimaDati;
  const card = document.getElementById("anteprima-card");
  const grid = card && card.querySelector(".grid");
  if (!d || !grid) return;
  let el = document.getElementById("ant-limite-bond");
  if (!el) {
    el = document.createElement("div");
    el.id = "ant-limite-bond";
    el.className = "note";
    el.style.marginBottom = "10px";
    grid.insertAdjacentElement("afterend", el);
  }
  const sT = _bondSoglia(d, "soglia_bond_trend_pct", BOND_LIMITE_TREND);
  const sC = _bondSoglia(d, "soglia_bond_cash_pct", BOND_LIMITE_CASH);
  const dec = Number(d.decennale_euro_pct);
  const stato = !d.bond_investito ? "in cash" :
    (d.bond_fuori_trend ? "fuori dal trend" : "nel trend");
  el.innerHTML =
    "<b>Limite bond: " + fmt(sT, 0) + "%</b> del decennale in euro. Sopra il " + fmt(sT, 0) +
    "% il bond esce dal trend following, sotto resta nel trend; il bond va in cash se il " +
    "decennale in euro è ≤ " + fmt(sC, 0) + "%. Nella stima: decennale in euro " +
    (Number.isFinite(dec) ? fmt(dec) + "%" : "n/d") + " → bond " + stato + ".";
}
// Soglie che cambierebbero la stima del mese successivo, calcolate da aggiorna.py
// (anteprima.json -> soglie): quanto l'altro stile deve battere quello attuale
// (value/growth), quanto l'argento deve muoversi rispetto all'oro e quanto l'ETH
// rispetto al BTC per cambiare l'allocazione.
function mostraSoglie() {
  const d = anteprimaDati;
  const card = document.getElementById("anteprima-card");
  if (!d || !card) return;
  const sg = d.soglie;
  const rif = document.getElementById("ant-limite-bond") || card.querySelector(".grid");
  if (!sg || !rif) return;
  let el = document.getElementById("ant-soglie");
  if (!el) {
    el = document.createElement("div");
    el.id = "ant-soglie";
    el.className = "note";
    el.style.marginBottom = "10px";
    rif.insertAdjacentElement("afterend", el);
  }
  const pz = (v, dec = 1) => {
    const n = Number(v);
    return Number.isFinite(n) ? fmt(n, dec) + "%" : "n/d";
  };
  const righe = [];
  const st = sg.stile;
  if (st && st.da && st.a) {
    righe.push("<b>Stile value/growth</b> — ora value " + pz(st.value_pct, 0) +
      ", growth " + pz(st.growth_pct, 0) + ". Per passare a " + st.a + " 100%, " +
      st.a + " deve battere " + st.da + " di oltre " + pz(st.soglia_pct, 1) +
      " da qui alla fine del mese.");
  }
  const ag = sg.argento;
  if (ag && ag.passi && ag.passi.length) {
    const det = p => pz(p.soglia_pct, 1) + " rispetto all'oro (argento " +
      pz(p.argento_metallo_pct, 0) + " del metallo: " + pz(p.argento_pct_nav, 1) +
      " del NAV, oro " + pz(p.oro_pct_nav, 1) + ")";
    const su = ag.passi.filter(p => p.direzione !== "giu").map(det);
    const giu = ag.passi.filter(p => p.direzione === "giu").map(det);
    const parti = [];
    if (su.length) parti.push("salire di oltre " + su.join("; di oltre "));
    if (giu.length) parti.push("scendere di oltre " + giu.join("; di oltre "));
    righe.push("<b>Oro/argento</b> — ora argento " + pz(ag.argento_pct_metallo, 0) +
      " del metallo (argento " + pz(ag.argento_pct_nav, 1) + ", oro " +
      pz(ag.oro_pct_nav, 1) + " del NAV). L'argento deve " + parti.join("; oppure ") +
      " da qui alla fine del mese.");
  }
  const et = sg.eth;
  if (et && et.passi && et.passi.length) {
    const det = p => pz(p.soglia_pct, 1) + " rispetto al BTC (BTC " + pz(p.btc_pct_nav, 1) +
      ", ETH " + pz(p.eth_pct_nav, 1) + " del NAV)";
    const su = et.passi.filter(p => p.direzione !== "giu").map(det);
    const giu = et.passi.filter(p => p.direzione === "giu").map(det);
    const parti = [];
    if (su.length) parti.push("se l'ETH sale di oltre " + su.join("; di oltre "));
    if (giu.length) parti.push("se l'ETH scende di oltre " + giu.join("; di oltre "));
    righe.push("<b>Bitcoin/ETH</b> — ora BTC " + pz(et.btc_pct_nav, 1) + ", ETH " +
      pz(et.eth_pct_nav, 1) + " del NAV. Cambia " + parti.join("; oppure ") +
      " da qui alla fine del mese.");
  }
  el.innerHTML = righe.length ?
    "<b>Cosa cambia la stima" + (d.dati_fino_al ? " (dati al " + d.dati_fino_al + ")" : "") +
    ":</b><br>" + righe.join("<br>") : "";
  el.hidden = righe.length === 0;
}
const aggiornaImportoBase = window.aggiornaImporto;
window.aggiornaImporto = function () {
  aggiornaImportoBase.apply(this, arguments);
  mostraLimiteBond();
  mostraSoglie();
};
