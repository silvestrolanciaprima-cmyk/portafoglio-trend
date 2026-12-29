#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
portafoglio_trend.py
====================
Portafoglio target al 31 ottobre 2026 (valido per novembre) con:
  - sleeve trend dal 10% al 25% del NAV con la regola difensiva (25% quando il BASE, senza
    sleeve, e' almeno il 5% sotto il suo massimo; 10% altrimenti). Trend following
    (TSMOM multi-orizzonte 1/3/6/12 su 10 mercati: rame,
    petrolio, argento, cacao, zucchero, caffe', palladio + azioni, oro, bond; il bond esce dal
    trend quando il decennale in euro supera il 4%; vol target 10%). Le gambe sotto l'1% del NAV vanno a zero e il loro peso si spalma in
    proporzione sulle altre gambe del sleeve. Il sleeve a 3 mercati
    (solo gli asset del BASE) e' stato provato e scartato: a parita' di leva e di drawdown
    dava CAGR 12,96% contro 13,91% del 10 mercati, perche' senza merci il sleeve si limita a
    fare timing su cio' che il portafoglio gia' detiene
  - 85% al portafoglio BASE (azioni value, bond EM710, oro) con overlay Bollinger e leva
  - 10% del NAV in bitcoin ed ether dal 2021-01, sempre long e finanziato a debito
    (T-bill + 1); la dose fra i due segue il momentum del loro rapporto come oro e argento
    (segnale 0 -> 50/50, +1 -> tutto bitcoin, -1 -> tutto ether)
  - l'azionario e' per il 60% a due stili (value/growth, regola media12) e per il 40% su un
    blocco difensivo/ciclico che ruota tra Berkshire, staples, healthcare, energy e utilities:
    la gamba che batte le altre sia a 6 sia a 12 mesi prende tutto il 40%; se la migliore a 6
    mesi non e' anche la migliore a 12, il 25% di quel 40% va a ciascuna delle migliori a
    1, 3, 6 e 12 mesi (a parita' di rendimento la fetta si divide), con il tetto del 30% per
    gamba. Il 40% viaggia alla stessa leva delle altre gambe e paga 0,05% per lato a ogni
    cambio di pesi; prima del 1981 (BRK-A dal 1980-03) il blocco ruota tra i 4 settori
  - tetto di leva calibrato su un DD del 30% e regola di leva ONESTA (decisione a t-1):
    con il target al 35% il DD realizzato arrivava a -37%, fuori dal limite
  - regola "dopo il rimbalzo" (variante B, soglia -10%, durata a scaglioni): se il drawdown
    del portafoglio e' partito da almeno -10% e risale per 3 mesi di fila senza nuovo minimo
    (dd[t-3] <= -10%, dd[t-2] > dd[t-3], dd[t-1] > dd[t-3], dd[t-1] > dd[t-2]), la leva va
    a 2,70x per 6 mesi se il drawdown assoluto dd[t-1] e' fra 10% e 15%, per 12 mesi se e'
    fra 15% e 20%, per 24 mesi se e' oltre il 20%; nessun rinnovo mentre il blocco e' attivo.
    Stop: se il drawdown locale (dal massimo del portafoglio a 2,70x fatto dal mese prima
    dell'ingresso) arriva a -10%, si torna subito alla leva di produzione. Segnale a fine
    mese t-1.
  - l'azionario ruota tra value e growth sul rapporto contro la sua media a 12 mesi (0/100:
    sopra la media tutto value, sotto tutto growth); il metallo e' invece dosato da seg, la
    media dei segni del momentum a 1/3/6/12 mesi del rapporto oro/argento: w = 0,5 + 0,5*seg,
    quindi seg = 0 -> 50/50 e seg = +1 -> tutto oro. Pesi che sommano 1, nessuno short.
    I segnali di fine mese t valgono per il mese t+1, senza look-ahead.
  - in coda, la misura delle alternative (rotazioni a una gamba, long/short, orizzonti
    singoli) con le stesse regole di leva: ROTAZIONE_VG resta spenta (None).

Uso: python portafoglio_trend.py
Output: portafoglio_trend.csv, portafoglio_trend.log
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

import overlay_short68 as o
from backtest_regimi_sharpe_reale_tutte import metrics
from prova_trend import (COSTO, MERCATI_PRECEDENTI, ORIZZONTI, SOGLIA_BOND_TREND,
                         costruisci, fuori_trend_bond, tsmom)
from prova_leva_target import cap_target
from prova_combo_sharpe_btc import costruisci_sei, INIZIO_BTC
from prova_pac_5y import TARGET_PAC, valori_pac
from prova_cagr_max import finestre_5y

Q_TREND = 0.15          # quota di riferimento del sleeve (usata solo se la regola e' spenta)
TARGET_CAP = 0.30
# regola difensiva approvata: la quota del sleeve sale quando il BASE e' in drawdown
SLEEVE_DINAMICO = True
Q_SLEEVE_ALTO = 0.25    # quota quando il BASE e' sotto la soglia di drawdown
Q_SLEEVE_BASSO = 0.10   # quota negli altri mesi
SOGLIA_DD_SLEEVE = 0.05
CAP_MAX = 2.50   # tetto di leva gia' approvato: il target 30% ora darebbe 2,6x
# leva effettiva = 1 + ALFA_LEVA * (leva - 1): riduce la leva sopra 1x (tilt 50% + leva x 0,65)
ALFA_LEVA = 0.65
# switch fra le due varianti di produzione, deciso ogni mese con i rendimenti chiusi:
# A = tilt 50% oro/SPX + leva ridotta (x ALFA_LEVA), B = nessun tilt + leva piena (x 1)
# bande di Bollinger sul rapporto di forza relativa x = log(cumA/cumB): z = (x - media
# SWITCH_BB_FINESTRA) / sd; z > +SWITCH_BB_K -> B, z < -SWITCH_BB_K -> A, altrimenti
# si tiene la variante precedente (le prime righe senza z restano A)
SWITCH_BB_FINESTRA = 24
SWITCH_BB_K = 1.5
# regola "dopo il rimbalzo": leva 2,70x per 6/12/24 mesi dopo un rimbalzo da almeno -10%,
# durata scelta dal drawdown assoluto; stop a -10% dal drawdown locale di regime
LEVA_RIMBALZO = 2.70
SOGLIA_RIMBALZO = 0.10
STOP_RIMBALZO = 0.10          # uscita dal regime: dd locale (dal picco di regime) <= -10%
SCAGLIONI_RIMBALZO = ((0.15, 6), (0.20, 12), (np.inf, 24))   # dd assoluto -> mesi
MESI_RIMBALZO = 12            # finestra fissa della vecchia regola, usata dagli script di analisi
# griglie della leva: quella larga serve a scegliere la leva, quella stretta (fino a 3x) a
# cercare il tetto del drawdown. Prima venivano ricostruite a ogni mese.
GRIGLIA_LEVA = np.round(np.arange(1.0, 6.01, 0.1), 2)
GRIGLIA_TETTO = np.round(np.arange(1.0, 3.01, 0.1), 2)
W_BTC = 0.10     # bitcoin fisso al 10% del NAV, sempre long (nessun filtro di trend)
# Berkshire non e' piu' un satellite: e' una delle gambe del blocco difensivo
# (rendimento_difensivo), quindi il nozionale resta dentro le azioni e viaggia alla sua leva.
W_BRK = 0.0
# rotazione value/growth della gamba azionaria: None = produzione (blend 50/50 mercato+value).
# Le varianti sono misurate da misura_rotazione() in coda a main(), non applicate da sole.
# gamba azionaria: "media6_12" = 0/100 sul lato di sma12 quando sma6 e sma12 concordano,
# dose 0,5+0,5*seg quando sono in disaccordo (nessun lato chiaro); "media12" = 0/100 sempre;
# "seg" = solo dose; None = blend fisso 50/50 mercato+value (= 75/25 value/growth).
ROTAZIONE_VG = "media12"   # regola a due stili sulla parte azionaria non difensiva (scelta dopo la verifica fiscale)
# quota dell'azionario che resta difensiva/ciclica, ruotata tra BRK, staples, healthcare, energy
# e utilities con la regola a 1/3/6/12 mesi (rendimento_difensivo). Le altre divisioni sono
# misurate in coda a main(), con gli stessi vincoli di leva e di PAC.
PESO_DIFENSIVO = 0.40
PESI_PROVA = (0.0, 0.10, 0.20, 0.30, PESO_DIFENSIVO, 0.50, 0.60)
DIFENSIVI = (("NoDur", "XLP"), ("Hlth", "XLV"), ("Enrgy", "XLE"), ("Utils", "XLU"))
NOMI_DIF = ("staples", "healthcare", "energy", "utilities", "BRK-B")
# nessuna gamba del blocco difensivo puo' superare il 30%: l'eccedenza va alle altre in
# proporzione al peso che hanno (energia e' la piu' ciclica, ma il tetto vale per tutte)
TETTO_GAMBA = 0.30
COSTO_LATO = 0.0005   # 0,05% per lato: si paga sul turnover, non sul tempo
SOGLIA_POS = 0.01     # sotto l'1% del NAV una posizione si azzera e il peso si spalma
MODI_VG = ("blend", "value fisso", "growth fisso", "media12", "media6_12", "seg",
           "mom1", "mom3", "mom6", "mom12", "mom_multi")
# esposizione alle due gambe dosata dal segnale del trend sul rapporto: w = 0,5 + 0,5*seg,
# quindi seg=0 -> 50/50, +1 -> tutta la prima gamba, -1 -> tutta la seconda. I pesi sommano 1:
# non si va short e non si leva il sleeve, cambia solo la ripartizione.
ESPOSIZIONE_SEG = True
# mercati del sleeve trend: 10, merci comprese. Con i soli 3 asset del BASE il sleeve rendeva
# 5,81% standalone contro 11,10% (e sul portafoglio 12,96% contro 13,91%)
MERCATI_PTF = MERCATI_PRECEDENTI
MESI_IT = ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio",
           "agosto", "settembre", "ottobre", "novembre", "dicembre")


FONTI_DATI = ("cache/fx_monthly.csv", "cache/etf_reali.csv", "cache/etf_settori.csv",
              "cache/brk_spy_value.csv", "cache/bitcoin.csv",
              "dati_lunghi/gold_lbma_monthly.csv", "dati_lunghi/silver_monthly.csv",
              "dati_lunghi/softs_monthly.csv", "dati_lunghi/comm_monthly.csv",
              "dati_lunghi/em710.csv", "dati_lunghi/ust10y_monthly.csv",
              "cache/ethereum.csv")


def controlla_dati(ultimo):
    """Blocca la catena se una fonte non arriva all'ultimo mese chiuso. Senza questo
    controllo un mese mancante diventa un rendimento zero silenzioso (il bond di novembre
    2026 mancava e sarebbe entrato come 0,00% invece che +1,66%)."""
    corti = {}
    for f in FONTI_DATI:
        idx = pd.read_csv(f, index_col=0, parse_dates=True).index
        fine = idx.max() + pd.offsets.MonthEnd(0)
        if fine < ultimo:
            corti[f] = fine
    if corti:
        det = "; ".join(f"{k} fermo a {v:%Y-%m}" for k, v in corti.items())
        raise RuntimeError(f"dati incompleti: l'ultimo mese chiuso e' {ultimo:%Y-%m} ma {det}. "
                           "Aggiorna le serie prima di ricalcolare il portafoglio.")


def ultimo_chiuso():
    """L'ultimo mese chiuso e' il piu' recente fra le fonti. Se una fonte e' indietro,
    controlla_dati() ferma la catena invece di allungare il campione con zeri."""
    return max(pd.read_csv(f, index_col=0, parse_dates=True).index.max()
               + pd.offsets.MonthEnd(0) for f in FONTI_DATI)


def carica_tutto():
    """Serie complete fino all'ultimo mese chiuso: l'ultima riga e' quel mese, e i pesi che
    ne escono valgono per il mese successivo. I fattori French arrivano con 1-2 mesi di
    ritardo: i mesi che mancano restano a zero in `ff`, e dal 2014 l'azionario usa gli ETF,
    quindi non pesano."""
    ultimo = ultimo_chiuso()
    controlla_dati(ultimo)
    dates = pd.date_range("1968-01-31", ultimo, freq="ME")
    _, ff, rf_french = o.carica_french(dates)
    # il cash rate degli ultimi mesi (French non li ha) resta quello dell'ultimo noto
    rf = np.r_[rf_french, np.full(len(dates) - len(rf_french), rf_french[-1])]
    ff = ff.reindex(dates).fillna(0.0)
    fx = o.fx_monthly(dates)
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0

    mkt_usd = (ff["Mkt-RF"] + ff["RF"]).reindex(dates).fillna(0.0).to_numpy()
    hml = ff["HML"].reindex(dates).fillna(0.0).to_numpy()
    fr = 0.5 * ((1 + mkt_usd) * fxr - 1 + (1 + mkt_usd + 0.37 * hml) * fxr - 1)
    px = pd.read_csv("cache/etf_reali.csv", index_col=0, parse_dates=True)
    px.index = px.index + pd.offsets.MonthEnd(0)
    px = px.reindex(dates).ffill().bfill()
    etf = 0.5 * ((px["SPY"] / px["SPY"].shift(1)).to_numpy() * fxr - 1 +
                 (px["IWD"] / px["IWD"].shift(1)).to_numpy() * fxr - 1)
    etf[0] = 0.0
    Re = np.where(np.asarray(dates < o.TAGLIO), fr, etf)

    gold = pd.read_csv("dati_lunghi/gold_lbma_monthly.csv", index_col=0, parse_dates=True).iloc[:, 0]
    gold.index = gold.index + pd.offsets.MonthEnd(0)
    gold = gold.reindex(dates.union(gold.index)).ffill().reindex(dates)
    Rg = np.nan_to_num((1 + gold.pct_change().to_numpy()) * fxr - 1)

    b_sint, y_eur = o.bond_eur_sintetico(dates)
    b_em = o.em710_reale(dates)
    b_em = (b_em.to_numpy() if hasattr(b_em, "to_numpy") else np.asarray(b_em))
    i_em = int(np.argmax(b_em != 0))
    Rb = b_em.copy()
    Rb[:i_em] = b_sint[:i_em]
    controlla_dati(ultimo)
    return dates, rf, Re, Rb, Rg, fxr, y_eur, ff, px


def stili_vg(dates, fxr, ff, px):
    """Le due gambe di stile in euro, coerenti con Re: prima del taglio mercato +/- 0,37 x HML
    (French), dal taglio gli ETF IWD (value) e IWF (growth) al 100%."""
    mkt = (ff["Mkt-RF"] + ff["RF"]).reindex(dates).fillna(0.0).to_numpy()
    hml = ff["HML"].reindex(dates).fillna(0.0).to_numpy()
    v_fr = (1 + mkt + 0.37 * hml) * fxr - 1
    g_fr = (1 + mkt - 0.37 * hml) * fxr - 1
    v_etf = (px["IWD"] / px["IWD"].shift(1)).to_numpy() * fxr - 1
    g_etf = (px["IWF"] / px["IWF"].shift(1)).to_numpy() * fxr - 1
    etf = np.asarray(dates >= o.TAGLIO)
    v, g = np.where(etf, v_etf, v_fr), np.where(etf, g_etf, g_fr)
    v[0] = g[0] = 0.0
    return v, g


def segnale_vg(v, g, modo):
    """Segnale di stile a fine mese t: +1 value, -1 growth. NON e' spostato, chi lo usa deve
    applicarlo al mese t+1. 'media12' = rapporto contro la sua media a 12 mesi; 'momN' = segno
    del rendimento relativo a N mesi; 'mom_multi' = somma dei segni a 1/3/6/12, come il TSMOM.
    In caso di pareggio si tiene il lato precedente (nessun cambio per un segnale piatto)."""
    rv, rg = pd.Series(v), pd.Series(g)

    def rel(h):
        a = (1 + rv).rolling(h).apply(np.prod, raw=True) - 1
        b = (1 + rg).rolling(h).apply(np.prod, raw=True) - 1
        return (1 + a) / (1 + b) - 1

    if modo == "media12":
        rap = (1 + rv).cumprod() / (1 + rg).cumprod()
        s = rap - rap.rolling(12).mean()
    elif modo == "mom_multi":
        s = sum(np.sign(rel(h)) for h in ORIZZONTI)
    else:
        s = rel(int(modo[3:]))
    s = np.sign(pd.Series(s).replace(0.0, np.nan).ffill())
    return s.fillna(1.0).astype(float)


def seg_rapporto(ra, rb):
    """Media dei segni del momentum a 1/3/6/12 mesi del rapporto tra due gambe: la stessa
    regola di tsmom(), applicata al rapporto invece che a un mercato."""
    rel = pd.DataFrame({"rel": (1 + np.asarray(ra)) / (1 + np.asarray(rb)) - 1})
    return sum(np.sign((1 + rel).rolling(h).apply(np.prod, raw=True) - 1)
               for h in ORIZZONTI) / len(ORIZZONTI)


def pesi_seg(seg):
    """Da seg in [-1, +1] ai pesi delle due gambe: 0 -> 50/50, +1 -> 100% della prima.
    Il segnale di fine mese t e' spostato: decide i pesi del mese t+1 (nessun look-ahead)."""
    w = (0.5 + 0.5 * seg.shift(1)).fillna(0.5).to_numpy()
    return w, 1 - w


def brk_eur_lungo(dates, fxr):
    """Rendimenti mensili di Berkshire in euro dal 1980-03, dodici mesi dopo la prima chiusura
    per avere il segnale a 12 mesi. BRK-A da data/prices_daily.csv (Yahoo, dal 1980) prima del
    2004, BRK-B dal cache di prova_btc_brk: le due classi hanno rendimenti identici (correlazione
    0,994 sul periodo comune), quindi si incatenano i RENDIMENTI e non i prezzi."""
    a = pd.read_csv("data/prices_daily.csv", index_col=0, parse_dates=True)["BRK"].dropna()
    a = a.resample("ME").last()
    a.index = a.index + pd.offsets.MonthEnd(0)
    b = pd.read_csv("cache/brk_spy_value.csv", index_col=0, parse_dates=True)["BRK-B"]
    b.index = b.index + pd.offsets.MonthEnd(0)
    ret = b.pct_change().combine_first(a.pct_change())
    ret = ret.reindex(dates)
    # se nel campione non c'e' ancora BRK (o non ci sono 12 mesi di storia dopo il primo
    # dato), il titolo resta fuori dal blocco: non si puo' farlo partire per forza
    inizio = dates[-1] + pd.offsets.MonthEnd(1)
    if ret.notna().any():
        i0 = int(np.argmax(ret.notna().to_numpy()))
        if i0 + 12 < len(dates):
            inizio = dates[i0 + 12]
    # il cambio si applica solo dove c'e' il titolo: i mesi senza BRK restano mancanti e
    # diventano zero dopo la conversione (prima diventavano rendimento del cambio)
    r = np.nan_to_num((1.0 + ret.to_numpy()) * fxr - 1)
    r[0] = 0.0
    return r, inizio


def argento_eur(dates, fxr):
    """Rendimento mensile in euro dell'argento (spot USD, stessa fonte dello sleeve)."""
    px = pd.read_csv("dati_lunghi/silver_monthly.csv", index_col=0, parse_dates=True)["Price"]
    px.index = px.index + pd.offsets.MonthEnd(0)
    px = px.reindex(dates.union(px.index)).ffill().reindex(dates)
    return np.nan_to_num((1 + px.pct_change().to_numpy()) * fxr - 1)


def ethereum_eur(dates, fxr):
    """Rendimento mensile in euro di ether (spot USD, stessa convenzione di bitcoin)."""
    px = pd.read_csv("cache/ethereum.csv", index_col=0, parse_dates=True)["ETH"]
    px.index = px.index + pd.offsets.MonthEnd(0)
    px = px.reindex(dates.union(px.index)).ffill().reindex(dates)
    return np.nan_to_num((1 + px.pct_change().to_numpy()) * fxr - 1)


def peso_value(v, g, modo):
    """Peso del value nella gamba azionaria a fine mese t, in [0, 1] (da spostare di un mese).
    "media6_12": 1 o 0 sul lato di sma12 se anche sma6 concorda, altrimenti la dose da seg;
    "media12": 1 o 0 sul lato di sma12; "seg": 0,5 + 0,5*seg; None: 0,75 = blend di produzione
    (meta' mercato + meta' value sta a 75/25 tra value e growth)."""
    if modo is None:
        return np.full(len(v), 0.75)
    rap = pd.Series((1 + np.asarray(v)).cumprod() / (1 + np.asarray(g)).cumprod())
    ma12 = rap.rolling(12).mean()
    if modo == "seg":
        return (0.5 + 0.5 * seg_rapporto(v, g)["rel"]).to_numpy()
    sopra12 = (rap > ma12).to_numpy().astype(float)
    if modo == "media12":
        return sopra12
    if modo == "media6_12":
        sopra6 = (rap > rap.rolling(6).mean()).to_numpy().astype(float)
        dosata = (0.5 + 0.5 * seg_rapporto(v, g)["rel"]).to_numpy()
        return np.where(sopra6 == sopra12, sopra12, dosata)
    raise ValueError(modo)


def pesi_orizzonti(R, valido):
    """Rotazione su un insieme qualunque di gambe, NON spostata (matrice mesi x gambe):
    la gamba migliore sia a 6 sia a 12 mesi prende tutto; altrimenti il 25% a ciascuna delle
    migliori a 1, 3, 6 e 12 mesi (i pareggi si dividono la fetta). Una gamba entra in un
    orizzonte solo se ha h+1 mesi pieni di storia, cosi' le gambe corte non falsano i confronti."""
    R = np.asarray(R, dtype=float)
    valido = np.asarray(valido, dtype=bool)
    P = pd.DataFrame(np.cumprod(1 + np.where(valido, R, 0.0), axis=0))
    storia = pd.DataFrame(valido, dtype=float).cumsum().to_numpy()
    best = {}
    for h in ORIZZONTI:
        m = (P / P.shift(h) - 1).to_numpy()
        elig = valido & np.isfinite(m) & (storia >= h + 1)
        mm = np.where(elig, m, -np.inf)
        best[h] = elig & (mm == mm.max(axis=1, keepdims=True))
    uno = best[6] & best[12]
    quarti = np.mean([best[h] for h in ORIZZONTI], axis=0)
    den = quarti.sum(axis=1, keepdims=True)
    quarti = np.divide(quarti, den, out=np.zeros_like(quarti), where=den > 0)
    return np.where((uno.sum(axis=1) == 1)[:, None], uno.astype(float), quarti)


def cappa_pesi(W, tetto):
    """Nessuna gamba sopra 'tetto': l'eccedenza va alle gambe non ancora al tetto in
    proporzione al peso che hanno, in parti uguali se sono tutte a zero. Ripartizione
    iterativa, perche' chi riceve puo' a sua volta superare il tetto."""
    W = np.array(W, dtype=float, copy=True)
    for _ in range(50):
        over = W > tetto + 1e-12
        if not over.any():
            break
        eccesso = np.where(over, W - tetto, 0.0).sum(axis=1)
        W = np.minimum(W, tetto)
        libere = W < tetto - 1e-12
        n_libere = np.maximum(libere.sum(axis=1), 1)
        tot = np.where(libere, W, 0.0).sum(axis=1)
        quota = np.divide(W, tot[:, None], out=np.zeros_like(W), where=tot[:, None] > 1e-12)
        quota = np.where(libere, quota, 0.0)
        quota = np.where(libere & (tot[:, None] <= 1e-12), 1.0 / n_libere[:, None], quota)
        W = W + eccesso[:, None] * quota
    return W


def rendimento_difensivo(dates, fxr, Rbrk, inizio_brk):
    """Rendimento mensile in euro del blocco difensivo/ciclico (30% dell'azionario): staples,
    healthcare, energy e utilities dal portafoglio a 12 industrie French (total return, dal
    1926; gli ETF di settore XLP/XLV/XLE/XLU coprono i mesi che French non ha ancora
    pubblicato) piu' Berkshire dal 1981. Pesi dalla regola a 1/3/6/12 mesi, gia' spostati."""
    sec = o._leggi_tabella("dati_lunghi/french_12_industry.csv",
                           "Average Value Weighted Returns -- Monthly")
    etf = pd.read_csv("cache/etf_settori.csv", index_col=0, parse_dates=True)
    etf.index = etf.index + pd.offsets.MonthEnd(0)
    R, ok = [], []
    for fr, tk in DIFENSIVI:
        a = sec[fr].reindex(dates)
        b = (etf[tk] / etf[tk].shift(1) - 1).reindex(dates)
        r = a.combine_first(b)          # French dove c'e', ETF solo per i mesi mancanti
        R.append(r.fillna(0.0).to_numpy())
        ok.append(r.notna().to_numpy())
    R.append(np.asarray(Rbrk, dtype=float))
    ok.append(np.asarray(dates >= inizio_brk))
    R, ok = np.column_stack(R), np.column_stack(ok)
    Re = np.where(ok, (1 + R) * np.asarray(fxr)[:, None] - 1, 0.0)
    # BRK-B esce gia' convertito in euro da brk_eur_lungo: il cambio non si applica due volte
    Re[:, -1] = np.where(ok[:, -1], R[:, -1], 0.0)
    W_raw = cappa_pesi(pesi_orizzonti(Re, ok), TETTO_GAMBA)
    W = sposta_pesi(W_raw)                      # ... e valgono a t+1
    turn = np.abs(np.diff(W, axis=0)).sum(axis=1)
    turn = np.r_[0.0, turn]                     # 0,05% per lato su ogni unita' di peso mossa
    return (W * Re).sum(axis=1) - COSTO_LATO * turn, W, ok, Re, W_raw


def sposta_pesi(W):
    """Pesi decisi a fine mese t, da tenere nel mese t+1 (nessun look-ahead)."""
    return np.vstack([W[:1], W[:-1]])


def ruota_stile(Re, v, g, modo):
    """Sostituisce l'azionario con la gamba scelta dal segnale di fine mese t (usato a t+1)."""
    s = segnale_vg(v, g, modo).shift(1).fillna(1.0).to_numpy()
    return np.where(s > 0, v, g)


def spalma_piccoli(w, quota, soglia=None):
    """Pesi di un blocco in % del NAV: le gambe sotto la soglia vanno a zero e il loro
    peso si spalma in proporzione sulle altre gambe dello stesso blocco. Il totale del
    blocco non cambia, quindi la leva del mese resta quella decisa."""
    soglia = SOGLIA_POS if soglia is None else soglia
    w = np.asarray(w, float).copy()
    att = np.abs(w) * abs(float(quota))
    pic = (att > 0) & (att < soglia)
    if not pic.any() or pic.all():
        return w, 0
    ten = np.abs(w[~pic]).sum()
    if ten <= 0:                 # restano solo zeri: non c'e' su cosa spalmare
        return w, 0
    w[~pic] *= np.abs(w).sum() / ten
    w[pic] = 0.0
    return w, int(pic.sum())


def spalma_sleeve(W, q):
    """La regola dell'1% su ogni mese del sleeve. La riga r dei pesi vale per il mese r
    e la quota abbinata e' q[r-1], la stessa che usa rendimenti_ptf."""
    out = W.copy()
    V = np.nan_to_num(out.to_numpy(dtype=float, copy=True))
    quota = np.r_[0.0, np.asarray(q, float)[:-1]]
    n = 0
    for r in range(min(len(V), len(quota))):
        V[r], k = spalma_piccoli(V[r], quota[r])
        n += k
    # i pesi modificati vanno rimessi nel DataFrame: to_numpy(copy=True) e' una copia
    return pd.DataFrame(V, index=out.index, columns=out.columns), n


def quota_sleeve(r0_base, dates):
    """Quota del sleeve per ogni mese: 25% se a fine mese precedente il BASE (senza
    sleeve, a leva 1) era almeno il 5% sotto il suo massimo, altrimenti 10%. La riga t
    vale per il mese da t a t+1 e usa solo rendimenti chiusi a t: nessun look-ahead."""
    nav = np.cumprod(1 + np.asarray(r0_base, float))
    dd = nav / np.maximum.accumulate(nav) - 1.0
    q = np.where(dd < -SOGLIA_DD_SLEEVE, Q_SLEEVE_ALTO, Q_SLEEVE_BASSO)
    out = np.full(len(dates), float(Q_SLEEVE_BASSO))
    out[1:] = q
    return out


def rendimenti_ptf(dates, rf, Re, Rb, Rg, Rs, pesi, w_brk, w_btc, Rbrk, Rbtc,
                   satelliti=True, q=None):
    """r0 (a leva 1), Lb (per unita' di leva), overlay e pesi finali del portafoglio.
    Con satelliti=False toglie BTC e BRK: serve a misurare cosa aggiungono a parita' di leva.
    r0 include i costi dei ribilanciamenti dell'overlay (5 bp per lato sulla variazione di e0)
    e il T-bill sul collaterale del sleeve, che prima non veniva accreditato."""
    # q puo' essere un numero (quota fissa) o una serie mensile decisa dal segnale: la
    # riga t vale per il rendimento da t a t+1, quindi chi la costruisce usa solo dati
    # chiusi a t
    q = (np.full(len(dates), float(Q_TREND)) if q is None else np.asarray(q, float))
    qq = q[:-1]
    av, bv, gv = pesi[:, 0] * (1 - q), pesi[:, 1] * (1 - q), pesi[:, 2] * (1 - q)
    _, r15, _ = o.sim(np.column_stack([av * 1.5, bv, gv * 1.5]), np.column_stack([Re, Rb, Rg]), rf)
    e0 = o.mask_boll(np.concatenate([[1.0], np.cumprod(1 + r15 + qq * Rs[1:])]))
    a0, b0, g0 = av * e0, bv * e0, gv * e0
    if satelliti:
        a1, wbr, wbt = a0 - w_brk, w_brk, w_btc
    else:
        a1, wbr, wbt = a0, np.zeros_like(w_brk), np.zeros_like(w_btc)
    res = 1 - a0[:-1] - b0[:-1] - g0[:-1]
    costo_btc = (rf[:-1] + o.SPREAD) / 12.0
    # l'overlay cambia l'esposizione di (1-q) di portafoglio: i 5 bp per lato si pagano sulla
    # variazione di e0 (a leva 1; la leva moltiplica il costo insieme alle posizioni)
    costo_overlay = COSTO_LATO * np.abs(np.diff(e0, prepend=e0[0]))[:len(rf) - 1] * (1 - qq)
    # spostare il sleeve dal 10% al 25% vuol dire spostare il 15% del NAV: 5 bp per lato
    costo_quota = COSTO_LATO * np.abs(np.diff(q, prepend=q[0]))[:len(rf) - 1]
    r0 = (a1[:-1] * Re[1:] + wbr[:-1] * Rbrk[1:] + b0[:-1] * Rb[1:] + g0[:-1] * Rg[1:]
          + res * rf[:-1] / 12.0     # il collaterale del sleeve (q) rende il T-bill per intero
          + qq * Rs[1:]
          + wbt[:-1] * (Rbtc[1:] - costo_btc)
          - costo_overlay - costo_quota)
    Lb = (a1[:-1] * Re[1:] + g0[:-1] * Rg[1:]
          - (a1[:-1] + g0[:-1]) * (rf[:-1] + o.SPREAD) / 12.0)
    return r0, Lb, e0, a0, b0, g0, a1


def _scegli_leva(dd, carry):
    """Leva e tetto da una curva di drawdown gia' calcolata: 'dd' ha il drawdown massimo di
    ogni leva di GRIGLIA_LEVA, 'carry' la media a 60 mesi del rendimento della leva. Il tetto
    viene dalla curva sul DD target 30% (interpolato sulla griglia stretta, tetto 2,50x); la
    leva e' la piu' alta con DD atteso entro il 35% meno il margine. Carry negativo: leva 1."""
    dcap = dd[:len(GRIGLIA_TETTO)]
    mstar = 1.0
    for k in range(1, len(GRIGLIA_TETTO)):
        if dcap[k - 1] > -TARGET_CAP >= dcap[k]:
            mstar = GRIGLIA_TETTO[k - 1] + (GRIGLIA_TETTO[k] - GRIGLIA_TETTO[k - 1]) * (
                (-TARGET_CAP - dcap[k - 1]) / (dcap[k] - dcap[k - 1]))
            break
    cap = min(float(np.floor(mstar * 10) / 10), CAP_MAX)
    ok = (GRIGLIA_LEVA <= cap + 1e-9) & (dd >= -o.TARGET_DD * o.MARGINE)
    return (float(GRIGLIA_LEVA[ok].max()) if ok.any() and carry > 0 else 1.0), cap


def _stato_leva(r0, Lb):
    """Un solo passaggio in avanti. Restituisce la leva di ogni mese piu' quella del mese
    successivo (len(r0) + 1 valori), il drawdown massimo di ogni leva sul campione intero e
    il carry finale. La riga n e' decisa con i soli r0[:n], cioe' con i mesi chiusi prima di
    quello a cui si applica: nessun look-ahead e nessun prefisso ricalcolato. NAV, massimo e
    peggior drawdown si portano avanti per ogni livello di leva; il carry e' una media
    mobile a FINESTRA_CARRY mesi."""
    r0, Lb = np.asarray(r0, float), np.asarray(Lb, float)
    nav, picco = np.ones(len(GRIGLIA_LEVA)), np.ones(len(GRIGLIA_LEVA))
    dd = np.zeros(len(GRIGLIA_LEVA))                 # peggior drawdown visto, per leva
    coda = deque(maxlen=o.FINESTRA_CARRY)            # ultimi 60 mesi di Lb
    somma = 0.0
    out = np.ones(len(r0) + 1)
    for n in range(len(r0)):
        if n >= 13:                                  # sotto 13 mesi la regola non sceglie
            out[n] = _scegli_leva(dd, somma / len(coda))[0]
        nav = nav * (1.0 + r0[n] + (GRIGLIA_LEVA - 1.0) * Lb[n])
        picco = np.maximum(picco, nav)
        dd = np.minimum(dd, nav / picco - 1.0)
        if len(coda) == coda.maxlen:
            somma -= coda[0]
        coda.append(Lb[n])
        somma += Lb[n]
    carry = somma / len(coda) if coda else 0.0
    if len(r0) >= 13:
        out[-1] = _scegli_leva(dd, carry)[0]
    return out, dd, carry


def leva_expanding(r0, Lb):
    """Leva mese per mese: la riga n vale per il rendimento r0[n] ed e' decisa con r0[:n],
    cioe' con i soli mesi chiusi prima di quello a cui si applica."""
    return _stato_leva(r0, Lb)[0][:-1]


def leva_prossima(r0, Lb):
    """Leva da usare nel mese successivo all'ultimo rendimento disponibile."""
    return float(_stato_leva(r0, Lb)[0][-1])


def leva_con_rimbalzo(r0, Lb):
    """Leva di produzione con la regola "dopo il rimbalzo" (variante B, soglia -10%,     durata a scaglioni: dd assoluto 10-15% -> 6 mesi, 15-20% -> 12 mesi, oltre 20% -> 24 mesi) e
    stop a -10% dal drawdown locale: la serie della leva expanding con LEVA_RIMBALZO fisso nei mesi
    del regime, piu' la leva del mese successivo all'ultimo rendimento disponibile. Il
    drawdown che genera il segnale si misura sul portafoglio alla leva expanding; il segnale
    per il mese t usa solo dd[t-3..t-1], cioe' mesi gia' chiusi. Durante il regime il
    drawdown locale si misura sul NAV effettivo a leva di regime dal livello del mese prima
    dell'ingresso: se arriva a -10% si esce dal regime (nessun look-ahead)."""
    r0, Lb = np.asarray(r0, float), np.asarray(Lb, float)
    n = len(r0)
    lv = np.asarray(leva_expanding(r0, Lb), float)
    lv_next = float(leva_prossima(r0, Lb))
    r_base = r0 + (lv - 1.0) * Lb
    nav_b = np.cumprod(1.0 + r_base)
    dd = nav_b / np.maximum.accumulate(nav_b) - 1.0
    leva = np.empty(n + 1)
    regime, entry, k, peak, nav = False, -1, 0, 1.0, 1.0
    for t in range(n + 1):
        if (not regime and t >= 3
                and dd[t - 3] <= -SOGLIA_RIMBALZO and dd[t - 2] > dd[t - 3]
                and dd[t - 1] > dd[t - 3] and dd[t - 1] > dd[t - 2]):
            d = -float(dd[t - 1])
            k = next(m for soglia, m in SCAGLIONI_RIMBALZO if d < soglia)
            regime, entry, peak = True, t, nav
        leva[t] = LEVA_RIMBALZO if regime else (lv[t] if t < n else lv_next)
        if t == n:
            break
        nav *= 1.0 + r0[t] + (leva[t] - 1.0) * Lb[t]
        if regime:
            peak = max(peak, nav)
            if nav / peak - 1.0 <= -STOP_RIMBALZO or t - entry + 1 >= k:
                regime = False
    return leva[:n], float(leva[n])


def leva_di_produzione(r0, Lb):
    """Leva di produzione: lo stesso criterio di leva_expanding, applicato all'intero campione
    invece che mese per mese (una leva sola, costante). La usa misura_rotazione() per
    confrontare le regole value/growth a parita' di vincoli."""
    _, dd, carry = _stato_leva(r0, Lb)
    return _scegli_leva(dd, carry)


def misura_rotazione(dates, rf, Re, Rb, Rg, Rs, pesi, nd, fxr, ff, px,
                     w_brk, w_btc, Rbrk, Rbtc, inizio_b, q=None):
    """Le divisioni difensive e le regole value/growth alternative con i vincoli di
    produzione: la leva expanding della produzione mese per mese e il controllo del PAC su
    ogni finestra di 5 anni."""
    print("\n" + "=" * 100)
    print("ROTAZIONE VALUE/GROWTH CON I VINCOLI DI PRODUZIONE "
          f"(tetto {CAP_MAX:.2f}x, DD target {100 * TARGET_CAP:.0f}%, PAC > {TARGET_PAC:,.0f})")
    print(f"  azionario: value/growth ({ROTAZIONE_VG}) piu' un blocco difensivo/ciclico che ruota tra")
    print("  BRK, staples, healthcare, energy e utilities alla stessa leva; prima le divisioni")
    print("  difensive (la produzione e' quella in uso), poi le regole value/growth alternative;")
    print("  segnale di fine mese t applicato al mese t+1 (nessun look-ahead).")
    v, g = stili_vg(dates, fxr, ff, px)
    righe = []
    Re_d, W_dif = rendimento_difensivo(dates, fxr, Rbrk, inizio_b)[:2]
    wv = np.nan_to_num(peso_value(v, g, ROTAZIONE_VG), nan=0.75)
    wv = np.r_[wv[:1], wv[:-1]]                  # pesi di t-1 applicati al mese t
    Re_vg = (wv * v + (1 - wv) * g
             - COSTO_LATO * 2 * np.abs(np.diff(wv, prepend=wv[:1])))
    ordine = [(f"difensivo {round(100 * p)}%", p) for p in PESI_PROVA]
    ordine += [(m, PESO_DIFENSIVO) for m in MODI_VG if m != ROTAZIONE_VG]
    for modo, p_dif in ordine:
        Wmat = None
        if modo.startswith("difensivo"):
            Req, s, Wmat = Re_vg, None, W_dif
        elif modo == "blend":
            Req, s = 0.75 * v + 0.25 * g, None   # 50/50 mercato + value = 75/25 value/growth
        elif modo == "value fisso":
            Req, s = v, None
        elif modo == "growth fisso":
            Req, s = g, None
        elif modo in ("media6_12", "seg"):
            w = pd.Series(peso_value(v, g, modo)).shift(1).fillna(0.75).to_numpy()
            Req, s = w * v + (1 - w) * g, None
        else:
            s = segnale_vg(v, g, modo)
            Req = ruota_stile(Re, v, g, modo)
        Req = (1 - p_dif) * Req + p_dif * Re_d     # il blocco difensivo vale anche per le varianti
        r0, Lb, *_ = rendimenti_ptf(dates, rf, Req, Rb, Rg, Rs, pesi,
                                    w_brk, w_btc, Rbrk, Rbtc, q=q)
        # la stessa leva della produzione (expanding + regola del rimbalzo): ogni mese
        # deciso con la storia chiusa prima
        lv, _ = leva_con_rimbalzo(r0, Lb)
        lv = 1.0 + ALFA_LEVA * (np.asarray(lv, float) - 1.0)
        r = r0 + (lv - 1) * Lb
        m = metrics(pd.Series(r, index=nd))
        CAP = leva_di_produzione(r0, Lb)[1]
        cambi = 0.0
        if Wmat is not None:
            cambi = float((np.abs(np.diff(Wmat, axis=0)).sum(axis=1) > 1e-12).sum()
                          / (len(Wmat) / 12))
        elif s is not None:
            pos = np.sign(s.shift(1).fillna(1.0).to_numpy())
            cambi = float((np.diff(pos) != 0).sum() / (len(pos) / 12))
        righe.append({"regola": modo, "leva media": float(lv.mean()), "CAP": CAP,
                      "CAGR %": m["CAGR %"], "vol %": m["vol %"], "Sharpe": m["Sharpe"],
                      "max DD %": m["max DD %"],
                      "peggior 5 anni %": 100 * float(finestre_5y(r).min()),
                      "PAC minimo": float(valori_pac(r).min()), "cambi/anno": cambi})
    t = pd.DataFrame(righe)
    prod = f"PRODUZIONE {round(100 * (1 - PESO_DIFENSIVO))}/{round(100 * PESO_DIFENSIVO)}"
    t["regola"] = t["regola"].replace(
        {f"difensivo {round(100 * PESO_DIFENSIVO)}%": prod, "blend": "blend 75/25 v/g"})
    print(t.round(2).to_string(index=False))
    base = t[t["regola"] == prod].iloc[0]
    print(f"\n  differenza contro la produzione in uso ({prod}), ognuna alla sua leva:")
    for _, row in t[t["regola"] != prod].iterrows():
        pac_ok = "ok" if row["PAC minimo"] > TARGET_PAC else "SOTTO il PAC"
        print(f"  {row['regola']:12s} {row['CAGR %'] - base['CAGR %']:+6.2f} pt di CAGR "
              f"(leva media {row['leva media']:.2f}x contro {base['leva media']:.2f}x), "
              f"DD {row['max DD %'] - base['max DD %']:+5.2f} pt, "
              f"Sharpe {row['Sharpe']:.2f} contro {base['Sharpe']:.2f}, {pac_ok}")
    print("\n  stile indicato per il prossimo mese (segnale al "
          f"{dates[-1]:%Y-%m}):")
    for modo in MODI_VG[3:]:
        if modo in ("media6_12", "seg"):
            w = float(peso_value(v, g, modo)[-1])
            print(f"    {modo:12s} value {100 * w:.0f}% / growth {100 * (1 - w):.0f}%")
        else:
            s = segnale_vg(v, g, modo)
            print(f"    {modo:12s} {'VALUE' if s.iloc[-1] > 0 else 'GROWTH'}")


def tilt_oro_spx(pesi, dates, Rg, fxr, ff, px):
    """Tilt 50% su entrambi i lati fra azioni e preziosi, deciso dal rapporto oro/S&P 500
    in euro (total return) contro la sua media a 14 mesi. Segnale di fine mese t: la media
    usa i 14 mesi che finiscono in t (chiusi), e la riga t dei pesi vale per il mese t+1
    (nessun look-ahead). Sopra la media: meta' del peso azionario va ai preziosi
    (a' = 0,5a, g' = g + 0,5a). Sotto: meta' del peso preziosi va alle azioni
    (a' = a + 0,5g, g' = 0,5g). Bond e totale invariati."""
    p = np.array(pesi, dtype=float, copy=True)
    mkt_usd = (ff["Mkt-RF"] + ff["RF"]).reindex(dates).fillna(0.0).to_numpy()
    spy_r = (px["SPY"] / px["SPY"].shift(1)).to_numpy() * fxr - 1
    spx_r = np.where(np.asarray(dates < o.TAGLIO), (1 + mkt_usd) * fxr - 1, spy_r)
    spx_r = np.nan_to_num(spx_r); spx_r[0] = 0.0
    gold_r = np.nan_to_num(np.asarray(Rg, float)); gold_r[0] = 0.0
    rap = pd.Series(np.cumprod(1 + gold_r) / np.cumprod(1 + spx_r), index=dates)
    ma14 = rap.rolling(14).mean()
    sopra = ((rap > ma14) & ma14.notna()).to_numpy()
    sotto = ((rap < ma14) & ma14.notna()).to_numpy()
    a, g = p[:, 0].copy(), p[:, 2].copy()
    p[sopra, 0], p[sopra, 2] = 0.5 * a[sopra], g[sopra] + 0.5 * a[sopra]
    p[sotto, 0], p[sotto, 2] = a[sotto] + 0.5 * g[sotto], 0.5 * g[sotto]
    return p


def _segnali_variante(dates, rf, Re, Rb, Rg, fxr, y_eur, ff, px, tilt=True, alfa=ALFA_LEVA):
    """Segnali e pesi di una singola variante: tilt=True aggiunge il tilt 50% oro/SPX,
    alfa scala la leva (1 + alfa * (leva - 1)). Usata da segnali_di_produzione per
    calcolare le due varianti A e B sulla stessa storia, senza look-ahead."""
    nd = dates[1:]
    real_raw = o.tasso_reale(dates)
    # il CPI del mese in corso non esiste ancora: l'ultimo reale noto vale per il mese dopo
    real = real_raw.ffill().fillna(real_raw.median()).to_numpy()
    cash_bond = y_eur.to_numpy() < o.SOGLIA_BOND
    pesi = o.bond_nei_rischi(o.pesi_reattivi(real, k_eq=0.07, eq_min=0.35, slope=0.07,
                                             gmax=0.35, gmin=0.05), cash_bond)
    if tilt:
        pesi = tilt_oro_spx(pesi, dates, Rg, fxr, ff, px)
    R = costruisci(dates, Re, Rb, Rg, fxr, mercati=MERCATI_PTF)
    # serie storica del sleeve (regola bond inclusa) e pesi gamba per gamba: i pesi
    # servono alla regola dell'1%, che spalma le gambe piccole sulle altre
    Rs0, W_legs = tsmom(R)[:2]
    Rs = Rs0.to_numpy()
    mom = (1 + R).rolling(12).apply(np.prod, raw=True) - 1
    vol = R.rolling(12).std() * np.sqrt(12)
    segm = sum(np.sign((1 + R).rolling(h).apply(np.prod, raw=True) - 1)
               for h in ORIZZONTI) / len(ORIZZONTI)
    # pesi per il mese successivo: segnale e vol dell'ultimo mese chiuso
    seg = segm.iloc[-1].to_numpy()
    w_tr = seg * np.minimum(3.0, (0.10 / np.sqrt(R.shape[1])) / vol.iloc[-1].to_numpy())
    w_tr = np.nan_to_num(w_tr)
    bond_fuori = bool(fuori_trend_bond(dates, ritardo=False)[-1])
    if bond_fuori and "bond" in R.columns:
        w_tr[list(R.columns).index("bond")] = 0.0

    v_st, g_st = stili_vg(dates, fxr, ff, px)
    Rbrk, INIZIO_BRK = brk_eur_lungo(dates, fxr)
    Rar = argento_eur(dates, fxr)
    w_val = np.nan_to_num(peso_value(v_st, g_st, ROTAZIONE_VG), nan=0.75)
    w_sp = np.r_[w_val[:1], w_val[:-1]]         # pesi di t-1 applicati al mese t
    # un cambio di stile sono due lati (vendere una gamba e comprare l'altra)
    Re_vg = (w_sp * v_st + (1 - w_sp) * g_st
             - COSTO_LATO * 2 * np.abs(np.diff(w_sp, prepend=w_sp[:1])))
    Re_dif, W_dif, ok_dif, R_dif, W_dif_raw = rendimento_difensivo(dates, fxr, Rbrk, INIZIO_BRK)
    # finche' nessuna gamba ha 13 mesi di storia la regola non puo' scegliere: il blocco resta
    # fuori e l'azionario e' tutto value/growth, invece di tenere il 40% a rendimento zero
    senza_blocco = np.asarray(W_dif.sum(axis=1)) < 0.5
    Re = np.where(senza_blocco, Re_vg, (1 - PESO_DIFENSIVO) * Re_vg + PESO_DIFENSIVO * Re_dif)
    if ESPOSIZIONE_SEG:
        seg_oro = seg_rapporto(Rg, Rar)["rel"]
        w_oro_raw, w_arg_raw = pesi_seg(seg_oro)
        w_arg = np.clip(w_arg_raw, None, 0.30)
        w_oro = 1.0 - w_arg
        Rg = w_oro * Rg + w_arg * Rar
    else:
        seg_oro = None
        w_oro, w_arg = np.ones(len(dates)), np.zeros(len(dates))

    Rbtc = costruisci_sei(dates, Re, Rb, Rg, fxr)[0]["bitcoin"].to_numpy()
    # bitcoin ed ether come oro e argento: la dose segue il momentum del loro rapporto,
    # meta' e meta' a segnale zero, tutta una gamba a +1 o -1, e nessuno short
    Reth = ethereum_eur(dates, fxr)
    w_btc_leg, w_eth_leg = pesi_seg(seg_rapporto(Rbtc, Reth)["rel"])
    attivo = np.asarray(dates >= INIZIO_BTC)      # il satellite esiste solo dal 2021
    w_btc_leg, w_eth_leg = (np.where(attivo, w_btc_leg, 1.0),
                            np.where(attivo, w_eth_leg, 0.0))
    Rbtc = w_btc_leg * Rbtc + w_eth_leg * Reth
    w_brk = np.full(len(dates), W_BRK)
    w_btc = np.where(attivo, W_BTC, 0.0)
    # quota del sleeve: si misura prima il BASE senza sleeve (q=0), se ne legge il
    # drawdown e la quota di ogni mese esce da quel drawdown
    if SLEEVE_DINAMICO:
        r0_base = rendimenti_ptf(dates, rf, Re, Rb, Rg, Rs, pesi, w_brk, w_btc, Rbrk,
                                 Rbtc, True, q=np.zeros(len(dates)))[0]
        q_serie = quota_sleeve(r0_base, dates)
    else:
        q_serie = np.full(len(dates), float(Q_TREND))
    # la quota non dipende dal sleeve (si misura sul BASE), quindi la regola dell'1% si
    # applica adesso: gambe piccole a zero e serie del sleeve rifatta con i pesi spalmati
    W_legs, leg_piccole = spalma_sleeve(W_legs, q_serie)
    if leg_piccole:
        Rs = ((W_legs.fillna(0.0) * R.fillna(0.0)).sum(axis=1)
              - COSTO * W_legs.diff().abs().fillna(W_legs.abs()).sum(axis=1)).to_numpy()
    r0, Lb, e0, a0, b0, g0, a1 = rendimenti_ptf(dates, rf, Re, Rb, Rg, Rs, pesi,
                                                w_brk, w_btc, Rbrk, Rbtc, True, q=q_serie)
    # la stessa serie senza satelliti: serve a misurare cosa aggiungono a parita' di leva
    r0_b, Lb_b = rendimenti_ptf(dates, rf, Re, Rb, Rg, Rs, pesi,
                                w_brk, w_btc, Rbrk, Rbtc, False, q=q_serie)[:2]
    # leva decisa mese per mese con la sola storia passata (expanding + regola del rimbalzo);
    # la seconda uscita e' quella del mese successivo all'ultimo rendimento disponibile
    # (quella che si usa per operare)
    leva_serie, leva = leva_con_rimbalzo(r0, Lb)
    leva_serie = 1.0 + alfa * (np.asarray(leva_serie, float) - 1.0)
    leva = 1.0 + alfa * (float(leva) - 1.0)
    CAP, _ = cap_target(r0, Lb, nd, TARGET_CAP)              # solo per le stampe
    CAP = min(CAP, CAP_MAX)
    return dict(real_raw=real_raw, real=real, cash_bond=cash_bond, pesi=pesi, q=q_serie, R=R, Rs=Rs,
                mom=mom, vol=vol, segm=segm, seg=seg, w_tr=w_tr, bond_fuori=bond_fuori,
                v_st=v_st, g_st=g_st, Rbrk=Rbrk, INIZIO_BRK=INIZIO_BRK, Rar=Rar,
                w_val=w_val, w_sp=w_sp, Re_vg=Re_vg, Re_dif=Re_dif, W_dif=W_dif,
                ok_dif=ok_dif, R_dif=R_dif, W_dif_raw=W_dif_raw, Re=Re, seg_oro=seg_oro,
                w_oro=w_oro, w_arg=w_arg, Rg=Rg, Rbtc=Rbtc, w_brk=w_brk, w_btc=w_btc,
                w_btc_leg=w_btc_leg, w_eth_leg=w_eth_leg,
                r0=r0, Lb=Lb, e0=e0, a0=a0, b0=b0, g0=g0, a1=a1, r0_b=r0_b, Lb_b=Lb_b,
                leva=leva, leva_serie=leva_serie, CAP=CAP)


def scelta_switch(dates, rA, rB, finestra=SWITCH_BB_FINESTRA, k=SWITCH_BB_K):
    """Variante scelta per ogni riga dei pesi (la riga t vale per il mese da t a t+1):
    'A' = tilt 50% + leva ridotta, 'B' = nessun tilt + leva piena. Regola a bande di
    Bollinger sul rapporto di forza relativa x = log((1+rA).cumprod / (1+rB).cumprod):
    z = (x - media di `finestra` mesi) / sd di `finestra` mesi. Se z > +k sceglie B,
    se z < -k sceglie A, altrimenti tiene la variante precedente. Le righe senza storia
    sufficiente (le prime `finestra` - 1) restano 'A'. Nessun look-ahead: per la riga t
    usa solo mesi chiusi prima del mese a cui la riga si applica."""
    nd = dates[1:]
    a = pd.Series(np.asarray(rA, float), index=nd)
    b = pd.Series(np.asarray(rB, float), index=nd)
    logratio = np.log((1.0 + a).cumprod() / (1.0 + b).cumprod())
    z = (logratio - logratio.rolling(finestra).mean()) / logratio.rolling(finestra).std()
    scelte, prev = [], 'A'
    for zi in z:
        if pd.notna(zi):
            if zi > k:
                prev = 'B'
            elif zi < -k:
                prev = 'A'
        scelte.append(prev)
    dec = pd.Series(scelte, index=nd, dtype=object)
    out = np.full(len(dates), 'A', dtype=object)
    for t in range(1, len(dates)):
        v = dec.iloc[t - 1]
        if v in ('A', 'B'):
            out[t] = v
    return out, z


def segnali_di_produzione(dates, rf, Re, Rb, Rg, fxr, y_eur, ff, px):
    """Tutti i segnali e i pesi che la produzione usa per il mese successivo, calcolati con i
    soli dati contenuti in `dates`. La produzione sceglie ogni mese fra due varianti:
    A = tilt 50% oro/SPX + leva ridotta x ALFA_LEVA, B = nessun tilt + leva piena,
    secondo scelta_switch(): bande di Bollinger (SWITCH_BB_FINESTRA mesi, ampiezza
    SWITCH_BB_K) sul rapporto di forza relativa cumA/cumB. Le righe delle due varianti sono
    unite mese per mese; tutte le altre regole restano quelle di sempre. Chiamata su una
    serie troncata restituisce esattamente i pesi che la strategia avrebbe avuto a quel
    mese: e' cio' che verifica verifica_portafoglio. Non stampa nulla."""
    SA = _segnali_variante(dates, rf, Re, Rb, Rg, fxr, y_eur, ff, px, True, ALFA_LEVA)
    SB = _segnali_variante(dates, rf, Re, Rb, Rg, fxr, y_eur, ff, px, False, 1.0)
    rA = (np.asarray(SA["r0"], float)
          + (np.asarray(SA["leva_serie"], float) - 1.0) * np.asarray(SA["Lb"], float))
    rB = (np.asarray(SB["r0"], float)
          + (np.asarray(SB["leva_serie"], float) - 1.0) * np.asarray(SB["Lb"], float))
    scelta, z_sw = scelta_switch(dates, rA, rB)
    n = len(dates)
    mA = scelta == 'A'
    S = {}
    for k, v in SA.items():
        vb = SB.get(k)
        if isinstance(v, np.ndarray) and isinstance(vb, np.ndarray) and v.shape == vb.shape:
            if v.ndim == 1 and len(v) == n:
                v = np.where(mA, v, vb)
            elif v.ndim == 1 and len(v) == n - 1:
                v = np.where(mA[:-1], v, vb)
            elif v.ndim == 2 and len(v) == n:
                v = np.where(mA[:, None], v, vb)
            S[k] = v
        elif (isinstance(v, pd.Series) and isinstance(vb, pd.Series)
              and len(v) == n and len(vb) == n):
            w = v.copy()
            w.iloc[:] = np.where(mA, v.to_numpy(), vb.to_numpy())
            S[k] = w
        else:
            S[k] = v
    S["leva"] = float(SB["leva"] if scelta[-1] == 'B' else SA["leva"])
    S["CAP"] = SB["CAP"] if scelta[-1] == 'B' else SA["CAP"]
    S["scelta_switch"] = scelta
    S["rend_A"], S["rend_B"] = rA, rB
    S["z_switch"] = z_sw
    return S


def stampa_segnali(dates, S, Re_raw, Rb, Rg_raw, y_eur):
    """Le stampe dei segnali, nello stesso ordine in cui il log le mostra."""
    real_raw, cash_bond, pesi = S["real_raw"], S["cash_bond"], S["pesi"]
    R, mom, vol, w_tr, seg = S["R"], S["mom"], S["vol"], S["w_tr"], S["seg"]
    bond_fuori, Rbrk, v_st, g_st = S["bond_fuori"], S["Rbrk"], S["v_st"], S["g_st"]
    R_dif, W_dif_raw, w_val = S["R_dif"], S["W_dif_raw"], S["w_val"]
    a1, seg_oro = S["a1"], S["seg_oro"]
    print(f"reale 10Y {real_raw.dropna().iloc[-1]:+.2f}% al {real_raw.dropna().index[-1].date()} | "
          f"decennale in euro {100 * y_eur.iloc[-1]:.2f}% -> bond "
          f"{'NEI RISCHI' if cash_bond[-1] else 'investito'}")
    print("ultimi 3 mesi di rendimenti (verifica che ottobre sia completo):")
    for lab, arr in (("azioni", np.asarray(Re_raw)), ("bond", np.asarray(Rb)),
                     ("oro", np.asarray(Rg_raw))):
        print(f"  {lab:7s} " + "  ".join(f"{d:%Y-%m} {100 * arr[i]:+6.2f}%"
                                         for i, d in zip(range(len(dates) - 3, len(dates)), dates[-3:])))
    w_next = float(w_val[-1])                   # peso target del mese dopo
    wd = W_dif_raw[-1]                          # ripartizione difensiva target del mese dopo
    print(f"azioni: {ROTAZIONE_VG} sul {100 * (1 - PESO_DIFENSIVO):.0f}% -> per il mese dopo "
          f"value {100 * w_next:.0f}% / growth {100 * (1 - w_next):.0f}%")
    print(f"  difensivo/ciclico sul {100 * PESO_DIFENSIVO:.0f}% (segnale al {dates[-1]:%Y-%m}) -> "
          + "  ".join(f"{n} {100 * w:.0f}%" for n, w in zip(NOMI_DIF, wd) if w > 0.004))
    Pd = pd.DataFrame(np.cumprod(1 + R_dif, axis=0), index=dates, columns=NOMI_DIF)
    print(f"  rendimento delle gambe difensive al {dates[-1]:%Y-%m} (in euro):")
    for lab in NOMI_DIF:
        print(f"    {lab:10s}" + "".join(
            f"  {h}m {100 * (Pd[lab].iloc[-1] / Pd[lab].iloc[-1 - h] - 1):+7.1f}%"
            for h in ORIZZONTI))
    P3 = pd.DataFrame({"value": np.cumprod(1 + v_st), "growth": np.cumprod(1 + g_st),
                       "BRK-B": np.cumprod(1 + Rbrk)})
    mom3 = pd.DataFrame({f"{h}m": (P3 / P3.shift(h) - 1).iloc[-1] for h in ORIZZONTI})
    print(f"  rendimento al {dates[-1]:%Y-%m} di value, growth e BRK-B (in euro):")
    for lab in mom3.index:
        print(f"    {lab:7s}" + "".join(f"  {h}m {100 * mom3.loc[lab, f'{h}m']:+7.1f}%"
                                         for h in ORIZZONTI))
    if seg_oro is not None:
        so = float(seg_oro.iloc[-1])
        print(f"metallo: dose per seg (segnale al {dates[-1]:%Y-%m}) -> "
              f"{100 * (0.5 + 0.5 * so):.0f}% oro / {100 * (0.5 - 0.5 * so):.0f}% argento "
              f"(seg {so:+.2f})")
    else:
        print("metallo: oro puro")
    print(f"satelliti: BTC+ETH {100 * W_BTC:.0f}% dal {INIZIO_BTC:%Y-%m} (a debito, T-bill + 1), "
          f"dose BTC {100 * float(S['w_btc_leg'][-1]):.0f}% / ETH {100 * float(S['w_eth_leg'][-1]):.0f}%"
          f" | BRK-B nel blocco difensivo (dal {S['INIZIO_BRK']:%Y-%m})")
    if a1.min() < 0:
        print("  ATTENZIONE: in qualche mese il nozionale azionario e' inferiore alla fetta BRK")


def tabella_pesi(S, leva):
    """Le posizioni del mese successivo, asset per asset, in percentuale del NAV e su 100.000:
    azioni per stile e per gamba difensiva, metallo, bond, bitcoin, sleeve di trend, cash."""
    az = float(S["a1"][-1]) * leva
    wd = np.asarray(S["W_dif_raw"][-1], float)
    wv = float(S["w_val"][-1])
    dose_raw = 0.5 + 0.5 * float(S["seg_oro"].iloc[-1]) if S["seg_oro"] is not None else 1.0
    dose = max(0.70, min(1.0, dose_raw))
    met = float(S["g0"][-1]) * leva
    righe = [("azioni - value", az * (1 - PESO_DIFENSIVO) * wv),
             ("azioni - growth", az * (1 - PESO_DIFENSIVO) * (1 - wv))]
    righe += [(f"azioni - {n}", az * PESO_DIFENSIVO * float(w))
              for n, w in zip(NOMI_DIF, wd)]
    righe += [("metallo - oro", met * dose), ("metallo - argento", met * (1 - dose)),
              ("bond EM710", float(S["b0"][-1])),
              ("bitcoin - BTC", float(S["w_btc"][-1]) * float(S["w_btc_leg"][-1])),
              ("bitcoin - ETH", float(S["w_btc"][-1]) * float(S["w_eth_leg"][-1]))]
    # gambe del sleeve sotto l'1% del NAV: a zero, e il peso si spalma sulle altre gambe
    # del sleeve (la quota del sleeve non cambia)
    pesi_tr, piccole = spalma_piccoli(float(S["q"][-1]) * np.asarray(S["w_tr"], float), 1.0)
    righe += [(f"trend - {c}", float(w)) for c, w in zip(S["R"].columns, pesi_tr)]
    zero = [n for n, w in righe if 0 < abs(w) < SOGLIA_POS]
    righe = [(n, 0.0 if n in zero else w) for n, w in righe]
    righe.append(("cash / prestito", 1.0 - sum(w for _, w in righe)))
    if piccole:
        print(f"  gambe del sleeve sotto l'1% del NAV: {piccole} azzerate, peso spalmato "
              f"sulle altre gambe")
    if zero:
        print("  azzerate sotto l'1% del NAV: " + ", ".join(zero))
    t = pd.DataFrame(righe, columns=["asset", "peso % NAV"])
    t["su 100.000"] = (100_000 * t["peso % NAV"]).round(0)
    t["peso % NAV"] = (100 * t["peso % NAV"]).round(2)
    print(f"\nPOSIZIONI DEL MESE SUCCESSIVO (leva {leva:.2f}x):")
    print(t.to_string(index=False))
    return t


def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

    dates, rf, Re, Rb, Rg, fxr, y_eur, ff, px = carica_tutto()
    Re_raw_orig, Rg_raw_orig = Re, Rg   # per le stampe dei segnali
    nd = dates[1:]
    print(f"dati fino al {dates[-1].date()} ({len(dates)} mesi)")

    # --- segnali, pesi e leva: dentro segnali_di_produzione(), cosi' il test anti look-ahead
    # ricostruisce gli stessi pesi usando solo i dati fino a un certo mese
    S = segnali_di_produzione(dates, rf, Re, Rb, Rg, fxr, y_eur, ff, px)
    (real_raw, pesi, R, Rs, mom, vol, w_tr, seg, bond_fuori, v_st, g_st, Rbrk, INIZIO_BRK,
     R_dif, W_dif_raw, Rbtc, w_brk, w_btc, r0, Lb, e0, a0, b0, g0, a1, r0_b, Lb_b, leva,
     leva_serie, CAP, Re, Rg) = (S[k] for k in (
         "real_raw", "pesi", "R", "Rs", "mom", "vol", "w_tr", "seg", "bond_fuori", "v_st",
         "g_st", "Rbrk", "INIZIO_BRK", "R_dif", "W_dif_raw", "Rbtc", "w_brk", "w_btc", "r0",
         "Lb", "e0", "a0", "b0", "g0", "a1", "r0_b", "Lb_b", "leva", "leva_serie", "CAP",
         "Re", "Rg"))
    p = pesi[-1]
    wd = W_dif_raw[-1]
    stampa_segnali(dates, S, Re_raw_orig, Rb, Rg_raw_orig, y_eur)
    q = float(S["q"][-1])


    s_new = metrics(pd.Series(r0 + (leva_serie - 1) * Lb, index=nd))
    s_old = metrics(pd.Series(r0_b + (leva_serie - 1) * Lb_b, index=nd))
    print(f"effetto dei satelliti a leva media {leva_serie.mean():.2f}x (stessa leva): CAGR {s_old['CAGR %']:.2f}% -> "
          f"{s_new['CAGR %']:.2f}% ({s_new['CAGR %'] - s_old['CAGR %']:+.2f} pt), DD "
          f"{s_old['max DD %']:.2f}% -> {s_new['max DD %']:.2f}%, Sharpe "
          f"{s_old['Sharpe']:.2f} -> {s_new['Sharpe']:.2f}")

    # --- portafoglio ---
    e = float(e0[-1])
    NAV = 100_000.0
    az = a1[-1] * leva        # a0[t] vale per il mese t+1: l'ultima riga e' novembre
    brk_w = az * PESO_DIFENSIVO * float(wd[4])   # Berkshire dentro il blocco difensivo
    btc_w = w_btc[-1]
    bo = b0[-1]
    or_ = g0[-1] * leva
    trend_cap = q
    variante_dopo = ('A (tilt 50% + leva x ' + format(ALFA_LEVA, '.2f') + ')'
                     if S["scelta_switch"][-1] == 'A' else 'B (nessun tilt + leva piena)')
    print(f"\noverlay Bollinger: esposizione {100 * e:.0f}% | tetto leva (target DD "
          f"{100 * TARGET_CAP:.0f}%) {CAP:.1f}x | variante del mese dopo: {variante_dopo} "
          f"| leva in vigore {leva:.2f}x")
    mese_dopo = MESI_IT[dates[-1].month % 12] + f" {dates[-1].year + (dates[-1].month == 12)}"
    print(f"\nsegnali e pesi calcolati sui dati chiusi al {dates[-1]:%d/%m/%Y} "
          f"(regola t-1: nessun dato del mese in corso)")
    print(f"\n=== PORTAFOGLIO AL {dates[-1]:%d/%m/%Y} (target per {mese_dopo}) ===")
    print(f"{'componente':26s} {'peso % NAV':>11s} {'su 100.000':>12s}")
    print(f"{f'azioni ({100 * (1 - q):.0f}%)':26s} {100 * az:11.1f} {az * NAV:12,.0f}")
    print(f"{'  di cui BRK-B':26s} {100 * brk_w:11.1f} {brk_w * NAV:12,.0f}")
    print(f"{'bitcoin (fisso)':26s} {100 * btc_w:11.1f} {btc_w * NAV:12,.0f}")
    print(f"{f'bond EM710 ({100 * (1 - q):.0f}%)':26s} {100 * bo:11.1f} {bo * NAV:12,.0f}")
    print(f"{f'metallo ({100 * (1 - q):.0f}%)':26s} {100 * or_:11.1f} {or_ * NAV:12,.0f}")
    print(f"{f'trend following ({100 * q:.0f}%)':26s} {100 * trend_cap:11.1f} {trend_cap * NAV:12,.0f}")
    print(f"  bond nel trend: {'NO' if bond_fuori else 'si'} (decennale in euro "
          f"{'sopra' if bond_fuori else 'sotto'} il {100 * SOGLIA_BOND_TREND:.0f}%)")
    print("  posizioni interne del sleeve (nozionale in % del NAV totale):")
    nomi = {"azioni": "azioni USA", "bond": "bond 7-10Y", "oro": "oro", "argento": "argento",
            "cacao": "cacao", "zucchero": "zucchero", "caffe": "caffè", "rame": "rame",
            "palladio": "palladio", "petrolio": "petrolio", "soia": "soia"}
    for c, w, s_ in zip(R.columns, w_tr, seg):
        print(f"    {nomi[c]:16s} {100 * trend_cap * w:+6.1f}%   "
              f"(segnale {s_:+5.2f}, mom 12m {100 * mom[c].iloc[-1]:+6.1f}%, "
              f"vol {100 * vol[c].iloc[-1]:5.1f}%)")
    cash = 1 - (az + btc_w + bo + or_) - trend_cap
    print(f"{'cash / prestito':26s} {100 * cash:+11.1f} {cash * NAV:+12,.0f}")
    gross = az + btc_w + bo + or_ + trend_cap * float(np.abs(w_tr).sum())
    wl = dict(zip(R.columns, w_tr))
    print(f"\ngross complessivo {100 * gross:.0f}% | azioni nette "
          f"{100 * (az + brk_w + trend_cap * wl.get('azioni', 0.0)):.0f}% | bond netti "
          f"{100 * (bo + trend_cap * wl.get('bond', 0.0)):.0f}% | metallo netto "
          f"{100 * (or_ + trend_cap * wl.get('oro', 0.0)):.0f}%")

    voci = [("azioni", az), ("  di cui BRK-B", brk_w), ("bitcoin (10%)", btc_w),
            ("bond EM710", bo), ("metallo", or_),
            ("trend following", trend_cap), ("cash/prestito", cash)]
    voci += [(f"{nomi[c]} sleeve", trend_cap * w) for c, w in zip(R.columns, w_tr)]
    voci += [("gross", gross)]
    voci = [(k, 100.0 * v) for k, v in voci]
    out = pd.DataFrame(voci, columns=["voce", "peso % NAV"])
    print("\n" + out.round(2).to_string(index=False))
    out.round(3).to_csv("portafoglio_trend.csv", index=False)
    tabella_pesi(S, leva)
    print("\nfile scritti: portafoglio_trend.csv")

    misura_rotazione(dates, rf, Re, Rb, Rg, Rs, pesi, nd, fxr, ff, px,
                     w_brk, w_btc, Rbrk, Rbtc, INIZIO_BRK, q=S["q"])


if __name__ == "__main__":
    main()
