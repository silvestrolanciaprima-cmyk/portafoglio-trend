#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aggiorna.py
===========
Aggiorna i dati all'ultimo mese chiuso, ricalcola i segnali del portafoglio e scrive
docs/risultati.json con il target del mese successivo. Scrive anche docs/anteprima.json:
il target del mese dopo quello in corso, stimato con i prezzi del mese in corso fino
all'ultimo giorno disponibile.

Uso:
  python aggiorna.py              # aggiorna i dati e calcola il target
  python aggiorna.py --forza      # ricalcola tutto (grafici compresi) anche se gia' fatto
  python aggiorna.py --solo-calcolo  # non scarica nulla, usa i dati presenti

Se il mese chiuso e' gia' fatto, non riscarica i dati mensili: ricalcola solo il
target e i grafici con i prezzi giornalieri piu' recenti (mese in corso).

Il mese chiuso e' l'ultimo mese di calendario concluso (il 1 gennaio -> dicembre).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

DOCS = ROOT / "docs"
RISULTATI = DOCS / "risultati.json"
STORICO = DOCS / "storico.json"
GRAFICO = DOCS / "grafico.json"
SETTIMANALE = DOCS / "settimanale.json"
RENDIMENTI = DOCS / "rendimenti.json"
ANTEPRIMA = DOCS / "anteprima.json"
TURBO = DOCS / "turbo.json"

# rendimenti mensili degli strumenti del piano: ETF/ETC in euro dai prezzi di mercato
REND_TICKER = {
    "csspx": "CSSPX.MI", "swda": "SWDA.MI", "csndx": "CSNDX.MI",
    "xlps": "XLPS.MI", "xlvs": "XLVS.MI", "xles": "XLES.MI", "xlus": "XLUS.MI",
    "ntsg": "NTSG.MI", "ntsx": "NTSX.MI", "em710": "EM710.MI",
    "cacao": "COCO.MI", "zucchero": "SUGA.MI", "caffe": "COFF.MI",
    "rame": "COPA.MI", "palladio": "PHPD.MI", "petrolio": "CRUD.MI",
    "rut": "R2US.MI",
}
# serie in dollari convertite in euro: oro, argento, BRK-B, bitcoin, ethereum
REND_USD = {"oro1": "GC=F", "argento1": "SI=F", "brk1": "BRK-B",
            "btc1": "BTC-USD", "eth1": "ETH-USD"}
# ETP a leva e cripto: rendimento dai prezzi dell'ETP (in euro) quando disponibili.
# LWLD non ha prezzi aggiornati su yfinance: resta il calcolo 2x sull'ETF sottostante.
REND_ETP = {
    "xs2l": "XS2L.MI", "sp3x": "3USL.MI", "lqq": "LQQ.PA", "nq3x": "QQQ3.MI",
    "lbul": "LBUL.MI", "gold3x": "3GOL.MI", "lsil": "LSIL.MI", "silver3x": "3SIL.MI",
    "brk2": "2BRK.AS", "bitc": "BITC.AS", "ceth": "CETH.AS",
}
# turbo Vontobel a scadenza: chiave -> (ticker Yahoo del sottostante, barriera).
# Il certificato vale ratio x (sottostante - barriera): il rendimento mensile si stima
# dal rapporto tra (sottostante - barriera) a inizio mese e a inizio mese dopo.
TURBO_REND = {"dji_t": ("^DJI", 42000.0), "ndx_t": ("^NDX", 20800.0),
              "gold_t": ("GC=F", 2740.0), "silver_t": ("SI=F", 28.0)}

# Turbo scelti e verificati su Vontobel Markets: la scelta sta in turbo_vontobel.json.
# Ogni giorno aggiorna.py controlla sull'API pubblica del sito se il certificato e'
# ancora disponibile; se manca, o se scade nel mese in corso, cerca un altro turbo
# long dello stesso sottostante con la scadenza piu' lontana possibile (che non scada
# il mese prossimo) e lo scrive in turbo_vontobel.json.
TURBO_VONT = ROOT / "turbo_vontobel.json"
TURBO_VONT_API = "https://markets.vontobel.com/api/v1"
TURBO_VONT_INIZIALE = {
    "dji_t": {"isin": "DE000BE73M19", "nome": "Vontobel Turbo Certificate Dow Jones",
              "ulins_id": 4065, "barriera": 42000.0, "scadenza": "2027-06-17"},
    "ndx_t": {"isin": "DE000BE5BED5", "nome": "Vontobel Turbo Certificate Nasdaq 100",
              "ulins_id": 65, "barriera": 20800.0, "scadenza": "2027-06-17"},
    "gold_t": {"isin": "DE000BE6DHK7", "nome": "Vontobel Turbo Certificate Oro",
               "ulins_id": 244, "barriera": 2740.0, "scadenza": "2027-06-18"},
    "silver_t": {"isin": "DE000BE44NQ2", "nome": "Vontobel Turbo Certificate Argento",
                 "ulins_id": 245, "barriera": 28.0, "scadenza": "2027-06-18"},
}

# ripiego quando il prezzo dell'ETP manca (o ha split non aggiustati): leva x sottostante
REND_LEVA = {"xs2l": ("csspx", 2), "sp3x": ("csspx", 3), "lwld": ("swda", 2),
             "lqq": ("csndx", 2), "nq3x": ("csndx", 3),
             "lbul": ("oro1", 2), "gold3x": ("oro1", 3),
             "lsil": ("argento1", 2), "silver3x": ("argento1", 3),
             "brk2": ("brk1", 2), "bitc": ("btc1", 1), "ceth": ("eth1", 1)}

MESI_IT = ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio",
           "agosto", "settembre", "ottobre", "novembre", "dicembre")

ETF = {
    "cache/etf_settori.csv": (["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU",
                               "XLV", "XLY"], "1998-12-01"),
    "cache/etf_reali.csv": (["GLD", "IVE", "IVW", "IWB", "IWD", "IWF", "SPY"], "1999-01-01"),
    "cache/brk_spy_value.csv": (["BRK-B", "IVE", "IWD", "SPY"], "2004-01-01"),
    "cache/etf_metalli.csv": (["GLD", "SLV"], "2004-01-01"),
}
FUTURES = (
    ("dati_lunghi/gold_lbma_monthly.csv", "Price", "GC=F", "%Y-%m"),
    ("dati_lunghi/silver_monthly.csv", "Price", "SI=F", "%Y-%m-%d"),
    ("dati_lunghi/softs_monthly.csv", "cocoa", "CC=F", "%Y-%m-%d"),
    ("dati_lunghi/softs_monthly.csv", "sugar", "SB=F", "%Y-%m-%d"),
    ("dati_lunghi/softs_monthly.csv", "coffee", "KC=F", "%Y-%m-%d"),
    ("dati_lunghi/comm_monthly.csv", "copper", "HG=F", "%Y-%m-%d"),
    ("dati_lunghi/comm_monthly.csv", "palladium", "PA=F", "%Y-%m-%d"),
    ("dati_lunghi/comm_monthly.csv", "oil", "CL=F", "%Y-%m-%d"),
    ("dati_lunghi/comm_monthly.csv", "soybeans", "ZS=F", "%Y-%m-%d"),
)

# mappa per il grafico giornaliero: voce del portafoglio -> (ticker, valuta)
MAP_GIORNALIERO = {
    "azioni - value": ("IWD", "usd"), "azioni - growth": ("IWF", "usd"),
    "azioni - staples": ("XLP", "usd"), "azioni - healthcare": ("XLV", "usd"),
    "azioni - energy": ("XLE", "usd"), "azioni - utilities": ("XLU", "usd"),
    "azioni - BRK-B": ("BRK-B", "usd"), "metallo - oro": ("GC=F", "usd"),
    "metallo - argento": ("SI=F", "usd"), "bond EM710": ("EM710.MI", "eur"),
    "bitcoin - BTC": ("BTC-USD", "usd"), "bitcoin - ETH": ("ETH-USD", "usd"),
    "trend - azioni": ("SPY+IWD", "usd"), "trend - bond": ("EM710.MI", "eur"),
    "trend - oro": ("GC=F", "usd"), "trend - argento": ("SI=F", "usd"),
    "trend - cacao": ("CC=F", "usd"), "trend - zucchero": ("SB=F", "usd"),
    "trend - caffe": ("KC=F", "usd"), "trend - rame": ("HG=F", "usd"),
    "trend - palladio": ("PA=F", "usd"), "trend - petrolio": ("CL=F", "usd"),
}
# se il prezzo giornaliero di una merce manca proprio, il ripiego e' l'ETC quotato in
# euro sullo stesso sottostante: moltiplicato per il cambio diventa un prezzo in dollari
PROXY_PREZZI = {"CC=F": "COCO.MI", "SB=F": "SUGA.MI", "KC=F": "COFF.MI",
                "HG=F": "COPA.MI", "PA=F": "PHPD.MI", "CL=F": "CRUD.MI"}


def ultimo_mese_chiuso(oggi: pd.Timestamp | None = None) -> pd.Timestamp:
    oggi = pd.Timestamp.today().normalize() if oggi is None else oggi
    primo = oggi.replace(day=1)
    return (primo - pd.Timedelta(days=1)) + pd.offsets.MonthEnd(0)


def scarica_yf(tickers, start, end):
    import yfinance as yf
    d = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False,
                    group_by="column")
    if isinstance(d.columns, pd.MultiIndex):
        cl = d["Close"]
    else:
        cl = d[["Close"]].copy() if "Close" in d.columns else d.copy()
        if isinstance(tickers, str):
            cl.columns = [tickers]
    cl.index = pd.to_datetime(cl.index).tz_localize(None).normalize()
    return cl


def _prezzo_proxy_dollari(cl, tk, inizio, fine, fino=None):
    """Prezzo in dollari del proxy del ticker (ETC in euro moltiplicato per il cambio),
    per i giorni fino a 'fino'. None se il ticker non ha proxy o il proxy non ha prezzi."""
    pr = PROXY_PREZZI.get(tk)
    if not pr or "EURUSD=X" not in cl.columns:
        return None
    d = None
    for _ in range(2):
        try:
            d = scarica_yf([pr], inizio, fine)
            if pr in d.columns and d[pr].notna().any():
                break
        except Exception:
            d = None
    if d is None or pr not in d.columns or not d[pr].notna().any():
        return None
    fx = cl["EURUSD=X"].ffill()
    s = (d[pr] * fx).dropna()
    if fino is not None:
        s = s[s.index <= fino]
    return s if len(s) else None


def controlla_fine(serie: pd.Series, L: pd.Timestamp, nome: str):
    if len(serie) == 0 or serie.index.max() < L:
        ultimo = serie.index.max().date() if len(serie) else "vuoto"
        raise RuntimeError(f"{nome}: ultimo dato {ultimo}, serve fino al {L.date()}")


def aggiorna_etf(L: pd.Timestamp, oggi: pd.Timestamp):
    for path, (tickers, start) in ETF.items():
        d = scarica_yf(tickers, start, oggi + pd.Timedelta(days=1))
        d = d[d.index <= L]
        d = d.dropna(how="all").resample("ME").last()
        d.index = d.index + pd.offsets.MonthEnd(0)
        vecchio = pd.read_csv(path, index_col=0, parse_dates=True)
        d.index.name = vecchio.index.name or "Date"
        d = d[list(vecchio.columns)]
        controlla_fine(d[vecchio.columns[0]].dropna(), L, path)
        d.to_csv(path)
        print(f"  {path}: aggiornato al {d.index[-1]:%Y-%m-%d}")


def aggiorna_cripto(L: pd.Timestamp, oggi: pd.Timestamp):
    for tk, path, col in (("BTC-USD", "cache/bitcoin.csv", "BTC"),
                          ("ETH-USD", "cache/ethereum.csv", "ETH")):
        d = scarica_yf(tk, "2014-01-01", oggi + pd.Timedelta(days=1))
        d = d[d.index <= L]
        s = d[tk].dropna().resample("ME").last()
        s.index = s.index + pd.offsets.MonthEnd(0)
        controlla_fine(s, L, path)
        s.name = col
        s.to_frame().to_csv(path)
        print(f"  {path}: aggiornato al {s.index[-1]:%Y-%m-%d}")


def aggiorna_em710(L: pd.Timestamp, oggi: pd.Timestamp):
    d = scarica_yf("EM710.MI", "2008-01-01", oggi + pd.Timedelta(days=1))
    d = d[d.index <= L]
    s = d["EM710.MI"].dropna().resample("ME").last()
    s.index = s.index + pd.offsets.MonthEnd(0)
    controlla_fine(s, L, "dati_lunghi/em710.csv")
    s.rename("em710").to_frame().to_csv("dati_lunghi/em710.csv")
    print(f"  dati_lunghi/em710.csv: aggiornato al {s.index[-1]:%Y-%m-%d}")


def aggiorna_ust10y(L: pd.Timestamp, oggi: pd.Timestamp):
    d = scarica_yf("^TNX", "1962-01-01", oggi + pd.Timedelta(days=1))
    d = d[d.index <= L]
    cl = d["^TNX"].dropna()
    if cl.median() > 20:
        cl = cl / 10.0
    s = cl.resample("ME").last() / 100.0
    s.index = s.index + pd.offsets.MonthEnd(0)
    controlla_fine(s, L, "dati_lunghi/ust10y_monthly.csv")
    s.rename("ust10y").to_frame().to_csv("dati_lunghi/ust10y_monthly.csv")
    print(f"  dati_lunghi/ust10y_monthly.csv: aggiornato al {s.index[-1]:%Y-%m-%d} "
          f"({100 * s.iloc[-1]:.3f}%)")


def _serie_future(tk: str, PREC: pd.Timestamp, L: pd.Timestamp,
                  oggi: pd.Timestamp) -> pd.Series:
    """Chiusure giornaliere del future da PREC-12 giorni a oggi, in dollari.
    Se Yahoo non da' lo storico del future (capita al cacao CC=F, che a volte ha solo
    l'ultimo giorno), usa l'ETC in euro sullo stesso sottostante (PROXY_PREZZI)
    moltiplicato per il cambio EUR/USD, cosi' il prezzo resta in dollari."""
    inizio = (PREC - pd.Timedelta(days=12)).strftime("%Y-%m-%d")
    fine = oggi + pd.Timedelta(days=1)

    def scarica(t):
        d = scarica_yf(t, inizio, fine)
        return d[t].dropna() if t in d.columns else pd.Series(dtype=float)

    def basta(s):
        return bool(len(s) and (s.index <= PREC).any()
                    and (s.index >= L - pd.Timedelta(days=7)).any())

    s = scarica(tk)
    pr = PROXY_PREZZI.get(tk)
    if basta(s) or not pr:
        return s
    d = scarica_yf([pr, "EURUSD=X"], inizio, fine)
    if pr in d.columns and "EURUSD=X" in d.columns:
        sp = (d[pr] * d["EURUSD=X"].ffill()).dropna()
        if basta(sp):
            print(f"  {tk}: dati incompleti da Yahoo, uso {pr} x cambio EUR/USD (ETC in euro)")
            return sp
    return s


def aggiorna_futures(L: pd.Timestamp, PREC: pd.Timestamp, oggi: pd.Timestamp):
    cache = {}
    for path, col, tk, fmt in FUTURES:
        if tk not in cache:
            cache[tk] = _serie_future(tk, PREC, L, oggi)
        s = cache[tk]
        s = s[s.index <= L]
        if len(s) == 0 or s.index.max() < L - pd.Timedelta(days=7):
            raise RuntimeError(f"{tk}: dati fermi a {s.index.max().date() if len(s) else 'vuoto'}")
        p_end = float(s.iloc[-1])
        p_prev = float(s[s.index <= PREC].iloc[-1])
        px = pd.read_csv(path, index_col=0, parse_dates=True)
        px.index = px.index + pd.offsets.MonthEnd(0)
        px = px[~px.index.duplicated(keep="first")]
        base = float(px.loc[PREC, col])
        val = base * p_end / p_prev
        px = px[px.index <= L]
        px.loc[L, col] = val
        if fmt == "%Y-%m":
            out = px.copy()
            out.index = out.index.strftime("%Y-%m")
            out.to_csv(path)
        else:
            px.to_csv(path, date_format="%Y-%m-%d")
        print(f"  {path} [{col}]: {L:%Y-%m} {100 * (val / base - 1):+.2f}% ({tk})")


def aggiorna_fx(L: pd.Timestamp, PREC: pd.Timestamp, oggi: pd.Timestamp):
    d = scarica_yf("EURUSD=X", (PREC - pd.Timedelta(days=12)).strftime("%Y-%m-%d"),
                   oggi + pd.Timedelta(days=1))
    s = d["EURUSD=X"].dropna()
    s = s[s.index <= L]
    if len(s) == 0 or s.index.max() < L - pd.Timedelta(days=7):
        raise RuntimeError("EURUSD=X: dati fermi prima della fine del mese")
    p_end = float(s.iloc[-1])
    p_prev = float(s[s.index <= PREC].iloc[-1])
    fx = pd.read_csv("cache/fx_monthly.csv", index_col=0, parse_dates=True).iloc[:, 0]
    fx.index = fx.index + pd.offsets.MonthEnd(0)
    fx = fx[~fx.index.duplicated(keep="first")]
    base = float(fx.loc[PREC])
    fx = fx[fx.index <= L]
    fx.loc[L] = base * p_end / p_prev
    fx.rename("eurusd").to_frame().to_csv("cache/fx_monthly.csv")
    print(f"  cache/fx_monthly.csv: {L:%Y-%m} {fx.loc[L]:.4f}")


def aggiorna_reale(L: pd.Timestamp):
    try:
        import backtest_regimi_overlay_reale10y as r10
        r10.inflazione12m(refresh=True)
        dates = pd.date_range("1968-01-31", L, freq="ME")
        r10.tasso_reale(dates, refresh=True)
    except Exception as e:
        print(f"  ATTENZIONE: CPI/tasso reale non aggiornati ({e}); uso la cache")


def aggiorna_dati(L: pd.Timestamp):
    oggi = pd.Timestamp.today().normalize()
    PREC = L - pd.offsets.MonthEnd(1)
    print(f"aggiornamento all'ultimo mese chiuso {L:%Y-%m-%d} (oggi {oggi:%Y-%m-%d})")
    print("ETF:")
    aggiorna_etf(L, oggi)
    print("cripto:")
    aggiorna_cripto(L, oggi)
    print("bond e tasso:")
    aggiorna_em710(L, oggi)
    aggiorna_ust10y(L, oggi)
    print("merci:")
    aggiorna_futures(L, PREC, oggi)
    print("cambio:")
    aggiorna_fx(L, PREC, oggi)
    print("inflazione e tasso reale:")
    aggiorna_reale(L)


MESI_SETTIMANALE = 120  # 10 anni


def calcola_grafici(L: pd.Timestamp, dates, rf, S, seg_be, W_legs):
    """Grafici del portafoglio: serie giornaliera degli ultimi 12 mesi di calendario e
    valore del portafoglio settimana per settimana (base 100) negli ultimi 120 mesi di
    calendario (10 anni). I mesi chiusi sono ancorati ai rendimenti mensili di produzione, il mese in
    corso e' una stima con i pesi del target."""
    import portafoglio_trend as pt

    n = len(dates)
    oggi = pd.Timestamp.today().normalize()
    tickers = sorted({tk for tk, _ in MAP_GIORNALIERO.values() if "+" not in tk}
                     | {"SPY", "IWD", "EURUSD=X"})
    inizio_scarico = (oggi - pd.DateOffset(months=MESI_SETTIMANALE + 2)).strftime("%Y-%m-%d")
    data_scarico = oggi + pd.Timedelta(days=1)
    dl = scarica_yf(tickers, inizio_scarico, data_scarico)
    for t in tickers:
        if t == "EURUSD=X" or (t in dl.columns and dl[t].notna().any()):
            continue
        s = _prezzo_proxy_dollari(dl, t, inizio_scarico, data_scarico)
        if s is not None:
            dl[t] = s
            print(f"  {t}: nessun prezzo giornaliero, uso {PROXY_PREZZI[t]} (ETC in euro)")
    mancanti = [t for t in tickers if t not in dl.columns or not dl[t].notna().any()]
    if mancanti:
        raise RuntimeError("dati giornalieri mancanti: " + ", ".join(mancanti))
    date_ultime = {t: dl[t].dropna().index.max() for t in tickers}
    vuoti = [t for t, d in date_ultime.items() if pd.isna(d)]
    if vuoti:
        raise RuntimeError("dati giornalieri vuoti: " + ", ".join(vuoti))
    fine = min(oggi - pd.Timedelta(days=1), max(date_ultime.values()))
    for t, d in sorted(date_ultime.items(), key=lambda x: x[1]):
        if d < fine:
            print(f"  {t}: ultimo dato {d:%Y-%m-%d}, ripeto il prezzo fino al {fine:%Y-%m-%d}")
    dl = dl[dl.index <= fine]
    for t in tickers:
        if t == "EURUSD=X" or dl[t].notna().any():
            continue
        s = _prezzo_proxy_dollari(dl, t, inizio_scarico, data_scarico)
        if s is not None:
            dl[t] = s
            print(f"  {t}: prezzi solo dopo il {fine:%Y-%m-%d}, uso {PROXY_PREZZI[t]} (ETC in euro)")
    dl = dl.ffill().bfill()
    if len(dl) < 5:
        raise RuntimeError("storico giornaliero troppo corto")
    fine = pd.Timestamp(dl.index[-1]).normalize()
    # benchmark dei grafici: S&P 500 in euro (ETF iShares Core S&P 500, CSSPX a Milano)
    bench = None
    try:
        db = scarica_yf(["CSSPX.MI"], inizio_scarico, data_scarico)
        if "CSSPX.MI" in db.columns:
            sb = db["CSSPX.MI"].dropna()
            sb = sb[sb.index <= fine]
            if len(sb):
                bench = sb.reindex(dl.index).ffill().bfill()
    except Exception as e:
        print(f"  ATTENZIONE: benchmark S&P 500 non disponibile ({e})")
    ret = dl.pct_change().fillna(0.0)
    fx = dl["EURUSD=X"]
    fxr_d = (fx.shift(1) / fx).fillna(1.0)
    Rd = pd.DataFrame(index=dl.index)
    for voce, (tk, valuta) in MAP_GIORNALIERO.items():
        if "+" in tk:
            a, b = tk.split("+")
            base = 0.5 * (ret[a] + ret[b])
        else:
            base = ret[tk]
        Rd[voce] = (1 + base) * fxr_d - 1 if valuta == "usd" else base

    # confronti del grafico: 60/40 e 60/20/20 in euro, pesi fissi, senza costi
    # (azioni = S&P 500 in euro, obbligazioni = bond EM710 in euro, oro = oro in euro)
    conf = {}
    if bench is not None:
        try:
            r_css = bench.reindex(dl.index).ffill().pct_change().fillna(0.0)
            r_bond = Rd["bond EM710"]
            r_oro = Rd["metallo - oro"]
            conf["b2"] = (1.0 + 0.6 * r_css + 0.4 * r_bond).cumprod()
            conf["b3"] = (1.0 + 0.6 * r_css + 0.2 * r_bond + 0.2 * r_oro).cumprod()
        except Exception as e:
            print(f"  ATTENZIONE: confronti 60/40 e 60/20/20 non calcolati ({e})")
            conf = {}

    mese_fine = fine.to_period("M")
    mesi = pd.period_range(mese_fine - (MESI_SETTIMANALE - 1), mese_fine, freq="M")
    inizio = mesi[0].start_time.normalize()
    prima = dl.index[dl.index < inizio]
    base_date = pd.Timestamp(prima.max()).normalize() if len(prima) else inizio
    idx = dl.index[(dl.index >= base_date) & (dl.index <= fine)]

    def pesi_mese(i):
        leva = float(S["leva"]) if i == n - 1 else float(S["leva_serie"][i])
        az = float(S["a1"][i]) * leva
        wv = float(S["w_val"][i])
        wd = np.asarray(S["W_dif_raw"][i], float)
        dose_oro_raw = 0.5 + 0.5 * float(S["seg_oro"].iloc[i])
        dose_oro = max(0.70, min(1.0, dose_oro_raw))
        met = float(S["g0"][i]) * leva
        bond = float(S["b0"][i])
        dose_btc = min(1.0, max(0.0, 0.5 + 0.5 * float(seg_be.iloc[i])))
        btc = float(S["w_btc"][i]) * dose_btc
        eth = float(S["w_btc"][i]) * (1 - dose_btc)
        q = float(S["q"][i])
        if i < n - 1:
            tr = q * W_legs.iloc[i + 1].reindex(S["R"].columns).to_numpy(dtype=float)
        else:
            tr = pt.spalma_piccoli(q * np.asarray(S["w_tr"], float), 1.0)[0]
        d = {"azioni - value": az * (1 - pt.PESO_DIFENSIVO) * wv,
             "azioni - growth": az * (1 - pt.PESO_DIFENSIVO) * (1 - wv)}
        for nome, w in zip(pt.NOMI_DIF, wd):
            d[f"azioni - {nome}"] = az * pt.PESO_DIFENSIVO * float(w)
        d["metallo - oro"] = met * dose_oro
        d["metallo - argento"] = met * (1 - dose_oro)
        d["bond EM710"] = bond
        d["bitcoin - BTC"] = btc
        d["bitcoin - ETH"] = eth
        for c, w in zip(S["R"].columns, tr):
            d[f"trend - {c}"] = float(w)
        d["cash / prestito"] = 1.0 - sum(d.values())
        return d

    def mese_end(m):
        return (m.start_time.normalize() + pd.offsets.MonthEnd(0)).normalize()

    r_prod = pd.Series(S["r0"] + (np.asarray(S["leva_serie"]) - 1) * S["Lb"],
                       index=dates[1:])
    punti_tutti = [(base_date, 100.0)]
    nav = 100.0
    w_prev = None
    for m in mesi:
        dec = (m.start_time.normalize() - pd.Timedelta(days=1)).normalize()
        if dec > dates[-1]:
            i = n - 1
        else:
            pos = int(dates.get_indexer([dec])[0])
            if pos < 0:
                continue
            i = pos
        w = pesi_mese(i)
        fine_mese = min(fine, mese_end(m))
        giorni = idx[(idx >= m.start_time.normalize()) & (idx <= fine_mese)]
        if len(giorni) == 0:
            continue
        rfi = float(rf[i])
        vals = {k: float(v) for k, v in w.items()
                if k != "cash / prestito" and abs(v) > 1e-12}
        cassa = float(w.get("cash / prestito", 0.0))
        tot_prec = sum(vals.values()) + cassa
        pr = []
        for d in giorni:
            for k in vals:
                vals[k] *= 1.0 + float(Rd.at[d, k])
            tasso = ((rfi + float(pt.o.SPREAD)) if cassa < 0 else rfi) / 365.0
            cassa *= 1.0 + tasso
            tot = sum(vals.values()) + cassa
            pr.append(tot / tot_prec - 1.0)
            tot_prec = tot
        pr = np.asarray(pr, dtype=float)
        if mese_end(m) <= L:
            tgt = float(r_prod.loc[mese_end(m)])
            sim = float(np.prod(1 + pr) - 1.0)
            if sim > -1 and len(pr):
                k = ((1 + tgt) / (1 + sim)) ** (1.0 / len(pr))
                pr = (1 + pr) * k - 1.0
        elif w_prev is not None:
            turn = sum(abs(w.get(x, 0.0) - w_prev.get(x, 0.0))
                       for x in set(w) | set(w_prev))
            pr[0] -= pt.COSTO_LATO * turn
        for d, r in zip(giorni, pr):
            nav *= 1.0 + float(r)
            punti_tutti.append((pd.Timestamp(d).normalize(), nav))
        w_prev = w

    adesso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # grafico giornaliero: ultimi 12 mesi di calendario, base 100 al giorno prima dell'inizio
    mesi12 = pd.period_range(mese_fine - 11, mese_fine, freq="M")
    inizio12 = mesi12[0].start_time.normalize()
    prima12 = [(d, v) for d, v in punti_tutti if d < inizio12]
    base12_d, base12_v = prima12[-1] if prima12 else punti_tutti[0]
    b_base12 = float(bench.loc[base12_d]) if bench is not None and base12_d in bench.index else None

    def _conf12(d, campo):
        s = conf.get(campo)
        if s is None or base12_d not in s.index or d not in s.index:
            return None
        b0, v = float(s.loc[base12_d]), float(s.loc[d])
        if not np.isfinite(b0) or b0 == 0:
            return None
        return round(100.0 * v / b0, 4)

    punti12 = [{"d": base12_d.strftime("%Y-%m-%d"), "v": 100.0}]
    if b_base12:
        punti12[0]["b"] = 100.0
    for campo in conf:
        if _conf12(base12_d, campo) is not None:
            punti12[0][campo] = 100.0
    for d, v in punti_tutti:
        if d >= inizio12:
            punto = {"d": d.strftime("%Y-%m-%d"),
                     "v": round(100.0 * v / base12_v, 4)}
            if b_base12 and d in bench.index:
                punto["b"] = round(100.0 * float(bench.loc[d]) / b_base12, 4)
            for campo in conf:
                cv = _conf12(d, campo)
                if cv is not None:
                    punto[campo] = cv
            punti12.append(punto)

    # rendimento del mese e dell'anno in corso sul NAV (il mese in corso e' una stima)
    def _valore_a(limite):
        prec = [(d, v) for d, v in punti_tutti if d <= limite]
        return prec[-1] if prec else None

    fine_ts = pd.Timestamp(fine).normalize()
    nav_fine = float(nav)
    r_mese = r_anno = None
    vm = _valore_a(fine_ts.replace(day=1) - pd.Timedelta(days=1))
    if vm is not None and vm[0] < fine_ts:
        r_mese = round(100.0 * (nav_fine / vm[1] - 1.0), 2)
    va = _valore_a(pd.Timestamp(year=fine_ts.year - 1, month=12, day=31))
    if va is not None and va[0] < fine_ts:
        r_anno = round(100.0 * (nav_fine / va[1] - 1.0), 2)

    grafico = {
        "aggiornato_il": adesso,
        "inizio": inizio12.strftime("%Y-%m-%d"),
        "base_al": base12_d.strftime("%Y-%m-%d"),
        "fine": fine.strftime("%Y-%m-%d"),
        "chiuso_fino_al": L.strftime("%Y-%m-%d"),
        "mese_in_corso": bool(fine > L),
        "base": 100.0,
        "benchmark": "S&P 500 in euro (CSSPX)" if bench is not None else None,
        "benchmark2": "60/40 (S&P 500 + bond EM710)" if "b2" in conf else None,
        "benchmark3": "60/20/20 (S&P 500 + bond EM710 + oro)" if "b3" in conf else None,
        "mese_in_corso_pct": r_mese,
        "anno_in_corso_pct": r_anno,
        "mese_riferimento": fine_ts.strftime("%Y-%m"),
        "anno": int(fine_ts.year),
        "punti": punti12,
    }

    # valore settimanale: ultimi 120 mesi (10 anni) di calendario, base 100, chiusura di fine settimana
    sett = {}
    for d, v in punti_tutti:
        if d >= inizio:
            sett[d.to_period("W-SUN")] = (d, v)
    b_base = float(bench.loc[base_date]) if bench is not None and base_date in bench.index else None

    def _conf_sett(d, campo):
        s = conf.get(campo)
        if s is None or base_date not in s.index or d not in s.index:
            return None
        b0, v = float(s.loc[base_date]), float(s.loc[d])
        if not np.isfinite(b0) or b0 == 0:
            return None
        return round(100.0 * v / b0, 2)

    punti_sett = [{"d": base_date.strftime("%Y-%m-%d"), "r": None, "v": 100.0}]
    if b_base:
        punti_sett[0]["b"] = 100.0
    for campo in conf:
        if _conf_sett(base_date, campo) is not None:
            punti_sett[0][campo] = 100.0
    prec = 100.0
    for wk in sorted(sett):
        d, v = sett[wk]
        punto = {"d": d.strftime("%Y-%m-%d"),
                 "r": round(100.0 * (v / prec - 1.0), 3),
                 "v": round(v, 2)}
        if b_base and d in bench.index:
            punto["b"] = round(100.0 * float(bench.loc[d]) / b_base, 2)
        for campo in conf:
            cv = _conf_sett(d, campo)
            if cv is not None:
                punto[campo] = cv
        punti_sett.append(punto)
        prec = v
    settimanale = {
        "aggiornato_il": adesso,
        "inizio": inizio.strftime("%Y-%m-%d"),
        "base_al": base_date.strftime("%Y-%m-%d"),
        "fine": fine.strftime("%Y-%m-%d"),
        "chiuso_fino_al": L.strftime("%Y-%m-%d"),
        "mese_in_corso": bool(fine > L),
        "base": 100.0,
        "benchmark": "S&P 500 in euro (CSSPX)" if bench is not None else None,
        "benchmark2": "60/40 (S&P 500 + bond EM710)" if "b2" in conf else None,
        "benchmark3": "60/20/20 (S&P 500 + bond EM710 + oro)" if "b3" in conf else None,
        "punti": punti_sett,
    }
    return grafico, settimanale


def _assembla_target(L: pd.Timestamp, dates, Rb, fxr, y_eur, S):
    """Dizionario del target del mese dopo L dai segnali S gia' calcolati (le ultime righe
    di S sono i dati chiusi a L). Restituisce anche W_legs (sleeve) e seg_be (BTC/ETH)."""
    import portafoglio_trend as pt

    leva = float(S["leva"])

    # dose BTC/ETH fresca: segnale dell'ultimo mese chiuso, con lo stesso Re usato da
    # segnali_di_produzione (tabella_pesi stampa la dose del mese prima)
    rbtc = pt.costruisci_sei(dates, S["Re"], Rb, S["Rg"], fxr)[0]["bitcoin"].to_numpy()
    reth = pt.ethereum_eur(dates, fxr)
    seg_be = pt.seg_rapporto(rbtc, reth)["rel"]
    dose_btc = 0.5 + 0.5 * float(seg_be.iloc[-1])
    dose_btc = min(1.0, max(0.0, dose_btc))

    with contextlib.redirect_stdout(io.StringIO()):
        tab = pt.tabella_pesi(S, leva)
    tab = tab.copy()
    w_btc_tot = float(S["w_btc"][-1])
    for i, row in tab.iterrows():
        if row["asset"] == "bitcoin - BTC":
            tab.loc[i, "peso % NAV"] = round(100 * w_btc_tot * dose_btc, 2)
        elif row["asset"] == "bitcoin - ETH":
            tab.loc[i, "peso % NAV"] = round(100 * w_btc_tot * (1 - dose_btc), 2)
    # il trend su azioni, bond, oro e argento si somma alle voci corrispondenti;
    # restano come righe a parte solo le merci del trend (se diverse da zero)
    trend_tutte = [{"voce": str(r["asset"]), "peso_pct": float(r["peso % NAV"])}
                   for _, r in tab[tab["asset"].str.startswith("trend - ")].iterrows()]

    def _idx(nome):
        m = tab.index[tab["asset"] == nome]
        return int(m[0]) if len(m) else None

    def _add(nome, delta):
        i = _idx(nome)
        if i is not None:
            tab.loc[i, "peso % NAV"] = round(float(tab.loc[i, "peso % NAV"]) + delta, 2)

    i_ta = _idx("trend - azioni")
    if i_ta is not None:
        ta = float(tab.loc[i_ta, "peso % NAV"])
        iv, ig = _idx("azioni - value"), _idx("azioni - growth")
        v = float(tab.loc[iv, "peso % NAV"]) if iv is not None else 0.0
        g = float(tab.loc[ig, "peso % NAV"]) if ig is not None else 0.0
        tot = v + g
        if tot > 0:
            if iv is not None:
                tab.loc[iv, "peso % NAV"] = round(v + ta * v / tot, 2)
            if ig is not None:
                tab.loc[ig, "peso % NAV"] = round(g + ta * g / tot, 2)
        elif iv is not None:
            tab.loc[iv, "peso % NAV"] = round(v + ta, 2)
    for nome_trend, nome_voce in (("trend - bond", "bond EM710"),
                                  ("trend - oro", "metallo - oro"),
                                  ("trend - argento", "metallo - argento")):
        it = _idx(nome_trend)
        if it is not None:
            _add(nome_voce, float(tab.loc[it, "peso % NAV"]))

    assorbite = {"trend - azioni", "trend - bond", "trend - oro", "trend - argento"}
    merci = tab[tab["asset"].str.startswith("trend - ") & ~tab["asset"].isin(assorbite)].copy()
    merci_nonzero = merci[merci["peso % NAV"].abs() >= 0.005]
    corpo = tab[~tab["asset"].str.startswith("trend - ") & (tab["asset"] != "cash / prestito")]
    cassa = tab[tab["asset"] == "cash / prestito"]
    tab = pd.concat([corpo, merci_nonzero, cassa], ignore_index=True)
    tab["su 100.000"] = (1000 * tab["peso % NAV"]).round(0)

    posizioni = [{"voce": str(r["asset"]), "peso_pct": float(r["peso % NAV"]),
                  "euro_100k": float(r["su 100.000"])} for _, r in tab.iterrows()]
    per_voce = {p["voce"]: p["peso_pct"] for p in posizioni}
    trend_merci = [{"voce": str(r["asset"]).replace("trend - ", ""),
                    "peso_pct": float(r["peso % NAV"])} for _, r in merci.iterrows()]

    mese_dopo = MESI_IT[L.month % 12]
    anno_dopo = L.year + (1 if L.month == 12 else 0)
    real_ok = S["real_raw"].dropna()
    w_val = float(S["w_val"][-1])
    wd = np.asarray(S["W_dif_raw"][-1], float)

    out = {
        "aggiornato_il": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dati_fino_al": L.strftime("%Y-%m-%d"),
        "target_per": f"{mese_dopo} {anno_dopo}",
        "leva": round(leva, 2),
        "overlay_pct": round(100 * float(S["e0"][-1]), 0),
        "quota_trend_pct": round(100 * float(S["q"][-1]), 0),
        "bond_investito": not bool(S["cash_bond"][-1]),
        "bond_fuori_trend": bool(S["bond_fuori"]),
        "value_pct": round(100 * w_val, 0),
        "growth_pct": round(100 * (1 - w_val), 0),
        "difensive": {n: round(100 * float(w), 1) for n, w in zip(pt.NOMI_DIF, wd)},
        "oro_pct": per_voce.get("metallo - oro", 0.0),
        "argento_pct": per_voce.get("metallo - argento", 0.0),
        "bond_pct": per_voce.get("bond EM710", 0.0),
        "btc_pct": per_voce.get("bitcoin - BTC", 0.0),
        "eth_pct": per_voce.get("bitcoin - ETH", 0.0),
        "cash_pct": per_voce.get("cash / prestito", 0.0),
        "trend": trend_tutte,
        "trend_merci": trend_merci,
        "posizioni": posizioni,
        "tasso_reale_10y": round(float(real_ok.iloc[-1]), 2),
        "tasso_reale_mese": real_ok.index[-1].strftime("%Y-%m"),
        "decennale_euro_pct": round(100 * float(y_eur.iloc[-1]), 2),
        "segnale_oro": round(float(S["seg_oro"].iloc[-1]), 2),
        "segnale_btc_eth": round(float(seg_be.iloc[-1]), 2),
        "dose_btc_pct": round(100 * dose_btc, 0),
    }
    W_legs, _ = pt.spalma_sleeve(pt.tsmom(S["R"])[1], S["q"])
    return out, W_legs, seg_be


def calcola_target(L: pd.Timestamp):
    import portafoglio_trend as pt

    dates, rf, Re, Rb, Rg, fxr, y_eur, ff, px = pt.carica_tutto()
    if dates[-1] != L:
        raise RuntimeError(f"i dati arrivano al {dates[-1]:%Y-%m-%d}, atteso {L:%Y-%m-%d}")
    S = pt.segnali_di_produzione(dates, rf, Re, Rb, Rg, fxr, y_eur, ff, px)
    out, W_legs, seg_be = _assembla_target(L, dates, Rb, fxr, y_eur, S)
    try:
        grafici = calcola_grafici(L, dates, rf, S, seg_be, W_legs)
    except Exception as e:
        print(f"ATTENZIONE: grafici non aggiornati ({e})")
        grafici = None
    return out, grafici


def calcola_rendimenti(L: pd.Timestamp):
    """Rendimenti mensili degli strumenti del piano per i 12 mesi target (da L+1 mese indietro).
    Apertura-apertura: dal primo giorno di borsa del mese al primo giorno di borsa del mese dopo.
    L'ultimo mese (in corso) arriva all'ultimo prezzo disponibile. Scrive docs/rendimenti.json."""
    oggi = pd.Timestamp.today().normalize()
    ultimo_mese = L.to_period("M") + 1
    mesi = [ultimo_mese - i for i in range(11, -1, -1)]
    inizio = mesi[0].start_time.normalize() - pd.Timedelta(days=10)
    tks = sorted(set(REND_TICKER.values()) | set(REND_USD.values()) |
                 set(REND_ETP.values()) | {"EURUSD=X", "^DJI", "^NDX"})
    import yfinance as yf
    raw = yf.download(tks, start=inizio.strftime("%Y-%m-%d"),
                      end=(oggi + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                      auto_adjust=True, progress=False, group_by="column")
    if isinstance(raw.columns, pd.MultiIndex):
        close_df = raw["Close"].copy()
        open_df = raw["Open"].copy()
    else:
        close_df = raw[["Close"]].copy()
        open_df = raw[["Open"]].copy()
    if isinstance(tks, str):
        close_df.columns = [tks]
        open_df.columns = [tks]
    close_df.index = pd.to_datetime(close_df.index).tz_localize(None).normalize()
    open_df.index = pd.to_datetime(open_df.index).tz_localize(None).normalize()

    fx_close = close_df["EURUSD=X"].ffill()
    fx_open = open_df["EURUSD=X"].ffill()
    close_daily = {}
    open_daily = {}
    for k, tk in REND_TICKER.items():
        close_daily[k] = close_df[tk].ffill()
        open_daily[k] = open_df[tk].ffill()
    for nome, tk in REND_USD.items():
        close_daily[nome] = close_df[tk].ffill() / fx_close
        open_daily[nome] = open_df[tk].ffill() / fx_open

    # apertura-apertura: dal primo giorno di borsa del mese al primo del mese dopo
    mo = pd.DataFrame(open_daily).resample("MS").first()
    mo.index = mo.index.to_period("M")
    rend = (mo.shift(-1) / mo - 1) * 100
    # mese in corso: stima fino all'ultimo prezzo disponibile
    if len(mo) > 0:
        ultimo_mes = mo.index[-1]
        for k in open_daily:
            if k in mo.columns:
                ultimo_prezzo = open_daily[k].iloc[-1] if len(open_daily[k]) else float("nan")
                if pd.notna(ultimo_prezzo) and pd.notna(mo.loc[ultimo_mes, k]) and mo.loc[ultimo_mes, k] != 0:
                    rend.loc[ultimo_mes, k] = (ultimo_prezzo / mo.loc[ultimo_mes, k] - 1) * 100

    sorella = {}
    for k, (base, leva) in REND_LEVA.items():
        if k in REND_ETP and (base not in sorella or leva < sorella[base][1]):
            sorella[base] = (k, leva)
    for k, (base, leva) in REND_LEVA.items():
        rend[k] = rend[base] * leva
        tk = REND_ETP.get(k)
        if not tk:
            continue
        c = open_df[tk].dropna() if tk in open_df.columns else pd.Series(dtype=float)
        if len(c) < 5:
            continue
        r_d = c.pct_change()
        sk, sl = sorella[base]
        if sk == k:
            rb_d = None
        elif REND_ETP.get(sk) in (open_df.columns if hasattr(open_df, "columns") else []) and \
                open_df[REND_ETP[sk]].notna().sum() >= 5:
            sc = open_df[REND_ETP[sk]].dropna()
            rb_d = sc.pct_change().reindex(c.index).ffill() / sl
        else:
            rb_d = open_daily[base].pct_change().reindex(c.index).ffill()
        if rb_d is not None:
            atteso = leva * rb_d
            salto = (r_d - atteso).abs() > 0.30
            if salto.any():
                r_d[salto] = atteso[salto].clip(lower=-1)
        idx = (1 + r_d.fillna(0)).cumprod()
        m = idx.resample("MS").first()
        m.index = m.index.to_period("M")
        rr = (m.shift(-1) / m - 1) * 100
        # mese in corso: stima fino all'ultimo prezzo disponibile
        if len(m) > 0:
            ultimo_mes = m.index[-1]
            ultimo_val = idx.iloc[-1] if len(idx) else float("nan")
            if pd.notna(ultimo_val) and pd.notna(m.loc[ultimo_mes]) and m.loc[ultimo_mes] != 0:
                rr.loc[ultimo_mes] = (ultimo_val / m.loc[ultimo_mes] - 1) * 100
        rr = rr.reindex(rend.index)
        rend[k] = rr.where(rr.notna(), rend[k])
    barriere = barriere_turbo()
    for k, (tk, ko0) in TURBO_REND.items():
        if tk not in open_df.columns:
            continue
        ko = barriere.get(k, ko0)
        op = open_df[tk].ffill()
        v = op.resample("MS").first() - ko
        rr = (v.shift(-1) / v - 1) * 100
        ultimo_px = op.dropna().iloc[-1] if op.notna().any() else float("nan")
        if len(v) and pd.notna(ultimo_px) and pd.notna(v.iloc[-1]) and v.iloc[-1] > 0:
            rr.iloc[-1] = ((ultimo_px - ko) / v.iloc[-1] - 1) * 100
        rr.index = rr.index.to_period("M")
        rend[k] = rr.reindex(rend.index)
    ultimo_giorno = max(close_df[k].dropna().index.max() for k in close_df.columns)
    out_mesi = {}
    for p in mesi:
        if p not in rend.index:
            continue
        riga = {}
        for k in [*REND_TICKER, *REND_LEVA, "oro1", "argento1", "brk1", *TURBO_REND]:
            v = rend.loc[p, k] if k in rend.columns else float("nan")
            riga[k] = round(float(v), 2) if pd.notna(v) else None
        out_mesi[p.strftime("%Y-%m")] = riga
    out = {
        "aggiornato_il": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ultimo_giorno": ultimo_giorno.strftime("%Y-%m-%d"),
        "mese_in_corso": ultimo_giorno.strftime("%Y-%m"),
        "mesi": out_mesi,
    }
    RENDIMENTI.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")),
                          encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Anteprima del target del mese successivo: tratta il mese in corso come se fosse
# gia' chiuso, con i prezzi giornalieri fino all'ultimo giorno disponibile. I file
# mensili vengono estesi solo per il calcolo e poi sempre ripristinati.
# ---------------------------------------------------------------------------
PREZZI_ETF = {
    "cache/etf_reali.csv": ["GLD", "IVE", "IVW", "IWB", "IWD", "IWF", "SPY"],
    "cache/etf_settori.csv": ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU",
                              "XLV", "XLY"],
    "cache/brk_spy_value.csv": ["BRK-B", "IVE", "IWD", "SPY"],
}
PREZZI_SINGOLI = (
    ("cache/bitcoin.csv", "BTC", "BTC-USD"),
    ("cache/ethereum.csv", "ETH", "ETH-USD"),
    ("dati_lunghi/em710.csv", "em710", "EM710.MI"),
)
PREZZI_FUTURES = (
    ("dati_lunghi/gold_lbma_monthly.csv", "Price", "GC=F"),
    ("dati_lunghi/silver_monthly.csv", "Price", "SI=F"),
    ("dati_lunghi/softs_monthly.csv", "cocoa", "CC=F"),
    ("dati_lunghi/softs_monthly.csv", "sugar", "SB=F"),
    ("dati_lunghi/softs_monthly.csv", "coffee", "KC=F"),
    ("dati_lunghi/comm_monthly.csv", "copper", "HG=F"),
    ("dati_lunghi/comm_monthly.csv", "palladium", "PA=F"),
    ("dati_lunghi/comm_monthly.csv", "oil", "CL=F"),
    ("dati_lunghi/comm_monthly.csv", "soybeans", "ZS=F"),
)
TICKER_ANTEPRIMA = sorted(
    {tk for cols in PREZZI_ETF.values() for tk in cols}
    | {tk for _, _, tk in PREZZI_SINGOLI} | {tk for _, _, tk in PREZZI_FUTURES}
    | {"EURUSD=X", "^TNX"})


def _leggi_mensile(path):
    with open(path, encoding="utf-8") as fh:
        testa = fh.readline().strip().split(",")[0]
    px = pd.read_csv(path, index_col=0, parse_dates=True)
    px.index = px.index + pd.offsets.MonthEnd(0)
    px.index.name = testa if testa else None
    return px


def _ultimo_prezzo(cl, tk, fino):
    if tk not in cl.columns:
        return None
    s = cl[tk].dropna()
    s = s[s.index <= fino]
    return float(s.iloc[-1]) if len(s) else None


def _data_ultimo_prezzo(cl, tk, fino):
    if tk not in cl.columns:
        return None
    s = cl[tk].dropna()
    s = s[s.index <= fino]
    return s.index[-1] if len(s) else None


def _estendi_mese_corrente(L, E, cl, D):
    """Aggiunge ai file mensili la riga parziale E (fine del mese in corso): ogni serie
    viene riscalata col rendimento del suo prezzo giornaliero da L a D. Se un prezzo
    giornaliero manca si usa l'ultimo dato disponibile del ticker; se non c'e' proprio,
    la serie resta ferma al valore di L."""
    def rapporto(tk):
        p_d = _ultimo_prezzo(cl, tk, D)
        p_l = _ultimo_prezzo(cl, tk, L)
        if p_d is not None and p_l is not None and p_l != 0:
            data = _data_ultimo_prezzo(cl, tk, D)
            if data is not None and (D - data).days > 3:
                print(f"  {tk}: ultimo prezzo disponibile al {data:%Y-%m-%d}, uso quello")
            return p_d / p_l
        print(f"  {tk}: prezzi mancanti, resta il valore di fine mese")
        return 1.0

    def salva(px, path, fmt=None):
        out = px.copy()
        if fmt:
            out.index = out.index.strftime(fmt)
        out.to_csv(path)

    for path, cols in PREZZI_ETF.items():
        px = _leggi_mensile(path)
        for col in sorted(set(cols)):
            px.loc[E, col] = float(px.loc[L, col]) * rapporto(col)
        salva(px, path)
    for path, col, tk in PREZZI_SINGOLI:
        px = _leggi_mensile(path)
        px.loc[E, col] = float(px.loc[L, col]) * rapporto(tk)
        salva(px, path)
    per_file = {}
    for path, col, tk in PREZZI_FUTURES:
        per_file.setdefault(path, []).append((col, tk))
    for path, cols in per_file.items():
        px = _leggi_mensile(path)
        for col, tk in cols:
            px.loc[E, col] = float(px.loc[L, col]) * rapporto(tk)
        salva(px, path, "%Y-%m" if "gold_lbma" in path else None)
    px = _leggi_mensile("cache/fx_monthly.csv")
    col = px.columns[0]
    px.loc[E, col] = float(px.loc[L, col]) * rapporto("EURUSD=X")
    salva(px, "cache/fx_monthly.csv")
    px = _leggi_mensile("dati_lunghi/ust10y_monthly.csv")
    tnx = _ultimo_prezzo(cl, "^TNX", D)
    px.loc[E, px.columns[0]] = ((tnx / 10.0 if tnx > 20 else tnx) / 100.0
                                 if tnx is not None else float(px.loc[L, px.columns[0]]))
    salva(px, "dati_lunghi/ust10y_monthly.csv")


def _scarica_prezzi_anteprima(L, ieri):
    """Chiusure giornaliere dei ticker dell'anteprima dall'ultimo mese chiuso a ieri.
    Ritenta da solo i ticker che il download unico non ha restituito; se il prezzo
    giornaliero di un ticker manca proprio, prende l'ultimo dato disponibile (anche
    piu' indietro) o, in mancanza, l'ETC in euro sullo stesso sottostante."""
    inizio = (L - pd.Timedelta(days=12)).strftime("%Y-%m-%d")
    inizio_lungo = (L - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    fine = (ieri + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    cl = scarica_yf(TICKER_ANTEPRIMA, inizio, fine)
    cl = cl[cl.index <= ieri]

    def prova(tk, da):
        for _ in range(2):
            try:
                d = scarica_yf([tk], da, fine)
                d = d[d.index <= ieri]
                if len(d) and d.iloc[:, 0].notna().any():
                    return d.iloc[:, 0]
            except Exception:
                pass
        return None

    for tk in TICKER_ANTEPRIMA:
        if tk in cl.columns and cl[tk].notna().any():
            continue
        s = prova(tk, inizio) or prova(tk, inizio_lungo)
        if s is not None:
            cl[tk] = s
    for tk in PROXY_PREZZI:
        if _ultimo_prezzo(cl, tk, L) is not None:
            continue
        s = _prezzo_proxy_dollari(cl, tk, inizio, fine, ieri)
        if s is not None:
            cl[tk] = s
            data = _data_ultimo_prezzo(cl, tk, ieri)
            print(f"  {tk}: nessun prezzo giornaliero, uso {PROXY_PREZZI[tk]} "
                  f"(ultimo dato {data:%Y-%m-%d})")
    return cl


def _spazio_temporaneo(fonti):
    """Cartella temporanea con i dati del repo: copie dei file mensili da estendere,
    collegamenti a tutti gli altri. Cosi' l'estensione del mese in corso non tocca i file
    veri del repo."""
    tmp = Path(tempfile.mkdtemp(prefix="pt_anteprima_"))
    fonti = set(fonti)
    for voce in os.listdir(ROOT):
        src = ROOT / voce
        if src.is_dir():
            if voce not in ("cache", "dati_lunghi", "data"):
                continue
            (tmp / voce).mkdir()
            for f in src.iterdir():
                if not f.is_file():
                    continue
                rel = f"{voce}/{f.name}"
                if rel in fonti:
                    shutil.copy2(f, tmp / voce / f.name)
                else:
                    os.symlink(f, tmp / voce / f.name)
        elif src.is_file():
            os.symlink(src, tmp / voce)
    return tmp


def _soglie_anteprima(dates, S, out):
    """Soglie di prezzo che cambierebbero la decisione per il mese successivo.
    Sono variazioni % rispetto all'ultimo dato disponibile, da qui alla fine del mese:
      - stile: quanto l'altro stile deve battere quello attuale (regola media 12 mesi);
      - argento: quanto l'argento deve salire o scendere rispetto all'oro (momentum
        1/3/6/12 mesi del rapporto oro/argento, dose del metallo);
      - ETH: quanto l'ETH deve salire o scendere rispetto al BTC (momentum 1/3/6/12
        mesi del rapporto BTC/ETH, dose del satellite bitcoin/ethereum).
    Va chiamata mentre i file mensili estesi (mese in corso) sono nella cartella corrente."""
    H = (1, 3, 6, 12)
    E = dates[-1]

    def prezzo(path, col):
        s = _leggi_mensile(path)[col]
        return s.reindex(dates).ffill().astype(float)

    # --- stile value/growth (regola media12 di peso_value) ---
    v = np.asarray(S["v_st"], float)
    g = np.asarray(S["g_st"], float)
    rap = pd.Series((1 + v).cumprod() / (1 + g).cumprod(), index=dates)
    valore = bool(rap.iloc[-1] > rap.rolling(12).mean().iloc[-1])
    # valore critico di rap a fine mese: rap_E = (somma(rap_E-11..E-1) + rap_E) / 12
    rap_crit = float(rap.iloc[-12:-1].sum()) / 11.0
    rap_senza = float(rap.iloc[-2])
    x_ora = float(rap.iloc[-1]) / rap_senza
    x_crit = rap_crit / rap_senza
    stile = None
    if rap_senza > 0 and x_ora > 0 and x_crit > 0:
        if valore:
            pct = (x_ora / x_crit - 1.0) * 100.0
            da, a = "value", "growth"
        else:
            pct = (x_crit / x_ora - 1.0) * 100.0
            da, a = "growth", "value"
        stile = {"attuale": da, "da": da, "a": a,
                 "value_pct": out["value_pct"], "growth_pct": out["growth_pct"],
                 "soglia_pct": round(max(0.0, pct), 1)}

    # --- rapporti con momentum a 1/3/6/12 mesi (oro/argento, BTC/ETH) ---
    def passi_seg(ratio):
        """Segno medio di oggi e passi che cambiano i segni, se il secondo elemento
        del rapporto sale ('su') o scende ('giu') rispetto al primo."""
        ratio = ratio.reindex(dates).ffill().astype(float)
        if len(ratio) < 14 or not np.isfinite(ratio.iloc[-1]):
            return None, []
        rE = float(ratio.iloc[-1])
        segni, su, giu = [], [], []
        for i, h in enumerate(H):
            rh = float(ratio.iloc[-1 - h])
            if not np.isfinite(rh) or rh <= 0:
                return None, []
            s = int(np.sign(rE - rh))
            segni.append(s)
            f = rE / rh
            if s > 0:
                su.append(((f - 1.0) * 100.0, i))
            elif s < 0:
                giu.append(((1.0 - f) * 100.0, i))
        seg = sum(segni) / len(H)
        passi = []
        for lista, delta, direzione in ((su, -0.5, "su"), (giu, +0.5, "giu")):
            lista.sort()
            s = seg
            for pct, _i in lista:
                s += delta
                passi.append((direzione, round(max(0.0, pct), 1), s))
        return seg, passi

    # argento rispetto all'oro: la dose del metallo e' max(70%, 50% + 50% * seg) di oro
    seg_og, passi_og = passi_seg(prezzo("dati_lunghi/gold_lbma_monthly.csv", "Price")
                                 / prezzo("dati_lunghi/silver_monthly.csv", "Price"))
    met = float(S["g0"][-1]) * float(S["leva"])
    tr = {str(x["voce"]): float(x["peso_pct"]) for x in out.get("trend", [])}
    tro = tr.get("trend - oro", 0.0) / 100.0
    tra = tr.get("trend - argento", 0.0) / 100.0

    def arg_da_seg(s):
        return max(0.0, min(0.30, 0.5 - 0.5 * s))

    passi_arg = []
    prev = arg_da_seg(seg_og) if seg_og is not None else None
    for direzione, pct, s2 in passi_og:
        arg = arg_da_seg(s2)
        if prev is not None and abs(arg - prev) < 0.002:
            continue
        prev = arg
        passi_arg.append({"direzione": direzione, "soglia_pct": pct,
                          "argento_metallo_pct": round(100 * arg, 1),
                          "argento_pct_nav": round(100 * (met * arg + tra), 2),
                          "oro_pct_nav": round(100 * (met * (1 - arg) + tro), 2)})
    argento = None
    if seg_og is not None:
        argento = {"segnale": round(seg_og, 2), "metallo_pct": round(100 * met, 2),
                   "argento_pct_nav": out["argento_pct"], "oro_pct_nav": out["oro_pct"],
                   "argento_pct_metallo": round(100 * arg_da_seg(seg_og), 1),
                   "passi": passi_arg}

    # ETH rispetto al BTC: dose BTC = 50% + 50% * seg del rapporto BTC/ETH
    seg_be, passi_be = passi_seg(prezzo("cache/bitcoin.csv", "BTC")
                                 / prezzo("cache/ethereum.csv", "ETH"))
    wbtc = float(S["w_btc"][-1])

    def dose_da_seg(s):
        return min(1.0, max(0.0, 0.5 + 0.5 * s))

    passi_eth = []
    prev = dose_da_seg(seg_be) if seg_be is not None else None
    for direzione, pct, s2 in passi_be:
        dose = dose_da_seg(s2)
        if prev is not None and abs(dose - prev) < 0.002:
            continue
        prev = dose
        passi_eth.append({"direzione": direzione, "soglia_pct": pct,
                          "btc_pct_nav": round(100 * wbtc * dose, 2),
                          "eth_pct_nav": round(100 * wbtc * (1 - dose), 2)})
    eth = None
    if seg_be is not None:
        eth = {"segnale": round(seg_be, 2), "btc_pct_nav": out["btc_pct"],
               "eth_pct_nav": out["eth_pct"], "passi": passi_eth}

    return {"stile": stile, "argento": argento, "eth": eth}


def calcola_anteprima(L: pd.Timestamp):
    """Anteprima del target del mese dopo quello in corso: tratta il mese in corso come se
    fosse gia' chiuso, con i prezzi giornalieri fino all'ultimo giorno disponibile (di
    solito ieri). Restituisce None se il mese in corso non ha ancora prezzi. I file
    mensili sono estesi solo in una cartella temporanea, mai in quella del repo."""
    import portafoglio_trend as pt

    oggi = pd.Timestamp.today().normalize()
    E = (L + pd.offsets.MonthEnd(1)).normalize()          # fine del mese in corso
    ieri = oggi - pd.Timedelta(days=1)
    cl = _scarica_prezzi_anteprima(L, ieri)
    mancanti = [t for t in TICKER_ANTEPRIMA
                if t not in cl.columns or not cl[t].notna().any()]
    if mancanti:
        print("  ATTENZIONE: nessun prezzo giornaliero per " + ", ".join(mancanti))
    cl = cl.dropna(how="all")
    if len(cl) == 0:
        raise RuntimeError("nessun prezzo giornaliero recente")
    D = pd.Timestamp(cl.index.max()).normalize()
    if D <= L:
        return None

    tmp = _spazio_temporaneo(pt.FONTI_DATI)
    cwd0 = os.getcwd()
    soglie = None
    try:
        os.chdir(tmp)
        _estendi_mese_corrente(L, E, cl, D)
        dates, rf, Re, Rb, Rg, fxr, y_eur, ff, px = pt.carica_tutto()
        if dates[-1] != E:
            raise RuntimeError(f"dati estesi al {dates[-1]:%Y-%m-%d}, atteso {E:%Y-%m-%d}")
        S = pt.segnali_di_produzione(dates, rf, Re, Rb, Rg, fxr, y_eur, ff, px)
        out, _W, _sb = _assembla_target(E, dates, Rb, fxr, y_eur, S)
        try:
            soglie = _soglie_anteprima(dates, S, out)
        except Exception as e:
            print(f"  ATTENZIONE: soglie non calcolate ({e})")
    finally:
        os.chdir(cwd0)
        shutil.rmtree(tmp, ignore_errors=True)
    if soglie is not None:
        out["soglie"] = soglie
    out["dati_fino_al"] = D.strftime("%Y-%m-%d")
    out["mese_chiuso_al"] = L.strftime("%Y-%m-%d")
    out["stima"] = True
    out["aggiornato_il"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return out


def _vont_headers() -> dict:
    return {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/126 Safari/537.36",
            "Accept": "application/json", "Content-Type": "application/json",
            "Referer": "https://markets.vontobel.com/it-it/"}


def leggi_scelta_turbo() -> dict:
    """Turbo scelti (turbo_vontobel.json); se il file manca, i valori iniziali."""
    scelta = {k: dict(v) for k, v in TURBO_VONT_INIZIALE.items()}
    if TURBO_VONT.exists():
        try:
            for k, v in json.loads(TURBO_VONT.read_text(encoding="utf-8")).get("turbo", {}).items():
                if k in scelta and v.get("isin"):
                    for campo in ("isin", "nome", "ulins_id", "barriera", "scadenza"):
                        if v.get(campo) is not None:
                            scelta[k][campo] = v[campo]
        except Exception as e:
            print(f"  ATTENZIONE: turbo_vontobel.json non leggibile ({e}), uso i valori iniziali")
    return scelta


def barriere_turbo() -> dict:
    """Barriere in uso dei turbo (dalla scelta corrente, altrimenti da TURBO_REND)."""
    scelta = leggi_scelta_turbo()
    out = {}
    for k, (_tk, ko) in TURBO_REND.items():
        try:
            out[k] = float(scelta[k]["barriera"])
        except Exception:
            out[k] = float(ko)
    return out


def _vont_dettaglio(sessione, isin):
    r = sessione.get(f"{TURBO_VONT_API}/productdetailpage/{isin}?c=it-it", timeout=25)
    if r.status_code != 200:
        return None
    d = r.json()
    if not d.get("isSuccess"):
        return None
    return d.get("payload") or {}


def _vont_scadenza(payload):
    for f in payload.get("primaryFeatures") or []:
        if f.get("$type") == "ProductFeatureFinalFixingDto" and f.get("date"):
            return str(f["date"])[:10]
    for ev in payload.get("lifeCycle") or []:
        if ev.get("type") == 7 and ev.get("occurrence"):
            return str(ev["occurrence"])[:10]
    return None


def _vont_cerca_alternativa(sessione, ulins_id, barriera_rif, limite):
    """Turbo long (productType 4, direzione 1) dello stesso sottostante con la scadenza
    piu' lontana possibile e non prima di 'limite' (nessuna scadenza il mese prossimo).
    A parita' di scadenza sceglie la barriera piu' vicina a quella attuale."""
    trovati = []
    for pagina in range(5):
        body = {"productType": 4, "page": pagina, "pageSize": 100,
                "filters": [{"property": 1, "selectedItems": [{"key": ulins_id}]}]}
        r = sessione.post(f"{TURBO_VONT_API}/products/search?c=it-it", json=body, timeout=25)
        if r.status_code != 200:
            break
        d = r.json().get("payload") or {}
        trovati += d.get("items") or []
        if len(trovati) >= int(d.get("totalCount") or 0) or not d.get("items"):
            break
    cand = []
    for it in trovati:
        if it.get("direction") != 1:
            continue
        sc = (it.get("maturity") or "")[:10]
        if not sc or sc < limite:
            continue
        if (it.get("price") or {}).get("bid") is None:
            continue
        cand.append(it)
    if not cand:
        return None
    sc_max = max((it.get("maturity") or "")[:10] for it in cand)
    ultimi = [it for it in cand if (it.get("maturity") or "")[:10] == sc_max]
    rif = float(barriera_rif or 0)
    return min(ultimi, key=lambda it: abs(float(it.get("knockOut") or 0) - rif))


def verifica_turbo_vontobel(oggi=None):
    """Verifica su Vontobel Markets ogni turbo in uso. Se il certificato non e' piu'
    disponibile, o scade nel mese in corso, ne prende un altro long sullo stesso
    sottostante con la scadenza piu' lontana possibile (che non scada il mese prossimo).
    Aggiorna turbo_vontobel.json. Restituisce None se Vontobel non risponde."""
    import requests

    oggi = pd.Timestamp.today().normalize() if oggi is None else pd.Timestamp(oggi).normalize()
    primo = oggi.replace(day=1)
    mese_corrente = oggi.strftime("%Y-%m")
    limite = (primo + pd.DateOffset(months=2)).strftime("%Y-%m-%d")  # 1o del mese dopo il prossimo
    scelta = leggi_scelta_turbo()
    sessione = requests.Session()
    sessione.headers.update(_vont_headers())
    for k in TURBO_REND:
        v = scelta[k]
        isin = v["isin"]
        det = _vont_dettaglio(sessione, isin)
        data = (det or {}).get("data") or {}
        scad = _vont_scadenza(det) if det else None
        bid = ((det or {}).get("price") or {}).get("bid")
        disponibile = bool(det and data.get("isin") == isin and data.get("isActive")
                           and not data.get("isEndOfLifeComplete") and bid is not None
                           and scad and scad > oggi.strftime("%Y-%m-%d"))
        motivo = None
        if not disponibile:
            motivo = "non disponibile su Vontobel"
        elif scad[:7] == mese_corrente:
            motivo = f"scade questo mese ({scad})"
        if motivo is None:
            v["scadenza"] = scad
            if data.get("knockOut"):
                v["barriera"] = float(data["knockOut"])
            v["disponibile"] = True
            print(f"  turbo {k}: {isin} disponibile su Vontobel (scadenza {scad}, "
                  f"barriera {v['barriera']:g})")
            continue
        print(f"  turbo {k}: {isin} {motivo}: cerco un altro turbo Vontobel")
        alt = _vont_cerca_alternativa(sessione, v.get("ulins_id"), v.get("barriera"), limite)
        if alt is None:
            v["disponibile"] = False
            print(f"    ATTENZIONE: nessun turbo alternativo per {k}; tengo {isin}")
            continue
        nuovo = alt.get("isin")
        ndet = _vont_dettaglio(sessione, nuovo) or {}
        ndata = ndet.get("data") or {}
        nscad = _vont_scadenza(ndet) or (alt.get("maturity") or "")[:10]
        nko = ndata.get("knockOut") or alt.get("knockOut")
        print(f"    nuovo turbo {k}: {nuovo} scadenza {nscad} barriera {nko} (prima {isin})")
        v.update({"isin": nuovo, "barriera": float(nko), "scadenza": nscad, "disponibile": True})
    adesso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for k in scelta:
        scelta[k]["verificato_il"] = oggi.strftime("%Y-%m-%d")
    out = {"aggiornato_il": adesso, "verificato_il": oggi.strftime("%Y-%m-%d"),
           "fonte": "Vontobel Markets (markets.vontobel.com)", "turbo": scelta}
    TURBO_VONT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def calcola_turbo(ieri: pd.Timestamp | None = None):
    """Leva dei turbo a scadenza con l'ultimo prezzo disponibile del sottostante:
    leva = sottostante / (sottostante - barriera). Scrive docs/turbo.json."""
    oggi = pd.Timestamp.today().normalize()
    ieri = oggi - pd.Timedelta(days=1) if ieri is None else ieri
    tickers = sorted({tk for tk, _ in TURBO_REND.values()})
    inizio = (ieri - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    fine = (ieri + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    cl = scarica_yf(tickers, inizio, fine)
    cl = cl[cl.index <= ieri]
    vecchio = {}
    if TURBO.exists():
        try:
            vecchio = json.loads(TURBO.read_text(encoding="utf-8")).get("turbo", {})
        except Exception:
            vecchio = {}
    scelta = leggi_scelta_turbo()
    turbo = {}
    ultimo = None
    for k, (tk, ko0) in TURBO_REND.items():
        v = scelta.get(k, {})
        barriera = float(v.get("barriera") or ko0)
        p = _ultimo_prezzo(cl, tk, ieri)
        data = _data_ultimo_prezzo(cl, tk, ieri)
        if p is None or p <= barriera:
            if k in vecchio:
                turbo[k] = vecchio[k]
                print(f"  turbo {k}: {tk} senza prezzo o sotto la barriera, tengo la leva precedente")
            continue
        turbo[k] = {"sottostante": tk, "prezzo": round(p, 2), "barriera": barriera,
                    "leva": round(p / (p - barriera), 2), "data": data.strftime("%Y-%m-%d"),
                    "isin": v.get("isin"), "nome": v.get("nome"),
                    "scadenza": v.get("scadenza")}
        if ultimo is None or data > ultimo:
            ultimo = data
        print(f"  turbo {k}: {tk} {p:,.2f} / ({p:,.2f} - {barriera:,.0f}) = "
              f"{turbo[k]['leva']:.2f}x al {data:%Y-%m-%d}")
    if not turbo:
        raise RuntimeError("nessun prezzo dei sottostanti dei turbo")
    out = {
        "aggiornato_il": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dati_fino_al": (ultimo or ieri).strftime("%Y-%m-%d"),
        "turbo": turbo,
    }
    TURBO.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def salva_storico(res: dict):
    storico = []
    if STORICO.exists():
        try:
            storico = json.loads(STORICO.read_text(encoding="utf-8"))
        except Exception:
            storico = []
    storico = [x for x in storico if x.get("dati_fino_al") != res["dati_fino_al"]]
    storico.append({k: res[k] for k in ("dati_fino_al", "target_per", "leva",
                                        "quota_trend_pct", "overlay_pct", "posizioni")})
    storico.sort(key=lambda x: x["dati_fino_al"])
    STORICO.write_text(json.dumps(storico[-36:], ensure_ascii=False, indent=2),
                       encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forza", action="store_true", help="ricalcola anche se gia' fatto")
    ap.add_argument("--solo-calcolo", action="store_true", help="non scarica dati")
    args = ap.parse_args()

    L = ultimo_mese_chiuso()
    gia_fatto = False
    if RISULTATI.exists() and not args.forza:
        try:
            vecchio = json.loads(RISULTATI.read_text(encoding="utf-8"))
            if (vecchio.get("dati_fino_al") == L.strftime("%Y-%m-%d") and GRAFICO.exists()
                    and SETTIMANALE.exists()):
                g_vecchio = json.loads(GRAFICO.read_text(encoding="utf-8"))
                if g_vecchio.get("fine", "") >= L.strftime("%Y-%m-%d"):
                    print(f"mese chiuso {L:%Y-%m-%d} gia' aggiornato: ricalcolo solo i grafici "
                          f"con i prezzi piu' recenti")
                    gia_fatto = True
        except Exception:
            pass

    if not args.solo_calcolo and not gia_fatto:
        aggiorna_dati(L)

    try:
        verifica_turbo_vontobel()
    except Exception as e:
        print(f"ATTENZIONE: verifica dei turbo su Vontobel non riuscita ({e}); tengo i turbo attuali")

    res, grafici = calcola_target(L)
    DOCS.mkdir(exist_ok=True)
    RISULTATI.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    salva_storico(res)
    grafico = settimanale = None
    if grafici is not None:
        grafico, settimanale = grafici
        GRAFICO.write_text(json.dumps(grafico, ensure_ascii=False, separators=(",", ":")),
                           encoding="utf-8")
        SETTIMANALE.write_text(json.dumps(settimanale, ensure_ascii=False, separators=(",", ":")),
                               encoding="utf-8")
    try:
        rend = calcola_rendimenti(L)
        print(f"rendimenti: {len(rend['mesi'])} mesi, ultimo giorno {rend['ultimo_giorno']}")
    except Exception as e:
        print(f"ATTENZIONE: rendimenti non aggiornati ({e})")

    errore_turbo = None
    try:
        turbo = calcola_turbo()
        print("turbo: leve al " + turbo["dati_fino_al"] + " (" +
              ", ".join(f"{k} {v['leva']:.2f}x" for k, v in turbo["turbo"].items()) + ")")
    except Exception as e:
        errore_turbo = e
        print(f"ATTENZIONE: leve dei turbo non aggiornate ({e})")

    errore_ant = None
    try:
        anteprima = calcola_anteprima(L)
    except Exception as e:
        anteprima, errore_ant = None, e
    if errore_ant is not None:
        print(f"ATTENZIONE: anteprima non aggiornata ({errore_ant})")
    elif anteprima is None:
        if ANTEPRIMA.exists():
            ANTEPRIMA.unlink()
        print("anteprima del mese successivo: non ancora disponibile "
              "(manca un prezzo del mese in corso)")
    else:
        ANTEPRIMA.write_text(json.dumps(anteprima, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        print(f"\nanteprima {anteprima['target_per']} (stima con prezzi al {anteprima['dati_fino_al']}, "
              f"mese chiuso al {anteprima['mese_chiuso_al']}): leva {anteprima['leva']:.2f}x")
        for p in anteprima["posizioni"]:
            print(f"  {p['voce']:24s} {p['peso_pct']:8.2f}%  {p['euro_100k']:10,.0f}")
    print(f"\ntarget {res['target_per']} (dati al {res['dati_fino_al']}): leva {res['leva']:.2f}x")
    for p in res["posizioni"]:
        print(f"  {p['voce']:24s} {p['peso_pct']:8.2f}%  {p['euro_100k']:10,.0f}")
    if grafico is not None:
        print(f"grafico giornaliero: {len(grafico['punti'])} punti, "
              f"{grafico['inizio']} -> {grafico['fine']} (base 100 al {grafico['base_al']})")
        print(f"settimanale {MESI_SETTIMANALE} mesi: {len(settimanale['punti'])} punti, "
              f"{settimanale['inizio']} -> {settimanale['fine']}")
    scritti = [str(RISULTATI.relative_to(ROOT))]
    if grafico is not None:
        scritti.append("grafico.json, settimanale.json")
    if errore_turbo is None:
        scritti.append("turbo.json")
    if errore_ant is None and anteprima is not None:
        scritti.append("anteprima.json")
    print(f"\nscritti {', '.join(scritti)}")


if __name__ == "__main__":
    main()
