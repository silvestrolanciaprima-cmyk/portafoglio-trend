#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aggiorna.py
===========
Aggiorna i dati all'ultimo mese chiuso, ricalcola i segnali del portafoglio e scrive
docs/risultati.json con il target del mese successivo.

Uso:
  python aggiorna.py              # aggiorna i dati e calcola il target
  python aggiorna.py --forza      # ricalcola anche se il mese chiuso e' gia' fatto
  python aggiorna.py --solo-calcolo  # non scarica nulla, usa i dati presenti

Il mese chiuso e' l'ultimo mese di calendario concluso (il 1 gennaio -> dicembre).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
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


def aggiorna_futures(L: pd.Timestamp, PREC: pd.Timestamp, oggi: pd.Timestamp):
    cache = {}
    for path, col, tk, fmt in FUTURES:
        if tk not in cache:
            d = scarica_yf(tk, (PREC - pd.Timedelta(days=12)).strftime("%Y-%m-%d"),
                           oggi + pd.Timedelta(days=1))
            cache[tk] = d[tk].dropna()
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


def calcola_target(L: pd.Timestamp) -> dict:
    import portafoglio_trend as pt

    dates, rf, Re, Rb, Rg, fxr, y_eur, ff, px = pt.carica_tutto()
    if dates[-1] != L:
        raise RuntimeError(f"i dati arrivano al {dates[-1]:%Y-%m-%d}, atteso {L:%Y-%m-%d}")
    S = pt.segnali_di_produzione(dates, rf, Re, Rb, Rg, fxr, y_eur, ff, px)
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
    if RISULTATI.exists() and not args.forza:
        try:
            vecchio = json.loads(RISULTATI.read_text(encoding="utf-8"))
            if vecchio.get("dati_fino_al") == L.strftime("%Y-%m-%d"):
                print(f"gia' aggiornato al {L:%Y-%m-%d}: target {vecchio.get('target_per')}")
                return
        except Exception:
            pass

    if not args.solo_calcolo:
        aggiorna_dati(L)

    res = calcola_target(L)
    DOCS.mkdir(exist_ok=True)
    RISULTATI.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    salva_storico(res)
    print(f"\ntarget {res['target_per']} (dati al {res['dati_fino_al']}): leva {res['leva']:.2f}x")
    for p in res["posizioni"]:
        print(f"  {p['voce']:24s} {p['peso_pct']:8.2f}%  {p['euro_100k']:10,.0f}")
    print(f"\nscritto {RISULTATI.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
