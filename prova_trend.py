#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prova_trend.py
==============
Trend following (time series momentum) come sleeve del portafoglio 1968-2026.

Perche' ricostruirlo: gli ETF che replicano i CTA hanno storia corta (DBMF 2019-05,
KMLM 2020-12, FMF 2013-08, WTMF 2011-01, CTA 2022-03), troppo breve per giudicare
un'aggiunta a un portafoglio cinquantennale. Qui il TSMOM si costruisce sulle serie
lunghe del progetto: **azioni (S&P total return in euro), bond 7-10 anni e oro**, cioe'
i tre asset gia' presenti nel portafoglio BASE, per 3 mercati. Regola sul bond: se il
decennale in euro (`bond_eur_sintetico`) supera il 4%, il bond esce dal trend (peso zero)
fino a quando torna sotto. Commodity e altre serie restano disponibili in
`costruisci(..., mercati=...)`; `MERCATI_PRECEDENTI` ricostruisce il sleeve a 10 mercati.

Regole: **segnale multi-orizzonte 1/3/6/12** (media dei segni del rendimento a 1, 3, 6 e
12 mesi, noto a fine mese t-1), posizione per il mese t; sizing inverso alla volatilita'
realizzata a 12 mesi con obiettivo 10% annuo e peso massimo 3x per mercato; costi 5 bp
per lato sul turnover. Il segnale a solo 12 mesi resta calcolato come confronto.
Nessun carry/roll yield (le serie commodity sono spot): il confronto e' conservativo.

Uso: python prova_trend.py
Input:  dati gia' preparati (French, oro, bond, argento, softs, ETF trend)
Output: prova_trend.csv, prova_trend_mensile.csv, prova_trend_portafoglio.csv,
        prova_trend_etf.csv, prova_trend.log
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import overlay_short68 as o
from backtest_regimi_sharpe_reale_tutte import metrics
from prova_cash_leva import dati

VOL_TGT = 0.10       # volatilita' obiettivo del sleeve
CAP_W = 3.0          # peso massimo per mercato
COSTO = 0.0005       # 5 bp per lato
GRID_W = tuple(np.round(np.arange(0.0, 0.41, 0.05), 2))
ORIZZONTI = (1, 3, 6, 12)   # segnale in uso: media dei segni a 1/3/6/12 mesi
SOGLIA_BOND_TREND = 0.04    # sopra il 4% di decennale in euro il bond ESCE dal trend
_CACHE_BOND: dict = {}

# sleeve di default: solo i tre asset gia' nel portafoglio (bond fuori dal trend sopra il 4%).
# In portafoglio_trend.py non si usa questo elenco: li' il sleeve gira su MERCATI_PRECEDENTI
# (10 mercati) perche' con 3 mercati il TSMOM rende 5,81% standalone contro 11,10%.
MERCATI = ("azioni", "bond", "oro")
# sleeve a 10 mercati: quello usato in produzione da portafoglio_trend.py
MERCATI_PRECEDENTI = ("azioni", "bond", "oro", "argento", "cacao", "zucchero", "caffe",
                      "rame", "palladio", "petrolio")


def serie_eur(path, cols, dates, fxr):
    px = pd.read_csv(path, index_col=0, parse_dates=True)
    px.index = px.index + pd.offsets.MonthEnd(0)
    px = px[cols].reindex(dates.union(px.index)).ffill().reindex(dates)
    return {c: (1 + px[c].pct_change()) * fxr - 1 for c in cols}


def costruisci(dates, Re, Rb, Rg, fxr, mercati=MERCATI):
    """Rendimenti mensili in euro dei mercati richiesti (default: le 5 merci dello sleeve)."""
    agg = serie_eur("dati_lunghi/silver_monthly.csv", ["Price"], dates, fxr)
    soft = serie_eur("dati_lunghi/softs_monthly.csv", ["cocoa", "sugar", "coffee"], dates, fxr)
    comm = serie_eur("dati_lunghi/comm_monthly.csv",
                     ["copper", "palladium", "oil", "soybeans"], dates, fxr)
    d = {"azioni": Re, "bond": Rb, "oro": Rg, "argento": agg["Price"],
         "cacao": soft["cocoa"], "zucchero": soft["sugar"], "caffe": soft["coffee"],
         "rame": comm["copper"], "palladio": comm["palladium"], "petrolio": comm["oil"],
         "soia": comm["soybeans"]}
    return pd.DataFrame({k: d[k] for k in mercati}, index=dates)


def fuori_trend_bond(dates, ritardo=True):
    """True nei mesi in cui il bond sta fuori dal trend: decennale in euro sopra la soglia.
    Con ritardo=True il rendimento di fine mese t-1 decide la posizione del mese t
    (nessun look-ahead, e' la forma usata nel backtest). Con ritardo=False si legge
    l'ultimo dato disponibile: serve per decidere il peso del mese successivo."""
    key = (len(dates), dates[0], dates[-1])
    if key not in _CACHE_BOND:
        _, y = o.bond_eur_sintetico(pd.DatetimeIndex(dates))
        _CACHE_BOND[key] = np.asarray(y, dtype=float) > SOGLIA_BOND_TREND
    fuori = pd.Series(_CACHE_BOND[key], index=dates)
    if ritardo:
        fuori = fuori.shift(1)
    return fuori.fillna(False).to_numpy()


def tsmom(R, orizzonti=ORIZZONTI, vol_tgt=VOL_TGT, cap=CAP_W, regola_bond=True):
    """Pesi mensili: segno del momentum (media dei segni sugli orizzonti) / vol realizzata.
    Se il bond e' nel paniere e il decennale in euro supera il 4%, il suo peso va a zero."""
    seg = sum(np.sign((1 + R).rolling(h).apply(np.prod, raw=True) - 1) for h in orizzonti) / len(orizzonti)
    vol = R.rolling(12).std().shift(1) * np.sqrt(12)
    w = seg.shift(1) * np.minimum(cap, (vol_tgt / np.sqrt(R.shape[1])) / vol)
    w = w.fillna(0.0)
    if regola_bond and "bond" in R.columns:
        fuori = fuori_trend_bond(R.index)
        w["bond"] = np.where(fuori, 0.0, w["bond"].to_numpy())
    turn = w.diff().abs().fillna(w.abs())
    r = (w * R.fillna(0.0)).sum(axis=1) - COSTO * turn.sum(axis=1)
    return r, w, turn


def st(r):
    return metrics(pd.Series(r).dropna())


def main():
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

    dates, rf, Re, Rb, Rg, pesi = dati()
    fx = o.fx_monthly(dates)
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0
    R = costruisci(dates, Re, Rb, Rg, fxr)
    az = pd.Series(Re, index=dates)
    base = pd.read_csv("overlay_short68_mensile.csv", index_col=0, parse_dates=True)["rendimento_pct"] / 100.0
    base.index = base.index + pd.offsets.MonthEnd(0)
    base = base.reindex(dates).fillna(0.0)

    print(f"mercati: {list(R.columns)}")
    if "bond" in R.columns:
        fb = fuori_trend_bond(dates)
        print(f"regola bond: fuori dal trend {fb.sum()} mesi su {len(fb)} ({100 * fb.mean():.0f}%), "
              f"soglia {100 * SOGLIA_BOND_TREND:.0f}% di decennale in euro")
    print(f"campione {dates[0].date()} -> {dates[-1].date()} ({len(dates)} mesi); "
          f"vol obiettivo {100 * VOL_TGT:.0f}%, cap {CAP_W:.0f}x per mercato, costi 5 bp")

    # ------------------------------------------------------------------ #
    # 1. Varianti del segnale
    # ------------------------------------------------------------------ #
    varianti = {"TSMOM multi 1/3/6/12": ORIZZONTI, "TSMOM 12m": (12,), "TSMOM 6m": (6,)}
    PROD = "TSMOM multi 1/3/6/12"
    res, serie, pesi_m = {}, {}, {}
    for nome, oriz in varianti.items():
        r, w, turn = tsmom(R, oriz)
        serie[nome], pesi_m[nome] = r, w
        s = st(r)
        res[nome] = {"CAGR %": s["CAGR %"], "vol %": s["vol %"], "Sharpe": s["Sharpe"],
                     "max DD %": s["max DD %"],
                     "corr azioni": r.corr(az), "corr bond": r.corr(pd.Series(Rb, index=dates)),
                     "corr oro": r.corr(pd.Series(Rg, index=dates)), "corr BASE": r.corr(base),
                     "gross medio": float(w.abs().sum(axis=1).mean()),
                     "turnover/anno": float(turn.sum(axis=1).mean() * 12),
                     "mesi positivi %": 100 * float((r.dropna() > 0).mean())}
    # controllo: stesso segnale senza vol targeting
    r_eq = (np.sign((1 + R).rolling(12).apply(np.prod, raw=True) - 1).shift(1) *
            R.fillna(0.0)).sum(axis=1) / R.shape[1]
    s = st(r_eq)
    res["TSMOM 12m equal weight"] = {"CAGR %": s["CAGR %"], "vol %": s["vol %"],
                                     "Sharpe": s["Sharpe"], "max DD %": s["max DD %"],
                                     "corr azioni": r_eq.corr(az),
                                     "corr bond": r_eq.corr(pd.Series(Rb, index=dates)),
                                     "corr oro": r_eq.corr(pd.Series(Rg, index=dates)),
                                     "corr BASE": r_eq.corr(base), "gross medio": 1.0,
                                     "turnover/anno": np.nan, "mesi positivi %": np.nan}
    serie["TSMOM 12m equal weight"] = r_eq
    tab = pd.DataFrame(res).T
    print("\n" + "=" * 100)
    print(f"1) IL TREND FOLLOWING STANDALONE ({R.shape[1]} mercati, 1968-2026, euro)")
    print(f"   in uso: {PROD}")
    print(tab.round(2).to_string())
    tab.round(4).to_csv("prova_trend.csv")

    # ------------------------------------------------------------------ #
    # 2. Da dove viene il rendimento: contributo per mercato
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 100)
    print(f"2) CONTRIBUTO PER MERCATO ({PROD}): peso medio e P&L annualizzato")
    w = pesi_m[PROD]
    righe = []
    for c in R.columns:
        pnl = (w[c] * R[c].fillna(0.0))
        righe.append({"mercato": c, "peso medio (assoluto)": w[c].abs().mean(),
                      "quota long %": 100 * float((w[c] > 0).mean()),
                      "P&L annualizzato %": 1200 * float(pnl.mean()),
                      "vol del P&L %": 100 * float(pnl.std() * np.sqrt(12)),
                      "Sharpe del P&L": float(pnl.mean() / pnl.std() * np.sqrt(12))})
    con = pd.DataFrame(righe).set_index("mercato")
    print(con.round(2).to_string())

    # ------------------------------------------------------------------ #
    # 3. Stabilita' nel tempo
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 100)
    print("3) STABILITA' PER PERIODO")
    periodi = [("1968-1979", "1968-01-01", "1979-12-31"), ("1980-1989", "1980-01-01", "1989-12-31"),
               ("1990-1999", "1990-01-01", "1999-12-31"), ("2000-2009", "2000-01-01", "2009-12-31"),
               ("2010-2019", "2010-01-01", "2019-12-31"), ("2020-2026", "2020-01-01", "2026-12-31")]
    rr, bb = serie[PROD], base
    righe = []
    for lab, a, b in periodi:
        m = (rr.index >= pd.Timestamp(a)) & (rr.index <= pd.Timestamp(b))
        sa, sb = st(rr[m]), st(bb[m])
        righe.append({"periodo": lab, "TSMOM CAGR %": sa["CAGR %"], "TSMOM DD %": sa["max DD %"],
                      "TSMOM Sharpe": sa["Sharpe"], "BASE CAGR %": sb["CAGR %"],
                      "BASE DD %": sb["max DD %"]})
    per = pd.DataFrame(righe)
    print(per.round(2).to_string(index=False))
    ann = pd.DataFrame({PROD: rr, "BASE": bb, "azioni": az}).groupby(
        lambda i: i.year).apply(lambda d: (1 + d).prod() - 1) * 100
    print("\nultimi 10 anni (%):")
    print(ann.tail(10).round(1).to_string())

    # ------------------------------------------------------------------ #
    # 4. Aiuta il portafoglio?
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 100)
    print("4) BASE + TSMOM (quota finanziata vendendo il portafoglio, confronto con T-bill)")
    dd0 = st(bb)["max DD %"]
    righe = []
    for wq in GRID_W:
        m = st((1 - wq) * bb.to_numpy() + wq * rr.to_numpy())
        c = st((1 - wq) * bb.to_numpy() + wq * (rf / 12.0))
        righe.append({"quota trend": f"{100 * wq:.0f}%", "CAGR %": m["CAGR %"],
                      "vol %": m["vol %"], "Sharpe": m["Sharpe"], "max DD %": m["max DD %"],
                      "DD rid. pt": m["max DD %"] - dd0,
                      "DD rid. %": 100 * (dd0 - m["max DD %"]) / abs(dd0),
                      "T-bill CAGR %": c["CAGR %"], "T-bill max DD %": c["max DD %"],
                      "T-bill Sharpe": c["Sharpe"]})
    mix = pd.DataFrame(righe)
    print(mix.round(2).to_string(index=False))
    mix.round(4).to_csv("prova_trend_portafoglio.csv", index=False)
    print(f"\nBASE: CAGR {st(bb)['CAGR %']:.2f}%, DD {dd0:.2f}%, Sharpe {st(bb)['Sharpe']:.2f}")

    # ------------------------------------------------------------------ #
    # 5. Gli ETF veri: storia e validazione del modello ricostruito
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 100)
    print("5) ETF TREND FOLLOWING REALI (storia breve)")
    etf = pd.read_csv("cache/trend_etf.csv", index_col=0, parse_dates=True)
    etf.index = etf.index + pd.offsets.MonthEnd(0)
    righe = []
    for c in etf.columns:
        s = etf[c].dropna()
        if len(s) < 24:
            continue
        r = s.pct_change().dropna()
        st_ = st(r)
        comune = r.index.intersection(rr.dropna().index)
        righe.append({"ETF": c, "dal": s.index[0].strftime("%Y-%m"), "mesi": len(s),
                      "CAGR %": st_["CAGR %"], "vol %": st_["vol %"], "Sharpe": st_["Sharpe"],
                      "max DD %": st_["max DD %"],
                      "corr TSMOM 12m": r.reindex(comune).corr(rr.reindex(comune)),
                      "corr azioni": r.corr(az.reindex(r.index)),
                      "corr BASE": r.corr(base.reindex(r.index))})
    et = pd.DataFrame(righe).set_index("ETF")
    print(et.round(2).to_string())
    et.round(4).to_csv("prova_trend_etf.csv")

    # ------------------------------------------------------------------ #
    # 6. Posizioni attuali
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 100)
    print(f"6) POSIZIONI {PROD} ALL'ULTIMO MESE DISPONIBILE ({dates[-1]:%Y-%m})")
    ult = pd.DataFrame({"mom 12m %": 100 * ((1 + R).rolling(12).apply(np.prod, raw=True) - 1).iloc[-1],
                        "vol 12m %": 100 * (R.rolling(12).std() * np.sqrt(12)).iloc[-1],
                        "peso": w.iloc[-1]})
    print(ult.round(2).to_string())
    print(f"\ngross {100 * w.iloc[-1].abs().sum():.0f}% | netto "
          f"{100 * w.iloc[-1].sum():+.0f}%")

    out = pd.DataFrame({f"r_{k}": v for k, v in serie.items()}, index=dates)
    for c in R.columns:
        out[f"peso_{c}"] = w[c]
    out["r_azioni"] = az
    out.index.name = "data"
    out.round(6).to_csv("prova_trend_mensile.csv")
    print("\nfile scritti: prova_trend.csv, _mensile, _portafoglio, _etf")


if __name__ == "__main__":
    main()
