#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prova_value_growth.py
=====================
La stessa prova fatta per oro/argento, applicata al **rapporto value/growth** e alla sua
**media mobile a 12 mesi**: se il rapporto e' SOPRA la media si tiene **value**, se e'
SOTTO si tiene **growth**. Il posto che ruota e' quello delle azioni nel BASE (oggi un
50/50 mercato + value); bond, oro e sleeve trend non cambiano.

Serie degli stili:
  - 1968-2006: fattori French, value = mercato + 0,37 x HML, growth = mercato - 0,37 x HML
    (lo stesso caricamento HML che il progetto usa gia' nella gamba value), convertiti in euro;
  - 2007-2026: ETF reali IWD (value) e IWF (growth), come il resto del portafoglio fa con IWD.
Il rapporto e' concatenato dai rendimenti relativi (non dai livelli dei due tratti, che
sarebbero su scale diverse), quindi non ci sono salti al cambio di fonte.

Il segnale di fine mese t vale per il mese t+1 (nessun look-ahead). Si misura con la solita
struttura: BASE con overlay Bollinger, sleeve a 5 merci al 15%, leva costante, vincolo
PAC 100.000 + 1.000/mese per 60 mesi > 160.000 euro. In coda c'e' la prova con **entrambe**
le rotazioni (value/growth e oro/argento, senza la riduzione dell'oro).

Uso: python prova_value_growth.py
Output: prova_value_growth.csv, prova_value_growth_mensile.csv, prova_value_growth.log
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import overlay_short68 as o
from backtest_regimi_sharpe_reale_tutte import metrics
from prova_cash_leva import dati
from prova_trend import costruisci, tsmom
from prova_trend_leva import mix_leva
from prova_cagr_max import finestre_5y
from prova_pac_5y import TARGET_PAC, valori_pac
from prova_oro_argento import prezzi_metalli, segnale as segnale_metalli
from backtest_regimi_sharpe_reale import ultimo_mese_disponibile

CINQUE = ("rame", "petrolio", "argento", "zucchero", "soia")
Q_TREND = 0.15
QUOTA_HML = 0.37
GRID_LEV = np.round(np.arange(1.0, 6.001, 0.1), 2)
GRID_FINE = np.round(np.arange(1.0, 6.001, 0.01), 2)
MODI = ("blend attuale", "value fisso", "growth fisso", "alterna value/growth")


def stili(dates, fxr, ff):
    """Rendimenti mensili in euro di value e growth: French fino al taglio, ETF IWD/IWF dopo."""
    mkt = (ff["Mkt-RF"] + ff["RF"]).reindex(dates).fillna(0.0).to_numpy()
    hml = ff["HML"].reindex(dates).fillna(0.0).to_numpy()
    v_fr = (1 + mkt + QUOTA_HML * hml) * fxr - 1
    g_fr = (1 + mkt - QUOTA_HML * hml) * fxr - 1

    px = pd.read_csv("cache/etf_reali.csv", index_col=0, parse_dates=True)
    px.index = px.index + pd.offsets.MonthEnd(0)
    px = px.reindex(dates).ffill().bfill()
    v_etf = (px["IWD"] / px["IWD"].shift(1)).to_numpy() * fxr - 1
    g_etf = (px["IWF"] / px["IWF"].shift(1)).to_numpy() * fxr - 1

    etf = np.asarray(dates >= o.TAGLIO)
    v, g = np.where(etf, v_etf, v_fr), np.where(etf, g_etf, g_fr)
    v[0] = g[0] = 0.0
    return v, g


def segnale_stili(v, g):
    """Rapporto value/growth concatenato dai rendimenti relativi e sua media mobile 12m."""
    rel = pd.Series(np.cumprod((1 + v) / (1 + g)))
    ma = rel.rolling(12).mean()
    return rel, ma, (rel > ma).fillna(False)


def variante(modo, cond, Re, Rv, Rgv):
    if modo == "blend attuale":
        return Re
    if modo == "value fisso":
        return Rv
    if modo == "growth fisso":
        return Rgv
    if modo == "alterna value/growth":
        return np.where(cond, Rv, Rgv)
    raise ValueError(modo)


def prepara(dates, rf, Req, Rb, Rmet, Rs, pesi, q):
    """Pesi del BASE filtrati dall'overlay Bollinger (calcolato sul mix a 1,5x + sleeve)."""
    a = pesi[:, 0] * (1 - q)
    b = pesi[:, 1] * (1 - q)
    g = pesi[:, 2] * (1 - q)
    _, r15, _ = o.sim(np.column_stack([a * 1.5, b, g * 1.5]),
                      np.column_stack([Req, Rb, Rmet]), rf)
    e = o.mask_boll(np.r_[1.0, np.cumprod(1 + r15 + q * Rs[1:])])
    return a * e, b * e, g * e


def stat(dates, rf, Req, Rb, Rmet, Rs, a0, b0, g0, q, leva, nd):
    r = mix_leva(dates, rf, Req, Rb, Rmet, a0, b0, g0, Rs, q, leva)
    s = metrics(pd.Series(r, index=nd))
    pac = valori_pac(r)
    return {"CAGR %": s["CAGR %"], "vol %": s["vol %"], "max DD %": s["max DD %"],
            "Sharpe": s["Sharpe"], "peggior 5 anni %": 100 * float(finestre_5y(r).min()),
            "PAC minimo": float(pac.min())}, r


def leva_massima(dates, rf, Req, Rb, Rmet, Rs, a0, b0, g0, nd):
    """Leva costante piu' alta con ogni finestra di 5 anni del PAC sopra 160.000.
    Se nemmeno a leva 1 il vincolo e' rispettato ritorna (nan, statistiche a leva 1)."""
    ok = None
    for lev in GRID_LEV:
        s, _ = stat(dates, rf, Req, Rb, Rmet, Rs, a0, b0, g0, Q_TREND, lev, nd)
        if s["PAC minimo"] > TARGET_PAC:
            ok = (lev, s)          # tutta la griglia: il PAC non e' monotono in leva
    if ok is None:
        s, _ = stat(dates, rf, Req, Rb, Rmet, Rs, a0, b0, g0, Q_TREND, 1.0, nd)
        return np.nan, s
    lo = max(1.0, ok[0] - 0.10)
    for lev in GRID_FINE[(GRID_FINE >= lo - 1e-9) & (GRID_FINE <= ok[0] + 0.05)]:
        s, _ = stat(dates, rf, Req, Rb, Rmet, Rs, a0, b0, g0, Q_TREND, lev, nd)
        if s["PAC minimo"] > TARGET_PAC:
            ok = (lev, s)
    return ok


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

    dates, rf, Re, Rb, Rg, pesi = dati()
    nd = dates[1:]
    fx = o.fx_monthly(dates)
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0

    Rs = tsmom(costruisci(dates, Re, Rb, Rg, fxr, CINQUE))[0].to_numpy()
    _, ff = ultimo_mese_disponibile()
    Rv, Rgv = stili(dates, fxr, ff)
    rel, ma, sop = segnale_stili(Rv, Rgv)
    # il segnale e' calcolato sul close di fine mese t e vale per il mese t+1: senza lo shift
    # si sceglierebbe lo stile del mese t con il close del mese t (look-ahead)
    cond = sop.shift(1).fillna(False).astype(bool).to_numpy()

    # ---------------------------------------------------------------- #
    # 0. Il segnale
    # ---------------------------------------------------------------- #
    print(f"campione {dates[0].date()} -> {dates[-1].date()} ({len(dates)} mesi) | "
          f"sleeve 5 merci q {100 * Q_TREND:.0f}% | PAC minimo richiesto {TARGET_PAC:,.0f}")
    print("\n" + "=" * 100)
    print("0) IL SEGNALE: rapporto value/growth contro la media mobile a 12 mesi")
    print(f"  mesi in value (rapporto sopra la media): {int(sop.sum())} su {len(sop)} "
          f"({100 * sop.mean():.0f}%)")
    cambi = int((np.diff(sop.astype(int)) != 0).sum())
    print(f"  cambi di lato: {cambi} in {len(cond) / 12:.0f} anni "
          f"({cambi / (len(cond) / 12):.1f} per anno)")
    print(f"  correlazione value/growth (rendimenti mensili in euro): "
          f"{np.corrcoef(Rv, Rgv)[0, 1]:.2f}")
    print(f"  vol annualizzata: value {100 * np.nanstd(Rv) * np.sqrt(12):.1f}%, "
          f"growth {100 * np.nanstd(Rgv) * np.sqrt(12):.1f}%")
    # lettura recente concatenata sui soli ETF (l'ultimo anno e' tutto ETF: il segno non cambia)
    pxe = pd.read_csv("cache/etf_reali.csv", index_col=0, parse_dates=True)
    pxe.index = pxe.index + pd.offsets.MonthEnd(0)
    rel_etf = (pxe["IWD"] / pxe["IWF"]).dropna()
    ma_etf = rel_etf.rolling(12).mean()
    ult = pd.DataFrame({"rapporto": rel_etf, "media 12m": ma_etf}).dropna().tail(3)
    ult["sopra la media"] = ult["rapporto"] > ult["media 12m"]
    print("  ultimi mesi disponibili (ETF IWD/IWF):")
    print(ult.round(3).to_string())

    # ---------------------------------------------------------------- #
    # 1. Effetto a leva 1
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print("1) EFFETTO A LEVA 1: gli stili al posto delle azioni del BASE")
    righe, serie1 = [], {}
    for modo in MODI:
        Rm = variante(modo, cond, Re, Rv, Rgv)
        for q in (0.0, Q_TREND):
            a0, b0, g0 = prepara(dates, rf, Rm, Rb, Rg, Rs, pesi, q)
            s, r = stat(dates, rf, Rm, Rb, Rg, Rs, a0, b0, g0, q, 1.0, nd)
            serie1[(modo, q)] = r
            righe.append({"regola": modo, "config": ("BASE" if q == 0 else "5 merci q15"),
                          **{k: v for k, v in s.items() if k != "PAC minimo"}})
    print(pd.DataFrame(righe).round(2).to_string(index=False))

    print("\n  da dove viene la differenza (BASE a leva 1, per periodo):")
    periodi = [("1968-1979", "1968-01-01", "1979-12-31"),
               ("1980-1989", "1980-01-01", "1989-12-31"),
               ("1990-1999", "1990-01-01", "1999-12-31"),
               ("2000-2009", "2000-01-01", "2009-12-31"),
               ("2010-2019", "2010-01-01", "2019-12-31"),
               ("2020-2026", "2020-01-01", "2026-12-31")]
    righe = []
    for lab, a, b in periodi:
        m = (nd >= pd.Timestamp(a)) & (nd <= pd.Timestamp(b))
        bl = metrics(pd.Series(serie1[("blend attuale", 0.0)], index=nd)[m])
        alt = metrics(pd.Series(serie1[("alterna value/growth", 0.0)], index=nd)[m])
        righe.append({"periodo": lab, "blend CAGR %": bl["CAGR %"],
                      "alterna CAGR %": alt["CAGR %"],
                      "differenza pt": alt["CAGR %"] - bl["CAGR %"],
                      "blend DD %": bl["max DD %"], "alterna DD %": alt["max DD %"],
                      "mesi value %": 100 * cond[1:][m].mean()})
    print(pd.DataFrame(righe).round(2).to_string(index=False))

    # ---------------------------------------------------------------- #
    # 2. Leva massima sotto il vincolo PAC
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print("2) LEVA COSTANTE MASSIMA CON OGNI FINESTRA DI 5 ANNI DEL PAC > 160.000")
    righe = []
    for modo in MODI:
        Rm = variante(modo, cond, Re, Rv, Rgv)
        a0, b0, g0 = prepara(dates, rf, Rm, Rb, Rg, Rs, pesi, Q_TREND)
        lev, s = leva_massima(dates, rf, Rm, Rb, Rg, Rs, a0, b0, g0, nd)
        s195, _ = stat(dates, rf, Rm, Rb, Rg, Rs, a0, b0, g0, Q_TREND, 1.95, nd)
        righe.append({"regola": modo, "leva max": lev, **s,
                      "CAGR a 1,95x %": s195["CAGR %"], "DD a 1,95x %": s195["max DD %"],
                      "Sharpe a 1,95x": s195["Sharpe"], "PAC a 1,95x": s195["PAC minimo"]})
    vg = pd.DataFrame(righe)
    print(vg.round(2).to_string(index=False))
    vg.round(4).to_csv("prova_value_growth.csv", index=False)

    print("\n  differenza contro il blend attuale alla stessa leva:")
    base = vg[vg["regola"] == "blend attuale"].iloc[0]
    for _, row in vg.iterrows():
        d = row["CAGR a 1,95x %"] - base["CAGR a 1,95x %"]
        lev_txt = (f"{row['leva max']:.2f}x" if np.isfinite(row["leva max"])
                   else "nessuna (viola gia' a 1x)")
        print(f"  {row['regola']:22s} leva max {lev_txt:22s} "
              f"(CAGR {row['CAGR %']:.2f}%) | a 1,95x: CAGR {row['CAGR a 1,95x %']:.2f}% "
              f"({d:+.2f} pt), DD {row['DD a 1,95x %']:.2f}%, PAC {row['PAC a 1,95x']:,.0f}")

    # ---------------------------------------------------------------- #
    # 3. Entrambe le rotazioni (value/growth + oro/argento)
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print("3) ENTRAMBE LE ROTAZIONI (value/growth e oro/argento, oro non ridotto)")
    oro, arg = prezzi_metalli(dates)
    Rarg = ((1 + arg.pct_change()) * fxr - 1).fillna(0.0).to_numpy()
    _, _, sopm = segnale_metalli(oro, arg)
    condm = sopm.shift(1).fillna(False).astype(bool).to_numpy()
    Rmet = np.where(condm, Rg, Rarg)
    righe = []
    for lab, Req in (("blend attuale", Re),
                     ("alterna value/growth", variante("alterna value/growth", cond, Re, Rv, Rgv))):
        a0, b0, g0 = prepara(dates, rf, Req, Rb, Rmet, Rs, pesi, Q_TREND)
        lev, s = leva_massima(dates, rf, Req, Rb, Rmet, Rs, a0, b0, g0, nd)
        s195, _ = stat(dates, rf, Req, Rb, Rmet, Rs, a0, b0, g0, Q_TREND, 1.95, nd)
        righe.append({"azioni": lab, "metallo": "alterna oro/argento", "leva max": lev, **s,
                      "CAGR a 1,95x %": s195["CAGR %"]})
    cb = pd.DataFrame(righe)
    print(cb.round(2).to_string(index=False))

    # ---------------------------------------------------------------- #
    # 4. Cosa dice la regola oggi
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print("4) COSA DICE LA REGOLA OGGI (ultimo mese disponibile)")
    mese = ult.index[-1]
    sopra = bool(ult["sopra la media"].iloc[-1])
    print(f"  {mese:%m/%Y}: rapporto value/growth {ult['rapporto'].iloc[-1]:.3f} contro media "
          f"12m {ult['media 12m'].iloc[-1]:.3f} -> {'SOPRA' if sopra else 'SOTTO'} la media")
    print(f"  rotazione: {'VALUE' if sopra else 'GROWTH'}")
    print(f"  ultimo mese del campione ({dates[-1]:%m/%Y}): azioni "
          f"{'value' if bool(sop.iloc[-1]) else 'growth'}, metallo "
          f"{'oro' if bool(sopm.iloc[-1]) else 'argento'}")
    stile_oggi = {"blend attuale": "50/50 mercato+value", "value fisso": "100% value",
                  "growth fisso": "100% growth",
                  "alterna value/growth": ("value" if bool(sop.iloc[-1]) else "growth")}
    for modo in MODI:
        Rm = variante(modo, cond, Re, Rv, Rgv)
        a0, b0, g0 = prepara(dates, rf, Rm, Rb, Rg, Rs, pesi, Q_TREND)
        print(f"    {modo:22s} azioni {100 * a0[-1]:5.1f}% del NAV a leva 1, "
              f"stile: {stile_oggi[modo]}")

    # serie mensile per diagnostica
    out = pd.DataFrame({"rapporto": rel.iloc[1:].to_numpy(),
                        "media_12m": ma.iloc[1:].to_numpy(),
                        "value_sopra_media": cond[1:].astype(int),
                        "r_value": Rv[1:], "r_growth": Rgv[1:]}, index=nd)
    for modo in MODI:
        Rm = variante(modo, cond, Re, Rv, Rgv)
        a0, b0, g0 = prepara(dates, rf, Rm, Rb, Rg, Rs, pesi, Q_TREND)
        out[f"r_{modo}"] = mix_leva(dates, rf, Rm, Rb, Rg, a0, b0, g0, Rs, Q_TREND, 1.0)
    out.index.name = "data"
    out.round(6).to_csv("prova_value_growth_mensile.csv")
    print("\nfile scritti: prova_value_growth.csv, prova_value_growth_mensile.csv")


if __name__ == "__main__":
    main()
