#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prova_cash_leva.py
==================
T-bill come cuscinetto: quanta cassa tenere per ridurre il drawdown e quindi poter
alzare la leva (tetto calcolato sul DD 35%, come in overlay_short68.py).

Per ogni quota di cassa c (0-40%) si ricostruisce il portafoglio BASE:
  - tutte le attivita' ridotte di (1-c)            -> variante "tutto"
  - solo azioni e oro ridotti di (1-c), bond intatti -> variante "azioni+oro"
La cassa che avanza rende il T-bill; la leva si applica ad azioni e oro (bond a 1x,
come nel portafoglio consolidato). Poi:
  1) leva costante 2,0x: quanto scende il DD con la cassa
  2) leva al tetto: quanta leva permette il DD 35% e quanto rende

Uso: python prova_cash_leva.py
Output: prova_cash_leva.csv, prova_cash_leva_leva2.csv, prova_cash_leva.log

Nota: chiama bench_data() (French factors + bond + oro) come gli script consolidati.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import overlay_short68 as o

GRID = tuple(np.round(np.arange(0.0, 0.41, 0.05), 2))
LEVA_FISSA = 2.0


def dati():
    dates = pd.read_csv("ibrido_serie_sleeve.csv", index_col=0, parse_dates=True).index
    dates, ff, rf = o.carica_french(dates)
    BM = o.bench_data(dates)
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
    Rg = (1 + BM["GOLD"].to_numpy()) * fxr - 1

    b_sint, y_eur = o.bond_eur_sintetico(dates)
    b_em = o.em710_reale(dates).to_numpy()
    i_em = int(np.argmax(b_em != 0))
    Rb = b_em.copy()
    Rb[:i_em] = b_sint[:i_em]
    cash_bond = y_eur.to_numpy() < o.SOGLIA_BOND
    real = o.tasso_reale(dates)
    real_f = real.fillna(real.median()).to_numpy()
    pesi = o.bond_nei_rischi(o.pesi_reattivi(real_f, k_eq=0.07, eq_min=0.35, slope=0.07,
                                             gmax=0.35, gmin=0.05), cash_bond)
    return dates, rf, Re, Rb, Rg, pesi


def pesi_con_cassa(pesi, c, modo):
    a, b, g = pesi[:, 0].copy(), pesi[:, 1].copy(), pesi[:, 2].copy()
    if modo == "tutto":
        a, b, g = a * (1 - c), b * (1 - c), g * (1 - c)
    elif modo == "azioni+oro":
        a, g = a * (1 - c), g * (1 - c)
    else:
        raise ValueError(modo)
    return a, b, g


def valuta(dates, rf, Re, Rb, Rg, pesi, c, modo):
    a, b, g = pesi_con_cassa(pesi, c, modo)
    R3 = np.column_stack([Re, Rb, Rg])
    _, r15, _ = o.sim(np.column_stack([a * 1.5, b, g * 1.5]), R3, rf)
    e0 = o.mask_boll(np.concatenate([[1.0], np.cumprod(1 + r15)]))
    a0, b0, g0 = a * e0, b * e0, g * e0
    zero = np.zeros(len(dates))
    r0, Lb = o.r0_Lb(a0[:-1], b0[:-1], g0[:-1], zero, zero, Re, Rb, Rg, rf, 0.0)
    CAP, mstar, lev = o.leva_regola(r0, Lb, dates[1:])
    nd = dates[1:]

    out = {}
    # 1) leva costante 2,0x
    r2 = r0 + (LEVA_FISSA - 1.0) * Lb
    # 2) leva al tetto
    rl, W = o.simula(a0[:-1], b0[:-1], g0[:-1], zero, zero, Re, Rb, Rg, rf, 0.0, lev)
    for lab, r in (("1x", r0), (f"{LEVA_FISSA:.1f}x", r2), ("tetto", rl)):
        st = o.metrics(pd.Series(r, index=nd))
        out[f"CAGR {lab}"] = st["CAGR %"]
        out[f"DD {lab}"] = st["max DD %"]
        out[f"Sharpe {lab}"] = st["Sharpe"]
    out.update({"cassa %": 100 * c, "modo": modo,
                "tetto leva DD35": CAP, "m* (DD35)": mstar,
                "leva media": float(np.mean(lev)),
                "gross medio %": 100 * float(np.mean(lev * (a0[:-1] + g0[:-1]) + b0[:-1])),
                "cassa implicita %": 100 * float(np.mean(1 - lev * (a0[:-1] + g0[:-1]) - b0[:-1]))})
    return out


def main():
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

    # griglia di leva estesa fino a 4,0x: con molta cassa il tetto DD35 supera 3,0x e
    # leva_regola (che usa il GRID del modulo) altrimenti si blocca sul fallback 1,0x
    o.GRID = np.round(np.arange(1.0, 4.01, 0.1), 2)

    dates, rf, Re, Rb, Rg, pesi = dati()
    print(f"campione {dates[0].date()} -> {dates[-1].date()}  ({len(dates)} mesi)")
    print(f"griglia leva usata: 1,0-{o.GRID[-1]:.1f}x a passi di 0,1 (GRID del modulo esteso)")
    print("pesi medi azioni/bond/oro:", np.round(pesi.mean(axis=0) * 100, 1), "%")

    for modo in ("tutto", "azioni+oro"):
        righe = [valuta(dates, rf, Re, Rb, Rg, pesi, c, modo) for c in GRID]
        df = pd.DataFrame(righe).set_index("cassa %").drop(columns="modo")
        print("\n" + "=" * 110)
        print(f"MODALITA' {modo}: la cassa esce da " +
              ("tutte le attivita'" if modo == "tutto" else "azioni e oro (bond intatti)"))
        print("\nA) leva costante 2,0x - la cassa riduce il DD?")
        print(df[[f"CAGR {LEVA_FISSA:.1f}x", f"DD {LEVA_FISSA:.1f}x", f"Sharpe {LEVA_FISSA:.1f}x"]]
              .round(2).to_string())
        print("\nB) leva al tetto (DD 35%) - quanta leva in piu' e cosa resta")
        print(df[["DD 1x", "tetto leva DD35", "m* (DD35)", "leva media", "gross medio %",
                  "cassa implicita %", "CAGR tetto", "DD tetto", "Sharpe tetto"]]
              .round(2).to_string())
        df.round(4).to_csv(f"prova_cash_leva_{modo.replace('+', '_')}.csv")

        i_best = int(np.argmax(df["Sharpe tetto"].to_numpy()))
        i_cagr = int(np.argmax(df["CAGR tetto"].to_numpy()))
        base = df.iloc[0]
        print(f"\n  base (0% cassa): CAGR {base['CAGR tetto']:.2f}%, DD {base['DD tetto']:.2f}%, "
              f"Sharpe {base['Sharpe tetto']:.2f}, tetto leva {base['tetto leva DD35']:.1f}x")
        print(f"  miglior Sharpe: {df.index[i_best]:.0f}% cassa -> {df['Sharpe tetto'].iloc[i_best]:.2f} "
              f"(CAGR {df['CAGR tetto'].iloc[i_best]:.2f}%, DD {df['DD tetto'].iloc[i_best]:.2f}%, "
              f"leva max {df['tetto leva DD35'].iloc[i_best]:.1f}x)")
        print(f"  miglior CAGR:   {df.index[i_cagr]:.0f}% cassa -> {df['CAGR tetto'].iloc[i_cagr]:.2f}% "
              f"(DD {df['DD tetto'].iloc[i_cagr]:.2f}%, Sharpe {df['Sharpe tetto'].iloc[i_cagr]:.2f}, "
              f"leva max {df['tetto leva DD35'].iloc[i_cagr]:.1f}x)")

    print("\nfile scritti: prova_cash_leva_tutto.csv, prova_cash_leva_azioni_oro.csv")


if __name__ == "__main__":
    main()
