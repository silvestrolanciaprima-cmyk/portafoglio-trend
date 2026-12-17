#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prova_trend_leva.py
===================
Con il sleeve trend following dentro il portafoglio, posso alzare la leva restando
sotto il tetto del 35% di drawdown?

Struttura: quota q del NAV al trend following (TSMOM 12m, excess return, gia' vol-target),
resto (1-q) al portafoglio BASE di overlay_short68.py con la solita regola di leva:
  tetto CAP = leva che porta il DD a -35% sullo storico (ex-post, come nel progetto)
  leva mensile = massima leva sotto il cap che tiene il DD realizzato >= -35% x 0,90
Il sleeve non e' finanziato (futures): non entra nel calcolo del prestito, e il suo
rendimento e' un excess return (manca il T-bill sul collaterale: conservativo).

Uso: python prova_trend_leva.py
Output: prova_trend_leva.csv, prova_trend_leva_leva_fissa.csv, prova_trend_leva.log
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import overlay_short68 as o
from backtest_regimi_sharpe_reale_tutte import metrics
from prova_cash_leva import dati
from prova_trend import costruisci, tsmom

GRID_Q = tuple(np.round(np.arange(0.0, 0.41, 0.05), 2))
LEVE_FISSE = (2.0, 2.5, 3.0, 3.5)


def mix_leva(dates, rf, Re, Rb, Rg, a0, b0, g0, Rs, q, leva):
    """Serie con quota q al trend (non levered) e i pesi gia' filtrati a0,b0,g0 con azioni/oro a `leva`."""
    if np.isscalar(leva):
        ll = np.full(len(dates), float(leva))
    else:
        ll = leva if len(leva) == len(dates) else np.r_[leva, leva[-1]]
    W = np.column_stack([a0 * ll, b0, g0 * ll, np.full(len(dates), q)])
    _, r, _ = o.sim(W, np.column_stack([Re, Rb, Rg, Rs]), rf)
    return r


def main():
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    o.GRID = np.round(np.arange(1.0, 6.01, 0.1), 2)

    dates, rf, Re, Rb, Rg, pesi = dati()
    fx = o.fx_monthly(dates)
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0
    R = costruisci(dates, Re, Rb, Rg, fxr)
    r_trend, w_trend, _ = tsmom(R)   # segnale in uso: multi 1/3/6/12
    Rs = r_trend.to_numpy()
    nd = dates[1:]
    print(f"campione {dates[0].date()} -> {dates[-1].date()} ({len(dates)} mesi)")
    print(f"trend: CAGR {metrics(pd.Series(Rs, index=dates).dropna())['CAGR %']:.2f}%, "
          f"Sharpe {metrics(pd.Series(Rs, index=dates).dropna())['Sharpe']:.2f}")

    righe = []
    for q in GRID_Q:
        a, b, g = pesi[:, 0] * (1 - q), pesi[:, 1] * (1 - q), pesi[:, 2] * (1 - q)
        # Bollinger sul mix a 1,5x (come nel progetto), sleeve compreso
        _, r15, _ = o.sim(np.column_stack([a * 1.5, b, g * 1.5]), np.column_stack([Re, Rb, Rg]), rf)
        e0 = o.mask_boll(np.concatenate([[1.0], np.cumprod(1 + r15 + q * Rs[1:])]))
        a0, b0, g0 = a * e0, b * e0, g * e0

        # r0 e Lb coerenti con sim(): la leva moltiplica azioni e oro, non bond e sleeve
        res = 1 - a0[:-1] - b0[:-1] - g0[:-1]
        r0 = (a0[:-1] * Re[1:] + b0[:-1] * Rb[1:] + g0[:-1] * Rg[1:] + res * rf[:-1] / 12.0
              + q * Rs[1:])
        Lb = (a0[:-1] * Re[1:] + g0[:-1] * Rg[1:]
              - (a0[:-1] + g0[:-1]) * (rf[:-1] + o.SPREAD) / 12.0)

        CAP, mstar, lev = o.leva_regola(r0, Lb, nd)
        r_t = mix_leva(dates, rf, Re, Rb, Rg, a0, b0, g0, Rs, q, lev)
        st0 = metrics(pd.Series(r0, index=nd))
        st_ = metrics(pd.Series(r_t, index=nd))
        righe.append({"quota trend %": 100 * q, "DD a leva 1x %": st0["max DD %"],
                      "CAGR a leva 1x %": st0["CAGR %"],
                      "tetto leva (DD35)": CAP, "m*": mstar, "leva media": float(np.mean(lev)),
                      "CAGR %": st_["CAGR %"], "vol %": st_["vol %"],
                      "max DD %": st_["max DD %"], "Sharpe": st_["Sharpe"],
                      "gross medio %": 100 * float(np.mean(
                          lev * (a0[:-1] + g0[:-1]) + b0[:-1] + q))})
    df = pd.DataFrame(righe).set_index("quota trend %")
    print("\n" + "=" * 110)
    print("A) TETTO DI LEVA AL DD 35% CON IL TREND NELLA QUOTA q")
    print(df.round(2).to_string())
    df.round(4).to_csv("prova_trend_leva.csv")

    print("\n" + "=" * 110)
    print("B) LEVA FISSA: il trend permette di stare sotto il 35% con piu' leva?")
    righe = []
    for lev in LEVE_FISSE:
        for q in (0.0, 0.10, 0.20, 0.30):
            a, b, g = pesi[:, 0] * (1 - q), pesi[:, 1] * (1 - q), pesi[:, 2] * (1 - q)
            _, r15, _ = o.sim(np.column_stack([a * 1.5, b, g * 1.5]),
                              np.column_stack([Re, Rb, Rg]), rf)
            e0 = o.mask_boll(np.concatenate([[1.0], np.cumprod(1 + r15 + q * Rs[1:])]))
            r = mix_leva(dates, rf, Re, Rb, Rg, a * e0, b * e0, g * e0, Rs, q, lev)
            s = metrics(pd.Series(r, index=nd))
            righe.append({"leva": lev, "quota trend %": 100 * q, "CAGR %": s["CAGR %"],
                          "vol %": s["vol %"], "max DD %": s["max DD %"], "Sharpe": s["Sharpe"],
                          "sotto 35%?": "si" if s["max DD %"] > -35 else "NO"})
    fis = pd.DataFrame(righe).pivot(index="leva", columns="quota trend %",
                                    values=["CAGR %", "max DD %", "Sharpe"])
    print(fis.round(2).to_string())
    pd.DataFrame(righe).round(4).to_csv("prova_trend_leva_leva_fissa.csv", index=False)

    print("\n" + "=" * 110)
    print("C) SINTESI")
    for q in (0.0, 0.10, 0.15, 0.20, 0.30):
        row = df.loc[100 * q]
        print(f"  trend {100 * q:3.0f}%: tetto {row['tetto leva (DD35)']:.1f}x "
              f"(base 2,2x), leva media {row['leva media']:.2f}x, CAGR {row['CAGR %']:.2f}%, "
              f"DD {row['max DD %']:.2f}%, Sharpe {row['Sharpe']:.2f}")
    base = df.iloc[0]
    best = df["Sharpe"].idxmax()
    print(f"\n  base senza trend: leva max {base['tetto leva (DD35)']:.1f}x, "
          f"CAGR {base['CAGR %']:.2f}%, DD {base['max DD %']:.2f}%, Sharpe {base['Sharpe']:.2f}")
    print(f"  miglior Sharpe a {best:.0f}% di trend: leva max "
          f"{df.loc[best, 'tetto leva (DD35)']:.1f}x, CAGR {df.loc[best, 'CAGR %']:.2f}%, "
          f"DD {df.loc[best, 'max DD %']:.2f}%, Sharpe {df.loc[best, 'Sharpe']:.2f}")
    print("\nfile scritti: prova_trend_leva.csv, prova_trend_leva_leva_fissa.csv")


if __name__ == "__main__":
    main()
