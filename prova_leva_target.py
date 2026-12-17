#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prova_leva_target.py
====================
Con la regola di leva onesta (decisione a t-1, nessun look-ahead) il tetto calibrato al 35%
produce un DD realizzato superiore: 15% di trend + tetto 2,9x -> DD -37,4%.
Qui si abbassa il *target* con cui si calibra il tetto (35% e' il limite di portafoglio,
non necessariamente il target del tetto) e si cerca la combinazione che resta sotto -34%.

Uso: python prova_leva_target.py
Output: prova_leva_target.csv, prova_leva_target.log
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import overlay_short68 as o
from backtest_regimi_sharpe_reale_tutte import metrics
from prova_cash_leva import dati
from prova_trend import costruisci, tsmom
from prova_leva_onesta import leva_regola_onesta
from prova_trend_leva import mix_leva

TARGETS = (0.35, 0.32, 0.30, 0.28, 0.26)


def cap_target(r0, Lb, nd, target):
    grid = o.GRID
    ddv = np.array([metrics(pd.Series(r0 + (m - 1) * Lb, index=nd))["max DD %"] / 100.0 for m in grid])
    mstar = 1.0
    for k in range(1, len(grid)):
        if ddv[k - 1] > -target >= ddv[k]:
            mstar = grid[k - 1] + (grid[k] - grid[k - 1]) * (
                (-target - ddv[k - 1]) / (ddv[k] - ddv[k - 1]))
            break
    return float(np.floor(mstar * 10) / 10), mstar


def main():
    pd.set_option("display.width", 240)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    o.GRID = np.round(np.arange(1.0, 6.01, 0.1), 2)

    dates, rf, Re, Rb, Rg, pesi = dati()
    fx = o.fx_monthly(dates)
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0
    R = costruisci(dates, Re, Rb, Rg, fxr)
    Rs = tsmom(R)[0].to_numpy()   # segnale in uso: multi 1/3/6/12
    nd = dates[1:]

    righe = []
    for q in (0.10, 0.15, 0.20):
        a, b, g = pesi[:, 0] * (1 - q), pesi[:, 1] * (1 - q), pesi[:, 2] * (1 - q)
        _, r15, _ = o.sim(np.column_stack([a * 1.5, b, g * 1.5]),
                          np.column_stack([Re, Rb, Rg]), rf)
        e0 = o.mask_boll(np.concatenate([[1.0], np.cumprod(1 + r15 + q * Rs[1:])]))
        a0, b0, g0 = a * e0, b * e0, g * e0
        res = 1 - a0[:-1] - b0[:-1] - g0[:-1]
        r0 = (a0[:-1] * Re[1:] + b0[:-1] * Rb[1:] + g0[:-1] * Rg[1:] + res * rf[:-1] / 12.0
              + q * Rs[1:])
        Lb = (a0[:-1] * Re[1:] + g0[:-1] * Rg[1:]
              - (a0[:-1] + g0[:-1]) * (rf[:-1] + o.SPREAD) / 12.0)
        for tgt in TARGETS:
            CAP, mstar = cap_target(r0, Lb, nd, tgt)
            if CAP <= 1.0:
                continue
            lev = leva_regola_onesta(r0, Lb, nd, CAP)
            r = mix_leva(dates, rf, Re, Rb, Rg, a0, b0, g0, Rs, q, lev)
            s = metrics(pd.Series(r, index=nd))
            righe.append({"trend %": 100 * q, "target tetto %": -100 * tgt, "tetto leva": CAP,
                          "leva media": float(np.mean(lev)), "CAGR %": s["CAGR %"],
                          "vol %": s["vol %"], "max DD %": s["max DD %"], "Sharpe": s["Sharpe"],
                          "sotto 35%?": "si" if s["max DD %"] > -35 else "NO"})
    df = pd.DataFrame(righe)
    print(df.round(2).to_string(index=False))
    df.round(4).to_csv("prova_leva_target.csv", index=False)
    print("\nfile scritto: prova_leva_target.csv")


if __name__ == "__main__":
    main()
