#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prova_leva_onesta.py
====================
Controllo sul punto delicato della regola di leva: `leva_regola()` dei moduli consolidati
calcola leva[t] con il drawdown realizzato fino al mese nd[t] compreso, e `simula()` applica
leva[t] proprio al rendimento di nd[t] (in sim W[t] vale per R[t+1]). E' un mese di
look-ahead: la leva del mese reagisce alla perdita dello stesso mese.

Qui si confronta quella versione con la versione onesta (decisione presa con il DD fino a
t-1, quindi applicabile al mese t), mantenendo identico il tetto CAP (calibrato ex-post
sullo storico, come da progetto).

Uso: python prova_leva_onesta.py
Output: prova_leva_onesta.csv, prova_leva_onesta.log
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import overlay_short68 as o
from backtest_regimi_sharpe_reale_tutte import metrics
from prova_cash_leva import dati
from prova_trend import costruisci, tsmom
from prova_trend_leva import mix_leva

GRID_Q = (0.0, 0.10, 0.15, 0.20, 0.30)


def leva_regola_onesta(r0, Lb, nd, cap):
    """Come leva_regola() ma la leva del mese t usa solo il DD fino al mese t-1."""
    grid = o.GRID
    dd_exp = {}
    for m in grid:
        nav = np.cumprod(1 + r0 + (m - 1) * Lb)
        dd_exp[m] = np.minimum.accumulate(nav / np.maximum.accumulate(nav) - 1)
    carry = pd.Series(Lb, index=nd).rolling(o.FINESTRA_CARRY).mean().to_numpy()
    lev = np.ones(len(nd))
    for t in range(1, len(nd)):
        k = t - 1
        if np.isnan(carry[k]) or carry[k] <= 0:
            continue
        ok = [m for m in grid if m <= cap + 1e-9 and dd_exp[m][k] >= -o.TARGET_DD * o.MARGINE]
        lev[t] = max(ok) if ok else 1.0
    return lev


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
    for q in GRID_Q:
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
        CAP, mstar, lev_mod = o.leva_regola(r0, Lb, nd)
        lev_one = leva_regola_onesta(r0, Lb, nd, CAP)
        for lab, lev in (("modulo (1 mese look-ahead)", lev_mod), ("onesta (t-1)", lev_one)):
            r = mix_leva(dates, rf, Re, Rb, Rg, a0, b0, g0, Rs, q, lev)
            s = metrics(pd.Series(r, index=nd))
            righe.append({"quota trend %": 100 * q, "regola": lab, "tetto": CAP,
                          "leva media": float(np.mean(lev)), "CAGR %": s["CAGR %"],
                          "vol %": s["vol %"], "max DD %": s["max DD %"], "Sharpe": s["Sharpe"]})
    df = pd.DataFrame(righe)
    print(df.round(2).to_string(index=False))
    piv = df.pivot(index="quota trend %", columns="regola", values=["CAGR %", "max DD %", "Sharpe"])
    print("\n" + piv.round(2).to_string())
    df.round(4).to_csv("prova_leva_onesta.csv", index=False)
    print("\nfile scritto: prova_leva_onesta.csv")


if __name__ == "__main__":
    main()
