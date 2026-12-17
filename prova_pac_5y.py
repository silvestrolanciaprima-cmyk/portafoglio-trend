#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prova_pac_5y.py
===============
Vincolo in denaro invece che in rendimento: ogni finestra mobile di 5 anni deve chiudere
sopra il capitale versato. Si parte da 100.000 euro e si aggiungono 1.000 euro al mese per
60 mesi (versamento a fine mese): 160.000 versati, quindi serve un valore finale > 160.000.

E' un vincolo leggermente diverso da "rendimento cumulato a 5 anni > 0": i versamenti
comprano anche durante i cali, quindi una finestra con rendimento cumulato negativo ma con
il grosso della perdita nella prima parte puo' comunque chiudere sopra 160.000.

Si cerca la leva costante massima che rispetta il vincolo in ogni finestra, sulle
configurazioni gia' costruite (BASE solo, 5 merci, 8 mercati) con overlay Bollinger.

Uso: python prova_pac_5y.py
Output: prova_pac_5y.csv, prova_pac_5y.log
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

CAPITALE, VERSAMENTO, MESI = 100_000.0, 1_000.0, 60
TARGET_PAC = CAPITALE + VERSAMENTO * MESI          # 160.000
GRID_LEV = np.round(np.arange(1.0, 3.001, 0.05), 2)
GRID_FINE = np.round(np.arange(1.0, 3.001, 0.01), 2)
CINQUE = ("rame", "petrolio", "argento", "zucchero", "soia")
OTTO = ("rame", "petrolio", "argento", "zucchero", "soia", "azioni", "oro", "bond")


def valori_pac(r, capitale=CAPITALE, versamento=VERSAMENTO, mesi=MESI):
    """Valore finale di ogni finestra di `mesi` mesi: capitale iniziale + versamento a fine
    mese. Restituisce una Series allineata alla fine della finestra."""
    r = np.asarray(r, dtype=float)
    P = np.r_[1.0, np.cumprod(1 + r)]                 # P[k] = prodotto dei primi k rendimenti
    inv = 1.0 / P
    B = np.r_[0.0, np.cumsum(inv[1:])]                # B[k] = somma_{i=1..k} 1/P[i]
    t = np.arange(len(r) - mesi + 1)                   # inizio finestra
    fine = t + mesi
    val = P[fine] * (capitale / P[t] + versamento * (B[fine] - B[t]))
    return pd.Series(val, index=fine)


def pac_totale(r, capitale=CAPITALE, versamento=VERSAMENTO):
    """Valore finale di un PAC unico su tutto il campione (capitale + versamento ogni mese)."""
    r = np.asarray(r, dtype=float)
    v = capitale
    for x in r:
        v = v * (1 + x) + versamento
    return v, capitale + versamento * len(r)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    o.GRID = np.round(np.arange(1.0, 6.01, 0.1), 2)

    dates, rf, Re, Rb, Rg, pesi = dati()
    nd = dates[1:]
    fx = o.fx_monthly(dates)
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0
    print(f"campione {dates[0].date()} -> {dates[-1].date()} ({len(nd)} mesi) | finestra: "
          f"{CAPITALE:,.0f} + {VERSAMENTO:,.0f}/mese per {MESI} mesi = {TARGET_PAC:,.0f}")

    prep = {}
    for lab, cols, q in (("BASE", None, 0.0), ("5 merci", CINQUE, 0.15),
                         ("8 mercati", OTTO, 0.15)):
        Rs = (np.zeros(len(dates)) if cols is None
              else tsmom(costruisci(dates, Re, Rb, Rg, fxr, cols))[0].to_numpy())
        a, b, g = pesi[:, 0] * (1 - q), pesi[:, 1] * (1 - q), pesi[:, 2] * (1 - q)
        _, r15, _ = o.sim(np.column_stack([a * 1.5, b, g * 1.5]),
                          np.column_stack([Re, Rb, Rg]), rf)
        e = o.mask_boll(np.r_[1.0, np.cumprod(1 + r15 + q * Rs[1:])])
        prep[lab] = (q, Rs, a * e, b * e, g * e)

    righe = []
    for lab, (q, Rs, a0, b0, g0) in prep.items():
        for lev in GRID_LEV:
            r = mix_leva(dates, rf, Re, Rb, Rg, a0, b0, g0, Rs, q, lev)
            s = metrics(pd.Series(r, index=nd))
            pac = valori_pac(r)
            righe.append({"config": lab, "leva": lev, "CAGR %": s["CAGR %"],
                          "max DD %": s["max DD %"], "Sharpe": s["Sharpe"],
                          "peggior 5y cum %": 100 * float(finestre_5y(r).min()),
                          "PAC minimo": float(pac.min()),
                          "finestre sotto 160k": int((pac < TARGET_PAC).sum())})
    t = pd.DataFrame(righe)

    print("\n=== 1) LEVA MASSIMA CON PAC SEMPRE SOPRA 160.000 ===")
    ok = t[t["PAC minimo"] > TARGET_PAC]
    best = (ok.sort_values("CAGR %", ascending=False).groupby("config", as_index=False).first())
    print(best[["config", "leva", "CAGR %", "max DD %", "Sharpe", "PAC minimo",
                "finestre sotto 160k"]].round(2).to_string(index=False))

    print("\n=== 2) CONFRONTO FRA I DUE VINCOLI (leva massima ammessa) ===")
    for lab in prep:
        a1 = t[(t["config"] == lab) & (t["peggior 5y cum %"] >= 0)]
        a2 = t[(t["config"] == lab) & (t["PAC minimo"] > TARGET_PAC)]
        print(f"  {lab:10s} rendimento 5y >= 0: leva {a1['leva'].max():.2f} "
              f"(CAGR {a1.loc[a1['leva'].idxmax(), 'CAGR %']:.2f}%) | "
              f"PAC > 160k: leva {a2['leva'].max():.2f} "
              f"(CAGR {a2.loc[a2['leva'].idxmax(), 'CAGR %']:.2f}%)")

    print("\n=== 3) DOVE PASSA IL LIMITE (BASE) ===")
    sub = t[t["config"] == "BASE"]
    for _, row in sub[sub["leva"].between(1.6, 2.6)].iterrows():
        if abs(row["leva"] * 20 - round(row["leva"] * 20)) < 1e-9:
            print(f"  leva {row['leva']:.2f}: CAGR {row['CAGR %']:.2f}% | "
                  f"PAC minimo {row['PAC minimo']:,.0f} | "
                  f"finestre sotto 160k {int(row['finestre sotto 160k'])}")

    # rifinitura del vincitore
    top = best.sort_values("CAGR %", ascending=False).iloc[0]
    q, Rs, a0, b0, g0 = prep[top["config"]]
    fine = []
    for lev in GRID_FINE:
        r = mix_leva(dates, rf, Re, Rb, Rg, a0, b0, g0, Rs, q, lev)
        s = metrics(pd.Series(r, index=nd))
        pac = valori_pac(r)
        fine.append({"leva": lev, "CAGR %": s["CAGR %"], "max DD %": s["max DD %"],
                     "Sharpe": s["Sharpe"], "PAC minimo": float(pac.min())})
    tf = pd.DataFrame(fine)
    tf_ok = tf[tf["PAC minimo"] > TARGET_PAC]
    w = tf_ok.iloc[-1]
    print(f"\n=== 4) VINCITORE: {top['config']} a leva {w['leva']:.2f}x ===")
    print(f"CAGR {w['CAGR %']:.2f}% | vol {metrics(pd.Series(mix_leva(dates, rf, Re, Rb, Rg, a0, b0, g0, Rs, q, w['leva']), index=nd))['vol %']:.2f}% "
          f"| max DD {w['max DD %']:.2f}% | Sharpe {w['Sharpe']:.2f}")
    print(f"PAC minimo su tutte le finestre: {w['PAC minimo']:,.0f} (soglia {TARGET_PAC:,.0f})")
    r_w = mix_leva(dates, rf, Re, Rb, Rg, a0, b0, g0, Rs, q, w["leva"])
    pac = valori_pac(r_w)
    pegg = pac.sort_values().head(3)
    print("le 3 finestre peggiori:")
    for idx, v in pegg.items():
        print(f"  {nd[int(idx) - MESI]:%Y-%m} -> {nd[int(idx)]:%Y-%m}: {v:,.0f}")
    vf, versato = pac_totale(r_w)
    print(f"\nPAC su tutto il campione (1968-2026): versati {versato:,.0f} -> "
          f"valore finale {vf:,.0f} ({(vf / versato - 1) * 100:+.0f}% sul versato)")

    t.round(2).to_csv("prova_pac_5y.csv", index=False)
    print("\nfile scritto: prova_pac_5y.csv")


if __name__ == "__main__":
    main()
