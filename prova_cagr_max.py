#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prova_cagr_max.py
=================
Massimo CAGR sotto il vincolo "nessuna finestra mobile di 5 anni negativa": il drawdown
non e' un vincolo, quindi si cerca sulla LEVA (costante) e sulle configurazioni gia'
costruite (BASE solo, 3 mercati, 5 merci, 8 mercati; con e senza overlay Bollinger).

Per ogni configurazione si prova una griglia di leva costante e si prende la leva piu'
alta che lascia tutte le finestre di 60 mesi con rendimento cumulato >= 0. Il vincolo e'
stringente: la leva che lo soddisfa e' quasi sempre determinata dal decennio 2000-2009,
il peggiore del progetto.

Attenzione: la leva ottima e' stimata sullo stesso storico su cui si misura il vincolo,
quindi e' per costruzione "al bordo" e ottimista.

Uso: python prova_cagr_max.py
Output: prova_cagr_max.csv, prova_cagr_max.log
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import overlay_short68 as o
from backtest_regimi_sharpe_reale_tutte import metrics
from prova_cash_leva import dati
from prova_trend import costruisci, tsmom
from prova_trend_leva import mix_leva

CINQUE = ("rame", "petrolio", "argento", "zucchero", "soia")
OTTO = ("rame", "petrolio", "argento", "zucchero", "soia", "azioni", "oro", "bond")
TRE = ("azioni", "bond", "oro")
FINESTRA = 60
GRID_LEV = np.round(np.arange(1.0, 5.01, 0.1), 2)
GRID_FINE = np.round(np.arange(1.0, 5.001, 0.01), 2)


def finestre_5y(r):
    """Rendimento cumulato di ogni finestra di 60 mesi (serie allineata alla fine)."""
    nav = np.cumprod(1 + np.asarray(r, dtype=float))
    s = pd.Series(nav)
    return (s / s.shift(FINESTRA) - 1).dropna()


def statistiche(r, nd):
    m = metrics(pd.Series(r, index=nd))
    w = finestre_5y(r)
    i = int(np.argmin(w.to_numpy()))
    return {"CAGR %": m["CAGR %"], "vol %": m["vol %"], "max DD %": m["max DD %"],
            "Sharpe": m["Sharpe"],
            "peggior 5 anni %": 100 * float(w.min()),
            "peggior 5 anni annuo %": 100 * ((1 + float(w.min())) ** 0.2 - 1),
            "5 anni negativi (mesi)": int((w < 0).sum())}


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

    dates, rf, Re, Rb, Rg, pesi = dati()
    nd = dates[1:]
    print(f"campione {dates[0].date()} -> {dates[-1].date()} ({len(nd)} mesi) | vincolo: "
          f"nessuna finestra di {FINESTRA} mesi con rendimento < 0")

    fx = o.fx_monthly(dates)
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0
    serie_sleeve = {"nessuno": np.zeros(len(dates))}
    for lab, cols in (("3 mercati", TRE), ("5 merci", CINQUE), ("8 mercati", OTTO)):
        R = costruisci(dates, Re, Rb, Rg, fxr, cols)
        serie_sleeve[lab] = tsmom(R)[0].to_numpy()

    configs = []
    for lab, q in (("nessuno", 0.0), ("3 mercati", 0.15), ("5 merci", 0.15),
                   ("8 mercati", 0.10), ("8 mercati", 0.15), ("8 mercati", 0.20)):
        for overlay in (True, False):
            configs.append((f"{lab} q{100 * q:.0f}%{'' if overlay else ' NO overlay'}",
                            q, lab, overlay))

    righe = []
    for nome, q, lab, overlay in configs:
        Rs = serie_sleeve[lab]
        a, b, g = pesi[:, 0] * (1 - q), pesi[:, 1] * (1 - q), pesi[:, 2] * (1 - q)
        _, r15, _ = o.sim(np.column_stack([a * 1.5, b, g * 1.5]),
                          np.column_stack([Re, Rb, Rg]), rf)
        if overlay:
            e = o.mask_boll(np.r_[1.0, np.cumprod(1 + r15 + q * Rs[1:])])
        else:
            e = np.ones(len(dates))
        a0, b0, g0 = a * e, b * e, g * e
        for lev in GRID_LEV:
            r = mix_leva(dates, rf, Re, Rb, Rg, a0, b0, g0, Rs, q, lev)
            st = statistiche(r, nd)
            righe.append({"configurazione": nome, "leva": lev, **st})
    tab = pd.DataFrame(righe)

    ok = tab[tab["peggior 5 anni %"] >= 0]
    best = (ok.sort_values("CAGR %", ascending=False)
              .groupby("configurazione", as_index=False).first())
    print("\n=== 1) MIGLIOR LEVA COSTANTE CHE RISPETTA IL VINCOLO, PER CONFIGURAZIONE ===")
    show = best.sort_values("CAGR %", ascending=False)
    print(show[["configurazione", "leva", "CAGR %", "vol %", "max DD %", "Sharpe",
                "peggior 5 anni %", "peggior 5 anni annuo %"]].round(2).to_string(index=False))

    print("\n=== 2) IL VINCOLO MANDA: la leva successiva della griglia ===")
    for _, row in show.head(6).iterrows():
        succ = tab[(tab["configurazione"] == row["configurazione"])
                   & (tab["leva"] > row["leva"] + 1e-9)].sort_values("leva").head(1)
        if len(succ):
            s = succ.iloc[0]
            print(f"  {row['configurazione']:26s} leva {row['leva']:.1f} -> "
                  f"{s['leva']:.1f}: peggior 5 anni {s['peggior 5 anni %']:+.2f}%")

    # rifinitura del vincitore con passo 0.01
    top = show.iloc[0]
    nome_top = top["configurazione"]
    q = [c[1] for c in configs if c[0] == nome_top][0]
    lab = [c[2] for c in configs if c[0] == nome_top][0]
    overlay = [c[3] for c in configs if c[0] == nome_top][0]
    Rs = serie_sleeve[lab]
    a, b, g = pesi[:, 0] * (1 - q), pesi[:, 1] * (1 - q), pesi[:, 2] * (1 - q)
    _, r15, _ = o.sim(np.column_stack([a * 1.5, b, g * 1.5]),
                      np.column_stack([Re, Rb, Rg]), rf)
    e = (o.mask_boll(np.r_[1.0, np.cumprod(1 + r15 + q * Rs[1:])]) if overlay
         else np.ones(len(dates)))
    a0, b0, g0 = a * e, b * e, g * e
    fine = []
    for lev in GRID_FINE:
        r = mix_leva(dates, rf, Re, Rb, Rg, a0, b0, g0, Rs, q, lev)
        fine.append({"leva": lev, **statistiche(r, nd)})
    tf = pd.DataFrame(fine)
    tf_ok = tf[tf["peggior 5 anni %"] >= 0]
    w = tf_ok.iloc[-1]
    print(f"\n=== 3) VINCITORE: {nome_top} ===")
    print(f"leva massima ammessa {w['leva']:.2f}x | CAGR {w['CAGR %']:.2f}% | "
          f"vol {w['vol %']:.2f}% | max DD {w['max DD %']:.2f}% | Sharpe {w['Sharpe']:.2f}")
    print(f"peggior finestra di 5 anni {w['peggior 5 anni %']:+.2f}% "
          f"({w['peggior 5 anni annuo %']:+.2f}% annuo) | "
          f"mesi con 5 anni negativi {int(w['5 anni negativi (mesi)'])}")
    r_w = mix_leva(dates, rf, Re, Rb, Rg, a0, b0, g0, Rs, q, w["leva"])
    ww = finestre_5y(r_w)
    print(f"distribuzione delle finestre a 5 anni: minimo {100 * ww.min():+.1f}%, "
          f"5% {100 * ww.quantile(0.05):+.1f}%, mediana {100 * ww.median():+.1f}%, "
          f"massimo {100 * ww.max():+.1f}%")
    peggiori = ww.sort_values().head(5)
    print("le 5 finestre peggiori:")
    for t, v in peggiori.items():
        fine_fin = nd[int(t)]
        inizio = nd[max(0, int(t) - FINESTRA)]
        print(f"  {inizio:%Y-%m} -> {fine_fin:%Y-%m}: {100 * v:+.2f}%")

    tab.round(4).to_csv("prova_cagr_max.csv", index=False)
    print("\nfile scritto: prova_cagr_max.csv")


if __name__ == "__main__":
    main()
