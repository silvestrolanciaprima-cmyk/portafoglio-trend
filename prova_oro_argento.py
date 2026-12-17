#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prova_oro_argento.py
====================
Una regola sul **rapporto oro/argento** (oro USD / argento USD: il rapporto e' identico
in euro, il cambio si semplifica) e la sua **media mobile a 12 mesi**:

  ROTAZIONE: se il rapporto e' SOPRA la media mobile a 12 mesi si tiene **oro**, se e'
  SOTTO si tiene **argento**. Il metallo del BASE diventa una posizione unica scelta dal
  rapporto; il resto del portafoglio non cambia.

La variante "oro ridotto di un quarto" (x0,75 quando il rapporto e' sopra la media) e'
stata provata e tolta: a parita' di leva toglieva 0,2-0,3 pt di CAGR e abbassava il DD di
poco, senza spostare in modo utile il bordo del vincolo PAC.

Il segnale e' calcolato a fine mese t e vale per il mese t+1, come i pesi reattivi del BASE
(nessun look-ahead). Le regole si applicano **solo all'85% del BASE**: dentro il sleeve
trend oro e argento restano due mercati separati con il loro segnale TSMOM, altrimenti la
rotazione si sovrapporrebbe al trend.

Si misura tutto con la stessa struttura dei moduli precedenti: BASE con overlay Bollinger,
sleeve a 5 merci (rame, petrolio, argento, zucchero, soia) al 15%, leva costante, vincolo
PAC 100.000 + 1.000/mese per 60 mesi > 160.000 euro.

Uso: python prova_oro_argento.py
Output: prova_oro_argento.csv, prova_oro_argento_mensile.csv, prova_oro_argento.log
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

CINQUE = ("rame", "petrolio", "argento", "zucchero", "soia")
Q_TREND = 0.15
GRID_LEV = np.round(np.arange(1.0, 3.001, 0.05), 2)
GRID_FINE = np.round(np.arange(1.0, 3.001, 0.01), 2)
MODI = ("oro fisso", "alterna oro/argento")


def prezzi_metalli(dates=None):
    """Oro (LBMA, USD) e argento (USD) di fine mese, allineati a `dates` se richiesto."""
    def carica(path, col=None):
        px = pd.read_csv(path, index_col=0, parse_dates=True)
        s = px[col] if col else px.iloc[:, 0]
        s.index = s.index + pd.offsets.MonthEnd(0)
        if dates is not None:
            s = s.reindex(dates.union(s.index)).ffill().reindex(dates)
        return s
    return (carica("dati_lunghi/gold_lbma_monthly.csv"),
            carica("dati_lunghi/silver_monthly.csv", "Price"))


def segnale(oro, arg):
    """Rapporto, media mobile 12m e condizione 'rapporto sopra la media' (a fine mese t)."""
    rap = oro / arg
    ma = rap.rolling(12).mean()
    return rap, ma, (rap > ma).fillna(False)


def variante(modo, cond, Rg, Rarg, pesi, q):
    """Rendimento del metallo, fattore di peso sull'oro e quota spostata sul bond."""
    zero = np.zeros(len(cond))
    if modo == "oro fisso":
        return Rg, np.ones(len(cond)), zero
    if modo == "alterna oro/argento":
        return np.where(cond, Rg, Rarg), np.ones(len(cond)), zero
    raise ValueError(modo)


def prepara(dates, rf, Re, Rb, Rm, Rs, pesi, q, gfac, extra_bond):
    """Pesi del BASE filtrati dall'overlay Bollinger (calcolato sul mix a 1,5x + sleeve)."""
    a = pesi[:, 0] * (1 - q)
    b = pesi[:, 1] * (1 - q) + extra_bond
    g = pesi[:, 2] * (1 - q) * gfac
    _, r15, _ = o.sim(np.column_stack([a * 1.5, b, g * 1.5]),
                      np.column_stack([Re, Rb, Rm]), rf)
    e = o.mask_boll(np.r_[1.0, np.cumprod(1 + r15 + q * Rs[1:])])
    return a * e, b * e, g * e


def stat(dates, rf, Re, Rb, Rm, Rs, a0, b0, g0, q, leva, nd):
    r = mix_leva(dates, rf, Re, Rb, Rm, a0, b0, g0, Rs, q, leva)
    s = metrics(pd.Series(r, index=nd))
    pac = valori_pac(r)
    return {"CAGR %": s["CAGR %"], "vol %": s["vol %"], "max DD %": s["max DD %"],
            "Sharpe": s["Sharpe"], "peggior 5 anni %": 100 * float(finestre_5y(r).min()),
            "PAC minimo": float(pac.min())}, r


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

    dates, rf, Re, Rb, Rg, pesi = dati()
    nd = dates[1:]
    fx = o.fx_monthly(dates)
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0

    R = costruisci(dates, Re, Rb, Rg, fxr, CINQUE)
    Rs = tsmom(R)[0].to_numpy()
    oro, arg = prezzi_metalli(dates)
    Rarg = ((1 + arg.pct_change()) * fxr - 1).fillna(0.0).to_numpy()
    rap, ma, sop = segnale(oro, arg)
    # il segnale e' calcolato sul close di fine mese t e vale per il mese t+1: senza lo shift
    # si sceglierebbe il metallo del mese t con il close del mese t (look-ahead)
    cond = sop.shift(1).fillna(False).astype(bool).to_numpy()

    # ---------------------------------------------------------------- #
    # 0. Il segnale
    # ---------------------------------------------------------------- #
    print(f"campione {dates[0].date()} -> {dates[-1].date()} ({len(dates)} mesi) | "
          f"sleeve 5 merci q {100 * Q_TREND:.0f}% | PAC minimo richiesto {TARGET_PAC:,.0f}")
    print("\n" + "=" * 100)
    print("0) IL SEGNALE: rapporto oro/argento contro la media mobile a 12 mesi")
    print(f"  mesi con rapporto sopra la media: {int(sop.sum())} su {len(sop)} "
          f"({100 * sop.mean():.0f}%)")
    cambi = int((np.diff(sop.astype(int)) != 0).sum())
    print(f"  cambi di lato: {cambi} in {len(cond) / 12:.0f} anni "
          f"({cambi / (len(cond) / 12):.1f} per anno)")
    print(f"  correlazione oro/argento (rendimenti mensili in euro): "
          f"{np.corrcoef(Rg, Rarg)[0, 1]:.2f}")
    print(f"  vol annualizzata: oro {100 * np.nanstd(Rg) * np.sqrt(12):.1f}%, "
          f"argento {100 * np.nanstd(Rarg) * np.sqrt(12):.1f}%")
    rap_raw, ma_raw, _ = segnale(*prezzi_metalli())
    ult = pd.DataFrame({"rapporto": rap_raw, "media 12m": ma_raw}).dropna().tail(3)
    ult["sopra la media"] = ult["rapporto"] > ult["media 12m"]
    print("  ultimi mesi disponibili:")
    print(ult.round(2).to_string())

    # ---------------------------------------------------------------- #
    # 1. Effetto a leva 1 (BASE e BASE + sleeve)
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print("1) EFFETTO A LEVA 1 (nessuna leva costante): rendimento e rischio")
    righe, serie1 = [], {}
    for modo in MODI:
        Rm, gfac, extra = variante(modo, cond, Rg, Rarg, pesi, Q_TREND)
        for q in (0.0, Q_TREND):
            a0, b0, g0 = prepara(dates, rf, Re, Rb, Rm, Rs, pesi, q, gfac, extra)
            s, r = stat(dates, rf, Re, Rb, Rm, Rs, a0, b0, g0, q, 1.0, nd)
            serie1[(modo, q)] = r
            righe.append({"regola": modo, "config": ("BASE" if q == 0 else "5 merci q15"),
                          **s})
    lev1 = pd.DataFrame(righe)
    print(lev1.drop(columns="PAC minimo").round(2).to_string(index=False))
    print(f"\n  mesi in argento (rotazione): {100 * (~cond).mean():.0f}% | "
          f"in oro: {100 * sop.mean():.0f}%")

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
        fissa = metrics(pd.Series(serie1[("oro fisso", 0.0)], index=nd)[m])
        alt = metrics(pd.Series(serie1[("alterna oro/argento", 0.0)], index=nd)[m])
        righe.append({"periodo": lab, "oro fisso CAGR %": fissa["CAGR %"],
                      "alterna CAGR %": alt["CAGR %"],
                      "differenza pt": alt["CAGR %"] - fissa["CAGR %"],
                      "alterna DD %": alt["max DD %"],
                      "mesi argento %": 100 * (~cond[1:][m]).mean()})
    print(pd.DataFrame(righe).round(2).to_string(index=False))

    # ---------------------------------------------------------------- #
    # 2. Leva massima costante sotto il vincolo PAC (5 merci q15)
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print("2) LEVA COSTANTE MASSIMA CON OGNI FINESTRA DI 5 ANNI DEL PAC > 160.000")
    righe = []
    for modo in MODI:
        Rm, gfac, extra = variante(modo, cond, Rg, Rarg, pesi, Q_TREND)
        a0, b0, g0 = prepara(dates, rf, Re, Rb, Rm, Rs, pesi, Q_TREND, gfac, extra)
        ok = None
        for lev in GRID_LEV:
            s, _ = stat(dates, rf, Re, Rb, Rm, Rs, a0, b0, g0, Q_TREND, lev, nd)
            if s["PAC minimo"] > TARGET_PAC:
                ok = (lev, s)      # tutta la griglia: il PAC non e' monotono in leva
        # rifinitura a passi di 0,01 intorno al bordo
        if ok is not None:
            lo = max(1.0, ok[0] - 0.10)
            for lev in GRID_FINE[(GRID_FINE >= lo - 1e-9) & (GRID_FINE <= ok[0] + 0.05)]:
                s, _ = stat(dates, rf, Re, Rb, Rm, Rs, a0, b0, g0, Q_TREND, lev, nd)
                if s["PAC minimo"] > TARGET_PAC:
                    ok = (lev, s)
        s195, _ = stat(dates, rf, Re, Rb, Rm, Rs, a0, b0, g0, Q_TREND, 1.95, nd)
        righe.append({"regola": modo, "leva max": ok[0], **ok[1],
                      "CAGR a 1,95x %": s195["CAGR %"], "DD a 1,95x %": s195["max DD %"],
                      "Sharpe a 1,95x": s195["Sharpe"],
                      "PAC a 1,95x": s195["PAC minimo"]})
    pac = pd.DataFrame(righe)
    print(pac.round(2).to_string(index=False))
    pac.round(4).to_csv("prova_oro_argento.csv", index=False)

    # ---------------------------------------------------------------- #
    # 3. Confronto diretto con la produzione (oro fisso)
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print("3) DIFFERENZA CONTRO LA PRODUZIONE (oro fisso) ALLA STESSA LEVA")
    base = pac[pac["regola"] == "oro fisso"].iloc[0]
    for _, row in pac.iterrows():
        d = row["CAGR a 1,95x %"] - base["CAGR a 1,95x %"]
        print(f"  {row['regola']:22s} leva max {row['leva max']:.2f}x "
              f"(CAGR {row['CAGR %']:.2f}%) | a 1,95x: CAGR {row['CAGR a 1,95x %']:.2f}% "
              f"({d:+.2f} pt), DD {row['DD a 1,95x %']:.2f}%, PAC {row['PAC a 1,95x']:,.0f}")

    # ---------------------------------------------------------------- #
    # 4. Cosa dice la regola oggi
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print("4) COSA DICE LA REGOLA OGGI (l'oro e l'argento hanno un mese in piu' del backtest)")
    mese = ult.index[-1]
    sopra = bool(ult["sopra la media"].iloc[-1])
    print(f"  {mese:%m/%Y}: rapporto {ult['rapporto'].iloc[-1]:.1f} contro media 12m "
          f"{ult['media 12m'].iloc[-1]:.1f} -> {'SOPRA' if sopra else 'SOTTO'} la media")
    print(f"  rotazione: {'ORO' if sopra else 'ARGENTO'}")
    print(f"  pesi dell'ultimo mese del campione ({dates[-1]:%m/%Y}), validi per il mese dopo:")
    e_last = {}
    for modo in MODI:
        Rm, gfac, extra = variante(modo, cond, Rg, Rarg, pesi, Q_TREND)
        _, _, g0 = prepara(dates, rf, Re, Rb, Rm, Rs, pesi, Q_TREND, gfac, extra)
        e_last[modo] = g0[-1]
        print(f"    {modo:22s} metallo {100 * g0[-1]:5.1f}% del NAV a leva 1")

    # serie mensile per diagnostica (i rendimenti partono dal secondo mese)
    out = pd.DataFrame({"rapporto": rap.iloc[1:].to_numpy(),
                        "media_12m": ma.iloc[1:].to_numpy(),
                        "oro_sopra_media": cond[1:].astype(int),
                        "r_oro": Rg[1:], "r_argento": Rarg[1:]}, index=nd)
    for modo in MODI:
        Rm, gfac, extra = variante(modo, cond, Rg, Rarg, pesi, Q_TREND)
        a0, b0, g0 = prepara(dates, rf, Re, Rb, Rm, Rs, pesi, Q_TREND, gfac, extra)
        out[f"r_{modo}"] = mix_leva(dates, rf, Re, Rb, Rm, a0, b0, g0, Rs, Q_TREND, 1.95)
    out.index.name = "data"
    out.round(6).to_csv("prova_oro_argento_mensile.csv")
    print("\nfile scritti: prova_oro_argento.csv, prova_oro_argento_mensile.csv")


if __name__ == "__main__":
    main()
