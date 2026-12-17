#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prova_combo_sharpe_btc.py
=========================
Tre modifiche alla combo value/growth + oro/argento:

1) **Rotazioni con lo Sharpe, non con la media mobile.** Invece di confrontare il rapporto
   (oro/argento, value/growth) con la sua media mobile a 12 mesi, si confronta lo **Sharpe
   trailing a 12 mesi delle due gambe**: si tiene quella con lo Sharpe piu' alto. Segnale di
   fine mese t, valido per t+1 (nessun look-ahead), come nei moduli precedenti.
2) **Bitcoin come sesto mercato dello sleeve**, dal 2021-01, senza leva (posizione dentro il
   sleeve, che e' gia' unlevered; il peso BTC e' inoltre limitato a 1x). Prima del 2021 lo
   sleeve resta a 5 mercati: la normalizzazione della vol target usa il numero di mercati
   attivi di ogni mese, quindi la storia 1968-2020 non cambia.
3) **Quota sleeve al 20%** (era 15%).

Il resto e' identico: azioni e oro/argento a leva, bond 1x, costo 0,05% per lato, prestito
T-bill + 1, vincolo PAC 100.000 + 1.000/mese per 60 mesi > 160.000, leva massima 2,50x,
drawdown massimo 35%.

Uso: python prova_combo_sharpe_btc.py
Output: prova_combo_sharpe_btc.csv, prova_combo_sharpe_btc_leva.csv,
        prova_combo_sharpe_btc_mensile.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import overlay_short68 as o
from backtest_regimi_sharpe_reale_tutte import metrics
from backtest_regimi_sharpe_reale import ultimo_mese_disponibile
from prova_cash_leva import dati
from prova_trend import costruisci, tsmom, ORIZZONTI, VOL_TGT, CAP_W, COSTO
from prova_trend_leva import mix_leva
from prova_cagr_max import finestre_5y
from prova_pac_5y import TARGET_PAC, valori_pac
from prova_value_growth import stili, segnale_stili
from prova_oro_argento import prezzi_metalli, segnale as segnale_ma
from prova_combo_vg_oa import prepara, leva_scelta, CINQUE

Q_TREND = 0.20
LEV_MAX = 2.50
DD_TARGET = -35.0
INIZIO_BTC = pd.Timestamp("2021-01-31")
GRID = np.round(np.arange(1.0, LEV_MAX + 1e-9, 0.05), 2)
GRID_FINE = np.round(np.arange(1.0, LEV_MAX + 1e-9, 0.01), 2)
FINESTRA_SHARPE = 12


# --------------------------------------------------------------------------- #
# 1) Segnale: Sharpe trailing delle due gambe
# --------------------------------------------------------------------------- #
def segnale_sharpe(a, b, finestra=FINESTRA_SHARPE):
    """True = prima gamba (value / oro) se il suo Sharpe trailing batte quello della seconda.
    Primi mesi senza storia: seconda gamba, come il fillna(False) della regola con la media."""
    sa = pd.Series(a).rolling(finestra).mean() / pd.Series(a).rolling(finestra).std()
    sb = pd.Series(b).rolling(finestra).mean() / pd.Series(b).rolling(finestra).std()
    return (sa > sb).fillna(False).to_numpy(), sa.to_numpy(), sb.to_numpy()


# --------------------------------------------------------------------------- #
# 2) Sleeve a 6 mercati (5 merci + bitcoin dal 2021, senza leva)
# --------------------------------------------------------------------------- #
def costruisci_sei(dates, Re, Rb, Rg, fxr):
    R = costruisci(dates, Re, Rb, Rg, fxr, CINQUE).copy()
    btc = pd.read_csv("cache/bitcoin.csv", index_col=0, parse_dates=True).iloc[:, 0]
    btc.index = btc.index + pd.offsets.MonthEnd(0)
    s = btc.reindex(dates.union(btc.index)).ffill().reindex(dates)
    R["bitcoin"] = ((s / s.shift(1)) * fxr - 1).fillna(0.0).to_numpy()
    attivo = pd.DataFrame(True, index=dates, columns=R.columns)
    attivo["bitcoin"] = dates >= INIZIO_BTC
    return R, attivo


def tsmom_sei(R, attivo):
    """TSMOM multi-orizzonte come prova_trend.tsmom, ma la vol target si divide per la radice
    del numero di mercati ATTIVI in quel mese (5 prima del 2021, 6 dopo). Bitcoin senza leva."""
    seg = (sum(np.sign((1 + R).rolling(h).apply(np.prod, raw=True) - 1)
               for h in ORIZZONTI) / len(ORIZZONTI))
    vol = R.rolling(12).std().shift(1) * np.sqrt(12)
    n = attivo.sum(axis=1).to_numpy()[:, None]
    w = seg.shift(1) * np.minimum(CAP_W, (VOL_TGT / np.sqrt(n)) / vol)
    w = w.fillna(0.0).where(attivo, 0.0)
    w["bitcoin"] = w["bitcoin"].clip(-1.0, 1.0)      # senza leva
    turn = w.diff().abs().fillna(w.abs())
    r = (w * R.fillna(0.0)).sum(axis=1) - COSTO * turn.sum(axis=1)
    return r, w, turn


# --------------------------------------------------------------------------- #
# 3) Valutazione
# --------------------------------------------------------------------------- #
def valuta(dates, rf, Req, Rb, Rmet, Rs, a0, b0, g0, nd, q, leva, m=None):
    r = mix_leva(dates, rf, Req, Rb, Rmet, a0, b0, g0, Rs, q, leva)
    idx = nd if m is None else nd[m]
    rr = r if m is None else r[m]
    s = metrics(pd.Series(rr, index=idx))
    pac = valori_pac(rr)
    return {"CAGR %": s["CAGR %"], "vol %": s["vol %"], "max DD %": s["max DD %"],
            "Sharpe": s["Sharpe"], "peggior 5 anni %": 100 * float(finestre_5y(rr).min()),
            "PAC minimo": float(pac.min())}, r


def griglia(dates, rf, Req, Rb, Rmet, Rs, a0, b0, g0, nd, q, grid=GRID):
    righe = []
    for lev in grid:
        s, _ = valuta(dates, rf, Req, Rb, Rmet, Rs, a0, b0, g0, nd, q, lev)
        righe.append({"leva": lev, **s})
    t = pd.DataFrame(righe)
    t["PAC ok"] = t["PAC minimo"] > TARGET_PAC
    t["DD ok"] = t["max DD %"] >= DD_TARGET
    t["tutto ok"] = t["PAC ok"] & t["DD ok"]
    return t


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

    dates, rf, Re, Rb, Rg, pesi = dati()
    nd = dates[1:]
    fx = o.fx_monthly(dates)
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0

    # --- gambe e segnali ---
    _, ff = ultimo_mese_disponibile()
    Rv, Rgv = stili(dates, fxr, ff)
    oro, arg = prezzi_metalli(dates)
    Rarg = ((1 + arg.pct_change()) * fxr - 1).fillna(0.0).to_numpy()

    condv_sh, sv, sgv = segnale_sharpe(Rv, Rgv)
    condm_sh, so, sa = segnale_sharpe(Rg, Rarg)
    _, _, condv_ma = segnale_stili(Rv, Rgv)
    _, _, condm_ma = segnale_ma(oro, arg)
    condv_ma, condm_ma = condv_ma.to_numpy(), condm_ma.to_numpy()

    Rv_g = np.where(condv_sh, Rv, Rgv)
    Rmet = np.where(condm_sh, Rg, Rarg)

    # --- sleeve a 6 mercati ---
    R6, attivo = costruisci_sei(dates, Re, Rb, Rg, fxr)
    Rs6, w6, turn6 = tsmom_sei(R6, attivo)
    Rs5 = tsmom(costruisci(dates, Re, Rb, Rg, fxr, CINQUE))[0].to_numpy()

    print(f"campione {dates[0].date()} -> {dates[-1].date()} ({len(dates)} mesi) | "
          f"sleeve {len(R6.columns)} mercati, quota {100*Q_TREND:.0f}% | BTC dal "
          f"{INIZIO_BTC:%Y-%m} senza leva | leva max {LEV_MAX:.2f}x, DD target {DD_TARGET:.0f}%")

    # ---------------------------------------------------------------- #
    # 0. Il segnale a Sharpe
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print("0) ROTAZIONI CON LO SHARPE (12 mesi) INVECE DELLA MEDIA MOBILE")
    for lab, c, cma, prima in (("value/growth", condv_sh, condv_ma, "value"),
                               ("oro/argento", condm_sh, condm_ma, "oro")):
        cambi = int((np.diff(c.astype(int)) != 0).sum())
        print(f"  {lab:13s} in {prima:6s} {100*c.mean():5.0f}% dei mesi | cambi "
              f"{cambi:3d} ({cambi/(len(c)/12):.1f}/anno) | accordo con la media mobile "
              f"{100*(c == cma).mean():.0f}%")

    # ---------------------------------------------------------------- #
    # 1. Le configurazioni a leva 1
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print("1) A LEVA 1: cosa aggiunge ogni modifica (sleeve a 5 o 6 mercati, quota 15 o 20%)")
    configs = {
        "produzione (MA, 5 merci, q15)": (Re, Rg, Rs5, 0.15),
        "MA, 6 merci, q20": (Re, Rg, Rs6.to_numpy(), Q_TREND),
        "Sharpe, 5 merci, q15": (Rv_g, Rmet, Rs5, 0.15),
        "Sharpe, 6 merci, q20 (nuova)": (Rv_g, Rmet, Rs6.to_numpy(), Q_TREND),
    }
    righe = []
    for lab, (Req, Rme, Rs, q) in configs.items():
        a0, b0, g0 = prepara(dates, rf, Req, Rb, Rme, Rs, pesi, q)
        s, _ = valuta(dates, rf, Req, Rb, Rme, Rs, a0, b0, g0, nd, q, 1.0)
        righe.append({"configurazione": lab, **{k: v for k, v in s.items()
                                               if k != "PAC minimo"}})
    l1 = pd.DataFrame(righe)
    print(l1.round(2).to_string(index=False))

    # ---------------------------------------------------------------- #
    # 2. Leva massima sotto PAC e DD 35%
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print("2) LEVA MASSIMA SOTTO I TRE VINCOLI (leva <= 2,50x, DD >= -35%, PAC > 160.000)")
    righe = []
    for lab, (Req, Rme, Rs, q) in configs.items():
        a0, b0, g0 = prepara(dates, rf, Req, Rb, Rme, Rs, pesi, q)
        t = griglia(dates, rf, Req, Rb, Rme, Rs, a0, b0, g0, nd, q)
        lev, nota = leva_scelta(t)
        row = {"configurazione": lab, "leva max": lev, "vincolo": nota}
        if np.isfinite(lev):
            s = t[t["leva"] == lev].iloc[0]
            row.update({k: s[k] for k in ("CAGR %", "vol %", "Sharpe", "max DD %",
                                          "peggior 5 anni %", "PAC minimo")})
        righe.append(row)
        if lab.startswith("Sharpe, 6"):
            t_new, lev_new = t, lev
    sint = pd.DataFrame(righe)
    print(sint.round(2).to_string(index=False))
    sint.round(4).to_csv("prova_combo_sharpe_btc.csv", index=False)

    print(f"\n  griglia della nuova configurazione, leva {lev_new:.2f}x = massima ammessa")
    vis = t_new[t_new["leva"].isin(np.round(np.arange(1.0, LEV_MAX + 1e-9, 0.10), 2))]
    print(vis[["leva", "CAGR %", "vol %", "Sharpe", "max DD %", "PAC minimo",
               "PAC ok", "DD ok"]].round(2).to_string(index=False))
    t_new.round(4).to_csv("prova_combo_sharpe_btc_leva.csv", index=False)

    # ---------------------------------------------------------------- #
    # 3. La nuova configurazione alla leva scelta
    # ---------------------------------------------------------------- #
    a0n, b0n, g0n = prepara(dates, rf, Rv_g, Rb, Rmet, Rs6.to_numpy(), pesi, Q_TREND)
    _, r_new = valuta(dates, rf, Rv_g, Rb, Rmet, Rs6.to_numpy(), a0n, b0n, g0n, nd,
                      Q_TREND, lev_new)
    a0b, b0b, g0b = prepara(dates, rf, Re, Rb, Rg, Rs5, pesi, 0.15)
    _, r_old = valuta(dates, rf, Re, Rb, Rg, Rs5, a0b, b0b, g0b, nd, 0.15, lev_new)
    serie = {"nuova": r_new, "produzione stessa leva": r_old}

    print("\n" + "=" * 100)
    print(f"3) DECENNI: nuova a {lev_new:.2f}x contro produzione alla stessa leva")
    periodi = [("1968-1979", "1968-01-01", "1979-12-31"),
               ("1980-1989", "1980-01-01", "1989-12-31"),
               ("1990-1999", "1990-01-01", "1999-12-31"),
               ("2000-2009", "2000-01-01", "2009-12-31"),
               ("2010-2019", "2010-01-01", "2019-12-31"),
               ("2020-2026", "2020-01-01", "2026-12-31")]
    righe = []
    for lab, a, b in periodi:
        m = (nd >= pd.Timestamp(a)) & (nd <= pd.Timestamp(b))
        s1 = metrics(pd.Series(serie["nuova"][m], index=nd[m]))
        s0 = metrics(pd.Series(serie["produzione stessa leva"][m], index=nd[m]))
        righe.append({"periodo": lab, "produzione CAGR %": s0["CAGR %"],
                      "nuova CAGR %": s1["CAGR %"],
                      "differenza pt": s1["CAGR %"] - s0["CAGR %"],
                      "nuova DD %": s1["max DD %"]})
    print(pd.DataFrame(righe).round(2).to_string(index=False))

    pac = valori_pac(r_new)
    print(f"\n  finestre PAC peggiori della nuova ({lev_new:.2f}x):")
    for idx, v in pac.sort_values().head(3).items():
        print(f"    {nd[int(idx)-60]:%Y-%m} -> {nd[int(idx)]:%Y-%m}: {v:,.0f}")

    # ---------------------------------------------------------------- #
    # 4. Il contributo di bitcoin
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print("4) BITCOIN NELLO SLEEVE (2021-2026)")
    m_b = dates >= INIZIO_BTC
    wb = w6["bitcoin"]
    pnl_b = (wb * R6["bitcoin"]).to_numpy()
    wb_a = wb[attivo["bitcoin"]]
    print(f"  mesi in cui bitcoin e' nel paniere: {int(m_b.sum())} | long "
          f"{int((wb_a > 0).sum())}, flat {int((wb_a == 0).sum())}, short "
          f"{int((wb_a < 0).sum())}")
    print(f"  peso medio dentro lo sleeve: long {100*wb[wb > 0].mean():.1f}%, "
          f"vol 12m media {100*(R6['bitcoin'][m_b].rolling(12).std()*np.sqrt(12)).mean():.0f}%")
    print(f"  peso medio sul NAV: {100*Q_TREND*wb[m_b].abs().mean():.1f}% "
          f"(la quota 20% moltiplica il peso interno)")
    print(f"  P&L annualizzato sul NAV, 2021-2026: "
          f"{100*Q_TREND*12*pnl_b[m_b].mean():+.2f}%")
    print(f"  rendimento di bitcoin in euro: 2021-2026 "
          f"{100*((1+R6['bitcoin'][m_b]).prod()**(12/m_b.sum())-1):+.1f}% annuo")
    for lab, rs in (("sleeve 5 merci", Rs5), ("sleeve 6 merci", Rs6.to_numpy())):
        x = np.asarray(rs)[1:][m_b[1:]]
        eq = np.cumprod(1 + x)
        print(f"  {lab} 2021-2026: CAGR {100*(eq[-1]**(12/len(x))-1):+.2f}%, "
              f"vol {100*x.std()*np.sqrt(12):.1f}%, DD "
              f"{100*(eq/np.maximum.accumulate(eq)-1).min():.1f}%")

    # ---------------------------------------------------------------- #
    # 5. Il segnale oggi
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 100)
    print(f"5) SEGNALE ALL'ULTIMO MESE ({dates[-1]:%Y-%m}), valido per il mese dopo")
    print(f"  azioni: {'value' if condv_sh[-1] else 'growth'} "
          f"(Sharpe 12m value {sv[-1]:+.3f} vs growth {sgv[-1]:+.3f})")
    print(f"  metallo: {'oro' if condm_sh[-1] else 'argento'} "
          f"(Sharpe 12m oro {so[-1]:+.3f} vs argento {sa[-1]:+.3f})")
    seg_n = (sum(np.sign((1 + R6).rolling(h).apply(np.prod, raw=True) - 1)
                 for h in ORIZZONTI) / len(ORIZZONTI)).iloc[-1]
    vol_n = (R6.rolling(12).std() * np.sqrt(12)).iloc[-1]
    n_att = int(attivo.iloc[-1].sum())
    w_next = seg_n * np.minimum(CAP_W, (VOL_TGT / np.sqrt(n_att)) / vol_n)
    w_next = w_next.where(attivo.iloc[-1], 0.0).clip(-1.0, 1.0)
    print("  pesi sleeve in vigore per il mese successivo:")
    for k, v in w_next.items():
        print(f"    {k:10s} {100*v:+6.1f}%")
    print(f"  pesi a leva 1: azioni {100*a0n[-1]:.1f}%, bond {100*b0n[-1]:.1f}%, "
          f"metallo {100*g0n[-1]:.1f}%, sleeve {100*Q_TREND:.0f}%")

    out = pd.DataFrame({"r_nuova": r_new, "r_prod_stessa_leva": r_old,
                        "value_sharpe": condv_sh[1:].astype(int),
                        "oro_sharpe": condm_sh[1:].astype(int),
                        "peso_btc_sleeve": w6["bitcoin"].to_numpy()[1:]}, index=nd)
    out.index.name = "data"
    out.round(6).to_csv("prova_combo_sharpe_btc_mensile.csv")
    print("\nfile scritti: prova_combo_sharpe_btc.csv, _leva.csv, _mensile.csv")


if __name__ == "__main__":
    main()
