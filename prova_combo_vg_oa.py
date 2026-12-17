#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prova_combo_vg_oa.py
====================
Le due rotazioni insieme, con un tetto di leva esplicito (2,5x) e un tetto di drawdown
(35%), sullo stesso impianto dei moduli precedenti:

  - azioni: **alterna value/growth** (rapporto value/growth contro la media mobile 12m);
  - metallo: **alterna oro/argento** (rapporto oro/argento contro la media mobile 12m);
  - sleeve trend a 5 merci (rame, petrolio, argento, zucchero, soia) al 15%;
  - bond 1x, azioni e oro/argento a leva, costo 0,05% per lato, prestito T-bill + 1;
  - tutte le regole agiscono solo sull'85% del BASE; dentro il sleeve oro e argento restano
    due mercati separati con il loro TSMOM.

Il segnale di fine mese t vale per il mese t+1 (nessun look-ahead). Nessuna riduzione
dell'esposizione dell'oro (variante gia' scartata).

Due vincoli, riportati separatamente e poi insieme:
  1) leva costante <= 2,50x  (tetto richiesto);
  2) max drawdown <= 35%     (target di rischio);
  3) vincolo PAC: ogni finestra di 5 anni di 100.000 + 1.000/mese deve chiudere > 160.000.
Si cerca la leva massima che rispetta tutti e tre, e si mostra quale dei tre morde.

In coda la prova con **ETF veri**: dal 2007-01 (dove il portafoglio gia' usa IWD/SPY reali)
oro e argento passano da spot a GLD e SLV reali, e si ricalibra la leva solo su quell'era.

Uso: python prova_combo_vg_oa.py
Output: prova_combo_vg_oa.csv, prova_combo_vg_oa_leva.csv, prova_combo_vg_oa_etf.csv,
        prova_combo_vg_oa_mensile.csv, prova_combo_vg_oa.log
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import overlay_short68 as o
from backtest_regimi_sharpe_reale_tutte import metrics
from prova_cash_leva import dati
from prova_trend import costruisci, tsmom
from prova_trend_leva import mix_leva
from prova_cagr_max import finestre_5y
from prova_pac_5y import TARGET_PAC, valori_pac, MESI
from prova_oro_argento import prezzi_metalli, segnale as segnale_metalli
from prova_value_growth import stili, segnale_stili
from backtest_regimi_sharpe_reale import ultimo_mese_disponibile

CINQUE = ("rame", "petrolio", "argento", "zucchero", "soia")
Q_TREND = 0.15
LEV_MAX = 2.50
DD_TARGET = -35.0                      # in percentuale, come "max DD %" di metrics
GRID = np.round(np.arange(1.0, LEV_MAX + 1e-9, 0.05), 2)
GRID_FINE = np.round(np.arange(1.0, LEV_MAX + 1e-9, 0.01), 2)

CONFIG = ("blend + oro fisso (produzione)",
          "alterna V/G + oro fisso",
          "blend + alterna O/A",
          "alterna V/G + alterna O/A (combo)")


# --------------------------------------------------------------------------- #
# Prezzi degli ETF dei metalli (GLD, SLV): cache locale, altrimenti download
# --------------------------------------------------------------------------- #
def etf_metalli():
    """Chiusure mensili di GLD e SLV. Ritorna None se non disponibili."""
    path = "cache/etf_metalli.csv"
    if os.path.exists(path):
        px = pd.read_csv(path, index_col=0, parse_dates=True)
        if {"GLD", "SLV"}.issubset(px.columns) and px["SLV"].notna().sum() > 12:
            px.index = px.index + pd.offsets.MonthEnd(0)
            return px
    try:
        import yfinance as yf
        px = yf.download(["GLD", "SLV"], start="2004-01-01", auto_adjust=True,
                         progress=False)["Close"]
        px = px.resample("ME").last().dropna(how="all")
        px.index = px.index + pd.offsets.MonthEnd(0)
        if {"GLD", "SLV"}.issubset(px.columns) and px["SLV"].notna().sum() > 12:
            px.to_csv(path)
            return px
        print("  [ETF metalli] serie troppo corte, uso lo spot")
    except Exception as e:                                  # rete assente, ecc.
        print(f"  [ETF metalli] download non disponibile ({type(e).__name__}): uso lo spot")
    return None


def rendimento_etf(px, col, dates, fxr):
    """Rendimento mensile in euro di un ETF (prezzi in USD) allineato a `dates`."""
    s = px[col].reindex(dates.union(px.index)).ffill().reindex(dates)
    r = ((s / s.shift(1)).to_numpy() * fxr - 1)
    r[0] = 0.0
    return r


# --------------------------------------------------------------------------- #
# Pipeline (identica a prova_value_growth / prova_oro_argento)
# --------------------------------------------------------------------------- #
def prepara(dates, rf, Req, Rb, Rmet, Rs, pesi, q):
    """Pesi del BASE filtrati dall'overlay Bollinger (calcolato sul mix 1,5x + sleeve)."""
    a = pesi[:, 0] * (1 - q)
    b = pesi[:, 1] * (1 - q)
    g = pesi[:, 2] * (1 - q)
    _, r15, _ = o.sim(np.column_stack([a * 1.5, b, g * 1.5]),
                      np.column_stack([Req, Rb, Rmet]), rf)
    e = o.mask_boll(np.r_[1.0, np.cumprod(1 + r15 + q * Rs[1:])])
    return a * e, b * e, g * e


def stat(dates, rf, Req, Rb, Rmet, Rs, a0, b0, g0, leva, nd, m=None):
    """Statistiche a leva costante, eventualmente su un sottocampione (mask m)."""
    r = mix_leva(dates, rf, Req, Rb, Rmet, a0, b0, g0, Rs, Q_TREND, leva)
    idx = nd if m is None else nd[m]
    rr = r if m is None else r[m]
    s = metrics(pd.Series(rr, index=idx))
    pac = valori_pac(rr)
    return {"CAGR %": s["CAGR %"], "vol %": s["vol %"], "max DD %": s["max DD %"],
            "Sharpe": s["Sharpe"], "peggior 5 anni %": 100 * float(finestre_5y(rr).min()),
            "PAC minimo": float(pac.min())}, r


def tabella_leva(dates, rf, Req, Rb, Rmet, Rs, a0, b0, g0, nd, m=None, grid=GRID):
    """CAGR/rischio per ogni leva + le due condizioni (PAC e DD) e la loro combinazione."""
    righe = []
    for lev in grid:
        s, _ = stat(dates, rf, Req, Rb, Rmet, Rs, a0, b0, g0, lev, nd, m)
        righe.append({"leva": lev, **s})
    t = pd.DataFrame(righe)
    t["PAC ok"] = t["PAC minimo"] > TARGET_PAC
    t["DD ok"] = t["max DD %"] >= DD_TARGET
    t["tutto ok"] = t["PAC ok"] & t["DD ok"]
    return t


def leva_scelta(t):
    """Leva massima che rispetta tutti i vincoli; se nessuna, la massima con il PAC."""
    ok = t[t["tutto ok"]]
    if len(ok):
        i = ok["leva"].idxmax()
        return float(t.loc[i, "leva"]), "tutti i vincoli"
    ok = t[t["PAC ok"]]
    if len(ok):
        i = ok["leva"].idxmax()
        return float(t.loc[i, "leva"]), "solo PAC (il DD morde prima)"
    return np.nan, "nessuna leva ammessa"


def periodi_tabella(nd, serie, condv, condm, mask=None):
    periodi = [("1968-1979", "1968-01-01", "1979-12-31"),
               ("1980-1989", "1980-01-01", "1989-12-31"),
               ("1990-1999", "1990-01-01", "1999-12-31"),
               ("2000-2009", "2000-01-01", "2009-12-31"),
               ("2010-2019", "2010-01-01", "2019-12-31"),
               ("2020-2026", "2020-01-01", "2026-12-31")]
    righe = []
    for lab, a, b in periodi:
        m = (nd >= pd.Timestamp(a)) & (nd <= pd.Timestamp(b))
        if mask is not None:
            m &= mask
        if m.sum() < 12:
            continue
        r_combo = metrics(pd.Series(serie["combo"][m], index=nd[m]))
        r_prod = metrics(pd.Series(serie["prod"][m], index=nd[m]))
        righe.append({"periodo": lab, "produzione CAGR %": r_prod["CAGR %"],
                      "combo CAGR %": r_combo["CAGR %"],
                      "differenza pt": r_combo["CAGR %"] - r_prod["CAGR %"],
                      "produzione DD %": r_prod["max DD %"], "combo DD %": r_combo["max DD %"],
                      "mesi value %": 100 * condv[m].mean(),
                      "mesi oro %": 100 * condm[m].mean()})
    return pd.DataFrame(righe)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

    dates, rf, Re, Rb, Rg, pesi = dati()
    nd = dates[1:]
    fx = o.fx_monthly(dates)
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0

    Rs = tsmom(costruisci(dates, Re, Rb, Rg, fxr, CINQUE))[0].to_numpy()
    _, ff = ultimo_mese_disponibile()
    Rv, Rgv = stili(dates, fxr, ff)
    rel, ma_rel, sopv = segnale_stili(Rv, Rgv)
    # il segnale e' calcolato sul close di fine mese t e vale per il mese t+1: senza lo shift
    # si sceglierebbe stile e metallo del mese t con il close del mese t (look-ahead)
    condv = sopv.shift(1).fillna(False).astype(bool).to_numpy()

    oro, arg = prezzi_metalli(dates)
    Rarg = ((1 + arg.pct_change()) * fxr - 1).fillna(0.0).to_numpy()
    rap, ma_rap, sopm = segnale_metalli(oro, arg)
    condm = sopm.shift(1).fillna(False).astype(bool).to_numpy()

    Rmet = np.where(condm, Rg, Rarg)
    Rv_g = np.where(condv, Rv, Rgv)

    print(f"campione {dates[0].date()} -> {dates[-1].date()} ({len(dates)} mesi) | "
          f"sleeve 5 merci q {100 * Q_TREND:.0f}% | leva max {LEV_MAX:.2f}x | "
          f"DD target {DD_TARGET:.0f}% | PAC minimo richiesto {TARGET_PAC:,.0f}")

    # ---------------------------------------------------------------- #
    # 0. I due segnali
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 104)
    print("0) I DUE SEGNALI")
    for lab, c, rap_, ma_ in (("value/growth", sopv.to_numpy(), rel, ma_rel),
                              ("oro/argento", sopm.to_numpy(), rap, ma_rap)):
        cambi = int((np.diff(c.astype(int)) != 0).sum())
        print(f"  {lab:14s} sopra la media {100 * c.mean():5.0f}% dei mesi | "
              f"cambi di lato {cambi} ({cambi / (len(c) / 12):.1f}/anno)")
    print(f"  correlazione value/growth {np.corrcoef(Rv, Rgv)[0, 1]:.2f} | "
          f"oro/argento {np.corrcoef(Rg, Rarg)[0, 1]:.2f}")
    print(f"  vol: value {100 * np.nanstd(Rv) * np.sqrt(12):.1f}%, "
          f"growth {100 * np.nanstd(Rgv) * np.sqrt(12):.1f}%, "
          f"oro {100 * np.nanstd(Rg) * np.sqrt(12):.1f}%, "
          f"argento {100 * np.nanstd(Rarg) * np.sqrt(12):.1f}%")

    # ---------------------------------------------------------------- #
    # 1. Le quattro configurazioni a leva 1
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 104)
    print("1) LE QUATTRO CONFIGURAZIONI A LEVA 1 (5 merci q15)")
    righe, serie1 = [], {}
    for nome, Req, Rme in ((CONFIG[0], Re, Rg), (CONFIG[1], Rv_g, Rg),
                           (CONFIG[2], Re, Rmet), (CONFIG[3], Rv_g, Rmet)):
        a0, b0, g0 = prepara(dates, rf, Req, Rb, Rme, Rs, pesi, Q_TREND)
        s, r = stat(dates, rf, Req, Rb, Rme, Rs, a0, b0, g0, 1.0, nd)
        serie1[nome] = r
        righe.append({"configurazione": nome, **{k: v for k, v in s.items()
                                                 if k != "PAC minimo"}})
    l1 = pd.DataFrame(righe)
    print(l1.round(2).to_string(index=False))
    base1 = l1.set_index("configurazione").loc[CONFIG[0]]
    print(f"\n  guadagno della combo a leva 1: {base1['CAGR %']:.2f}% -> "
          f"{l1.iloc[-1]['CAGR %']:.2f}% ({l1.iloc[-1]['CAGR %'] - base1['CAGR %']:+.2f} pt), "
          f"DD {base1['max DD %']:.2f}% -> {l1.iloc[-1]['max DD %']:.2f}%")

    # ---------------------------------------------------------------- #
    # 2. La griglia di leva della combo, con i due vincoli
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 104)
    print(f"2) COMBO: LEVA DA 1,00x A {LEV_MAX:.2f}x, VINCOLI PAC > {TARGET_PAC:,.0f} E "
          f"DD >= {DD_TARGET:.0f}%")
    a0, b0, g0 = prepara(dates, rf, Rv_g, Rb, Rmet, Rs, pesi, Q_TREND)
    tl = tabella_leva(dates, rf, Rv_g, Rb, Rmet, Rs, a0, b0, g0, nd)
    vis = tl[tl["leva"].isin(np.round(np.arange(1.0, LEV_MAX + 1e-9, 0.10), 2))]
    print(vis[["leva", "CAGR %", "vol %", "Sharpe", "max DD %", "peggior 5 anni %",
               "PAC minimo", "PAC ok", "DD ok"]].round(2).to_string(index=False))
    tl.round(4).to_csv("prova_combo_vg_oa_leva.csv", index=False)

    lev_scelta, perche = leva_scelta(tl)
    ok_pac = tl[tl["PAC ok"]]["leva"]
    ok_dd = tl[tl["DD ok"]]["leva"]
    print(f"\n  leva massima col solo PAC:   {ok_pac.max():.2f}x" if len(ok_pac)
          else "\n  nessuna leva rispetta il PAC")
    print(f"  leva massima col solo DD:    {ok_dd.max():.2f}x" if len(ok_dd)
          else "  nessuna leva rispetta il DD 35%")
    print(f"  leva scelta (tutti i vincoli): {lev_scelta:.2f}x  [{perche}]")

    sel = tl[tl["leva"] >= (lev_scelta - 0.10)].copy()
    if np.isfinite(lev_scelta):
        print("\n  intorno al bordo:")
        print(sel[["leva", "CAGR %", "max DD %", "Sharpe", "PAC minimo",
                   "PAC ok", "DD ok"]].round(2).to_string(index=False))

    # ---------------------------------------------------------------- #
    # 3. La combo alla leva scelta: dove passa il limite e come si comporta
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 104)
    print(f"3) COMBO ALLA LEVA SCELTA ({lev_scelta:.2f}x)" if np.isfinite(lev_scelta)
          else "3) COMBO: nessuna leva ammessa")
    serie = {}
    for nome, Req, Rme in ((CONFIG[0], Re, Rg), (CONFIG[3], Rv_g, Rmet)):
        aa, bb, gg = prepara(dates, rf, Req, Rb, Rme, Rs, pesi, Q_TREND)
        _, serie[("prod" if nome == CONFIG[0] else "combo")] = stat(
            dates, rf, Req, Rb, Rme, Rs, aa, bb, gg, lev_scelta, nd)
    per = periodi_tabella(nd, serie, condv[1:], condm[1:])
    print(per.round(2).to_string(index=False))

    r_c = serie["combo"]
    pac = valori_pac(r_c)
    print(f"\n  le 3 finestre PAC peggiori della combo ({MESI} mesi, soglia "
          f"{TARGET_PAC:,.0f}):")
    for idx, v in pac.sort_values().head(3).items():
        print(f"    {nd[int(idx) - MESI]:%Y-%m} -> {nd[int(idx)]:%Y-%m}: {v:,.0f} "
              f"({'ok' if v > TARGET_PAC else 'SOTTO'})")

    # ---------------------------------------------------------------- #
    # 4. Robustezza: un mese di ritardo su entrambi i segnali
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 104)
    print("4) ROBUSTEZZA: un mese di ritardo in piu' (due mesi in totale, segnale t-2 su t)")
    condv_lag = np.r_[False, condv[:-1]]
    condm_lag = np.r_[False, condm[:-1]]
    righe = []
    for lab, cv, cm in (("in uso", condv, condm), ("+2 mesi", condv_lag, condm_lag)):
        Rme_l = np.where(cm, Rg, Rarg)
        Rv_l = np.where(cv, Rv, Rgv)
        aa, bb, gg = prepara(dates, rf, Rv_l, Rb, Rme_l, Rs, pesi, Q_TREND)
        for lev in (1.0, lev_scelta, LEV_MAX):
            if not np.isfinite(lev):
                continue
            s, _ = stat(dates, rf, Rv_l, Rb, Rme_l, Rs, aa, bb, gg, lev, nd)
            righe.append({"segnale": lab, "leva": lev, **s})
        if lab == "+1 mese":
            t_lag = tabella_leva(dates, rf, Rv_l, Rb, Rme_l, Rs, aa, bb, gg, nd)
            lv_lag, nota_lag = leva_scelta(t_lag)
            print(f"\n  con due mesi di ritardo la leva massima che rispetta i tre vincoli e' "
                  f"{lv_lag:.2f}x [{nota_lag}]")
    rob = pd.DataFrame(righe).drop_duplicates(subset=["segnale", "leva"])
    print(rob.round(2).to_string(index=False))

    # ---------------------------------------------------------------- #
    # 5. ETF veri: dal 2007 oro e argento passano da spot a GLD e SLV
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 104)
    print("5) ETF VERI: oro GLD e argento SLV al posto dello spot, dal taglio 2007-01")
    px_et = etf_metalli()
    etf_ok = px_et is not None and px_et["SLV"].notna().sum() > 12
    if not etf_ok:
        print("  GLD/SLV non disponibili: salto la prova ETF (il resto e' invariato)")
    else:
        print(f"  GLD da {px_et['GLD'].dropna().index[0]:%Y-%m}, "
              f"SLV da {px_et['SLV'].dropna().index[0]:%Y-%m}; "
              f"azioni e stili sono gia' IWD/SPY reali dal 2007")
        Rg_e = np.where(np.asarray(dates >= o.TAGLIO),
                        rendimento_etf(px_et, "GLD", dates, fxr), Rg)
        Rarg_e = np.where(np.asarray(dates >= o.TAGLIO),
                          rendimento_etf(px_et, "SLV", dates, fxr), Rarg)
        # stili: nel periodo ETF restano IWD/IWF veri (come nel modulo value/growth)
        m_etf = np.asarray(nd >= o.TAGLIO)
        righe = []
        for lab, mec, arc in (("spot", Rg, Rarg), ("ETF GLD/SLV", Rg_e, Rarg_e)):
            Rme_e = np.where(condm, mec, arc)
            aa, bb, gg = prepara(dates, rf, Rv_g, Rb, Rme_e, Rs, pesi, Q_TREND)
            te = tabella_leva(dates, rf, Rv_g, Rb, Rme_e, Rs, aa, bb, gg, nd, m=m_etf)
            lev_e, per_e = leva_scelta(te)
            for lev in (1.0, lev_e, LEV_MAX):
                if not np.isfinite(lev):
                    continue
                s, _ = stat(dates, rf, Rv_g, Rb, Rme_e, Rs, aa, bb, gg, lev, nd, m_etf)
                righe.append({"metallo": lab, "leva": lev, **s})
            print(f"  {lab:12s} leva max sotto i vincoli nel 2007-2026: {lev_e:.2f}x "
                  f"[{per_e}]")
        et = pd.DataFrame(righe).drop_duplicates(subset=["metallo", "leva"])
        print("\n  statistiche sul solo periodo 2007-2026 (finestra ETF):")
        print(et.round(2).to_string(index=False))
        et.round(4).to_csv("prova_combo_vg_oa_etf.csv", index=False)

        # quanto pesa la differenza GLD/SLV sui soli mesi ETF
        m_full = np.asarray(dates >= o.TAGLIO)
        d_o = (1 + Rg_e[m_full]).prod() ** (12 / m_full.sum()) - 1
        d_s = (1 + Rarg_e[m_full]).prod() ** (12 / m_full.sum()) - 1
        o_o = (1 + Rg[m_full]).prod() ** (12 / m_full.sum()) - 1
        o_s = (1 + Rarg[m_full]).prod() ** (12 / m_full.sum()) - 1
        print(f"\n  rendimento annualizzato 2007-2026: oro spot {100 * o_o:.2f}% vs GLD "
              f"{100 * d_o:.2f}% | argento spot {100 * o_s:.2f}% vs SLV {100 * d_s:.2f}%")

    # ---------------------------------------------------------------- #
    # 6. Cosa dicono le regole oggi
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 104)
    print("6) COSA DICONO LE REGOLE OGGI")
    pxe = pd.read_csv("cache/etf_reali.csv", index_col=0, parse_dates=True)
    pxe.index = pxe.index + pd.offsets.MonthEnd(0)
    rel_etf = (pxe["IWD"] / pxe["IWF"]).dropna()
    u = pd.DataFrame({"rapporto": rel_etf, "media 12m": rel_etf.rolling(12).mean()}).dropna()
    print(f"  value/growth {u.index[-1]:%m/%Y}: {u['rapporto'].iloc[-1]:.3f} contro media "
          f"{u['media 12m'].iloc[-1]:.3f} -> "
          f"{'VALUE' if u['rapporto'].iloc[-1] > u['media 12m'].iloc[-1] else 'GROWTH'}")
    rap_raw, ma_raw, _ = segnale_metalli(*prezzi_metalli())
    v = pd.DataFrame({"rapporto": rap_raw, "media 12m": ma_raw}).dropna()
    print(f"  oro/argento  {v.index[-1]:%m/%Y}: {v['rapporto'].iloc[-1]:.1f} contro media "
          f"{v['media 12m'].iloc[-1]:.1f} -> "
          f"{'ORO' if v['rapporto'].iloc[-1] > v['media 12m'].iloc[-1] else 'ARGENTO'}")
    print(f"  ultimo mese del campione ({dates[-1]:%m/%Y}): azioni "
          f"{'value' if bool(sopv.iloc[-1]) else 'growth'}, metallo "
          f"{'oro' if bool(sopm.iloc[-1]) else 'argento'}")
    aa, bb, gg = prepara(dates, rf, Rv_g, Rb, Rmet, Rs, pesi, Q_TREND)
    print(f"  pesi a leva 1: azioni {100 * aa[-1]:.1f}%, bond {100 * bb[-1]:.1f}%, "
          f"metallo {100 * gg[-1]:.1f}%, sleeve {100 * Q_TREND:.0f}%")

    # ---------------------------------------------------------------- #
    # 7. Sintesi
    # ---------------------------------------------------------------- #
    print("\n" + "=" * 104)
    print("7) SINTESI")
    if np.isfinite(lev_scelta):
        s = tl[tl["leva"] == lev_scelta].iloc[0]
        print(f"  combo a {lev_scelta:.2f}x: CAGR {s['CAGR %']:.2f}%, vol {s['vol %']:.2f}%, "
              f"Sharpe {s['Sharpe']:.2f}, max DD {s['max DD %']:.2f}%, "
              f"PAC minimo {s['PAC minimo']:,.0f}")
    s25 = tl[tl["leva"] == LEV_MAX].iloc[0]
    print(f"  a {LEV_MAX:.2f}x (tetto): CAGR {s25['CAGR %']:.2f}%, max DD "
          f"{s25['max DD %']:.2f}% ({'dentro' if s25['DD ok'] else 'FUORI'} il target), "
          f"PAC minimo {s25['PAC minimo']:,.0f} "
          f"({'ok' if s25['PAC ok'] else 'sotto la soglia'})")
    if np.isfinite(lev_scelta):
        sp = metrics(pd.Series(serie["prod"], index=nd))
        sc = metrics(pd.Series(r_c, index=nd))
        print(f"  produzione alla stessa leva {lev_scelta:.2f}x: CAGR {sp['CAGR %']:.2f}%, "
              f"DD {sp['max DD %']:.2f}%, Sharpe {sp['Sharpe']:.2f} | "
              f"combo: CAGR {sc['CAGR %']:.2f}%, DD {sc['max DD %']:.2f}%, "
              f"Sharpe {sc['Sharpe']:.2f}")

    # serie mensile per diagnostica
    out = pd.DataFrame({"r_combo": r_c,
                        "r_prod": serie["prod"],
                        "value_sopra_media": condv[1:].astype(int),
                        "oro_sopra_media": condm[1:].astype(int)}, index=nd)
    out.index.name = "data"
    out.round(6).to_csv("prova_combo_vg_oa_mensile.csv")

    # riassunto: ogni configurazione alla propria leva massima ammessa
    riass = []
    for nome, Req, Rme in ((CONFIG[0], Re, Rg), (CONFIG[1], Rv_g, Rg),
                           (CONFIG[2], Re, Rmet), (CONFIG[3], Rv_g, Rmet)):
        aa, bb, gg = prepara(dates, rf, Req, Rb, Rme, Rs, pesi, Q_TREND)
        t_i = tabella_leva(dates, rf, Req, Rb, Rme, Rs, aa, bb, gg, nd)
        lv, nota = leva_scelta(t_i)
        row = {"configurazione": nome, "leva max": lv, "vincolo": nota}
        if np.isfinite(lv):
            s_i = t_i[t_i["leva"] == lv].iloc[0]
            row.update({"CAGR %": s_i["CAGR %"], "vol %": s_i["vol %"],
                        "Sharpe": s_i["Sharpe"], "max DD %": s_i["max DD %"],
                        "PAC minimo": s_i["PAC minimo"]})
        riass.append(row)
    riass = pd.DataFrame(riass)
    print("\n  riassunto, ognuna alla sua leva massima ammessa dai tre vincoli:")
    print(riass.round(2).to_string(index=False))
    riass.round(4).to_csv("prova_combo_vg_oa.csv", index=False)
    print("\nfile scritti: prova_combo_vg_oa.csv, _leva.csv, _etf.csv, _mensile.csv")


if __name__ == "__main__":
    main()
