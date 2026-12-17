#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
overlay_short68.py
==================
La strategia SHORT_ONLY di backtest_overlay.py innestata nel portafoglio multi-regime
1968-2026 (azioni value+mercato, oro, bond euro, pesi dal tasso reale, overlay Bollinger
14 mesi 2 sigma, leva con tetto di drawdown 35%).

Problema: backtest_overlay.py gira su rendimenti giornalieri e i dati partono dal 1980.
Qui il segnale contrarian viene ricostruito sui 12 settori French MENSILI (1926-2026) con
le stesse regole e le stesse soglie, convertite in mesi:
    forza relativa 6 mesi, z-score 36 mesi (ingresso 1,5, uscita 0,5)
    regime debole: mercato sotto la media 10 mesi oppure drawdown 12 mesi > 8%
    trigger: settore sotto la media 3 mesi oppure linea RS sotto la media 2 mesi
    stop +10% cumulato sullo short, durata massima 2 mesi, max 2 posizioni
    segnale a fine mese t, posizione dal mese t+1 (nessun look-ahead)
Costi come nel daily: 5 bp per lato, borrow 0,5%/anno, dividendi gia' dentro i total return.
Nessun rebate T-bill (conservativo).

Nel portafoglio lo short e' 30% del blocco azionario: le azioni scendono da a a 0,7a e si apre
uno short di 0,3a. Il gross non cambia, il beta azionario netto scende a ~0,46a.

Confronti:
  BASE            strategia raccomandata (leva dinamica DD 35%, Bollinger) senza short
  SHORT_STESSA    + short 30%, ma con Bollinger e leva GIA' calcolati senza short
  SHORT_RICAL     + short 30%, con Bollinger ricalcolato e tetto di leva ricalcolato a DD 35%
  LADDER          leva costante 1,0...3,0 con e senza short: dove sta il 35%

Validazione: la versione mensile viene confrontata con quella giornaliera 1982-2026.

  python overlay_short68.py
Output: overlay_short68.csv, overlay_short68_mensile.csv, overlay_short68.log
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import backtest_regimi_sharpe_1968 as m68
from backtest_regimi_sharpe_reale_confronto import bench_data
from backtest_regimi_sharpe_reale_tutte import metrics
from backtest_regimi_overlay_em710 import bond_eur_sintetico, em710_reale
from backtest_regimi_overlay_eur import (bond_nei_rischi, carica_french, fx_monthly, mask_boll,
                                         sim)
from backtest_regimi_overlay_finale import SOGLIA_BOND, pesi_reattivi
from backtest_regimi_overlay_reale10y import tasso_reale

TAGLIO = pd.Timestamp("2007-01-31")
QUOTA = 0.30          # quota dello short sul blocco azionario
BORROW = 0.005        # costo borrow annuo sullo short
COSTO_LATO = 0.0005   # 5 bp per lato
SPREAD = 0.01         # prestito = T-bill + 1 punto
TARGET_DD = 0.35
GRID = np.round(np.arange(1.0, 3.01, 0.1), 2)
MARGINE = 0.90
FINESTRA_CARRY = 60
MAX_POS = 2
MAX_HOLD = 2          # mesi: il daily chiude in media dopo ~1 mese (75 giorni e' il tetto)


# --------------------------------------------------------------------------- #
# Lettura dei file French mensili (tabelle lunghe, con intestazioni)
# --------------------------------------------------------------------------- #
def _leggi_tabella(path: str, titolo: str | None) -> pd.DataFrame:
    """Prima tabella del file: quella value-weighted mensile, valori in frazioni."""
    with open(path, encoding="latin-1") as f:
        lines = f.read().splitlines()
    if titolo is None:                      # fattori: nessun titolo, si parte dalla prima riga YYYYMM
        start = next(i for i, l in enumerate(lines)
                     if l.split(",")[0].strip().isdigit() and len(l.split(",")[0].strip()) == 6)
        header = [c.strip() for c in lines[start - 1].split(",")][1:]
        body = lines[start:]
    else:
        i = next(k for k, l in enumerate(lines) if titolo in l)
        header = [c.strip() for c in lines[i + 1].split(",")][1:]
        body = lines[i + 2:]

    rows = []
    for l in body:
        p = [c.strip() for c in l.split(",")]
        if len(p) < 2 or not p[0].isdigit() or len(p[0]) != 6:
            break
        rows.append(p)
    idx = pd.to_datetime([r[0] for r in rows], format="%Y%m") + pd.offsets.MonthEnd(0)
    vals = pd.DataFrame([[float(x) for x in r[1:]] for r in rows], index=idx,
                        columns=header[:len(rows[0]) - 1])
    vals = vals.where(vals > -99) / 100.0
    vals.index.name = "date"
    return vals


def settori_e_mercato():
    sec = _leggi_tabella("dati_lunghi/french_12_industry.csv",
                         "Average Value Weighted Returns -- Monthly")
    ff = _leggi_tabella("dati_lunghi/french_ff.csv", None)
    return sec, (ff["Mkt-RF"] + ff["RF"]).rename("MKT")


# --------------------------------------------------------------------------- #
# Strategia short mensile (stesse regole del daily, soglie convertite in mesi)
# --------------------------------------------------------------------------- #
def strategia_short(sec: pd.DataFrame, mkt: pd.Series):
    """Rendimento mensile dello sleeve short e posizione in essere, senza look-ahead.

    Il segnale usa solo dati fino a t; l'ingresso e' registrato con entry = t+1 e
    produce rendimento (e costo) a partire dal mese t+1. Lo stop e le altre uscite
    sono valutati a fine mese t e la posizione esce dal mese t+1.
    """
    P = (1 + sec).cumprod()
    Pm = (1 + mkt).cumprod()
    rel = (P / P.shift(6) - 1).sub(Pm / Pm.shift(6) - 1, axis=0)
    z = ((rel - rel.rolling(36, min_periods=24).mean()) /
         rel.rolling(36, min_periods=24).std()).to_numpy()
    reg = ((Pm < Pm.rolling(10).mean()) |
           (Pm / Pm.rolling(12).max() - 1 < -0.08)).to_numpy()
    rel_line = P.div(Pm, axis=0)
    trig = ((P < P.rolling(3).mean()) | (rel_line < rel_line.rolling(2).mean())).to_numpy()
    R, idx, n = sec.to_numpy(), sec.index, len(sec)

    pos = np.zeros(n)
    rs = np.zeros(n)
    trade = []
    open_: list[dict] = []
    for t in range(n):
        if open_:
            pos[t] = 1.0
            m = len(open_)
            rs[t] = -np.mean([R[t, p["sec"]] for p in open_]) - BORROW / 12.0
            rs[t] -= COSTO_LATO * sum(p["entry"] == t for p in open_) / m
        # uscite a fine mese: la posizione gode del rendimento di t e sparisce da t+1
        rest = []
        for p in open_:
            p["cum"] = (1 + p["cum"]) * (1 + R[t, p["sec"]]) - 1
            age = t - p["entry"] + 1
            stop = p["cum"] > 0.10
            if (z[t, p["sec"]] < 0.5) or (not reg[t]) or stop or (age >= MAX_HOLD):
                rs[t] -= COSTO_LATO / len(open_)
                trade.append({"settore": sec.columns[p["sec"]], "ingresso": idx[p["entry"]].date(),
                              "uscita": idx[t].date(), "mesi": age,
                              "motivo": "stop" if stop else ("tempo" if age >= MAX_HOLD else
                                      ("regime" if not reg[t] else "target"))})
            else:
                rest.append(p)
        # ingressi per il mese dopo (all'ultimo mese non c'e' un mese dopo)
        if t + 1 < n and len(rest) < MAX_POS and reg[t]:
            liberi = [j for j in range(sec.shape[1]) if j not in [p["sec"] for p in rest]]
            cand = sorted([j for j in liberi if np.isfinite(z[t, j]) and z[t, j] > 1.5
                           and trig[t, j]], key=lambda j: -z[t, j])[:MAX_POS - len(rest)]
            rest += [{"sec": j, "entry": t + 1, "cum": 0.0} for j in cand]
        open_ = rest

    trade += [{"settore": sec.columns[p["sec"]], "ingresso": idx[p["entry"]].date(),
               "uscita": None, "mesi": n - p["entry"], "motivo": "aperta"} for p in open_]
    stato = pd.DataFrame({"z": z[-1], "regime": reg[-1], "trigger": trig[-1]}, index=sec.columns)
    return (pd.Series(pos, index=idx, name="pos"),
            pd.Series(rs, index=idx, name="short_usd"),
            pd.DataFrame(trade), stato)


# --------------------------------------------------------------------------- #
# Validazione contro la versione giornaliera
# --------------------------------------------------------------------------- #
def valida_daily(rs_mensile: pd.Series, mkt_mensile: pd.Series):
    try:
        import backtest_overlay as bo
        from backtest_contrarian_sector import Cfg, accepted_trades, build_ctx, gen_trades
        R, s = bo.load_data("data/returns_daily.csv", "GOLD,GOLD_MINERS")
        c = build_ctx(R, s, Cfg())
        tb = {x: gen_trades(c, x) for x in c.sector_idx}
        d, inv = bo.short_only(c, accepted_trades(c, tb))
        p, _ = bo.combine(c.mkt_r, d, inv, QUOTA, False)
        daily = pd.Series(p, index=c.dates)
        daily = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
        daily.index = daily.index.to_timestamp(how="end").normalize()
    except Exception as e:                       # dati daily assenti: la validazione e' un extra
        print(f"  [!] validazione daily non disponibile: {e}")
        return None
    m = pd.DataFrame({"daily": daily,
                      "mensile": 0.70 * mkt_mensile.reindex(daily.index) +
                                 QUOTA * rs_mensile.reindex(daily.index)}).dropna()
    m = m[m.index >= pd.Timestamp("1982-01-31")]
    return {"corr": m["daily"].corr(m["mensile"]),
            "daily_cagr": metrics(m["daily"])["CAGR %"],
            "mensile_cagr": metrics(m["mensile"])["CAGR %"],
            "daily_dd": metrics(m["daily"])["max DD %"],
            "mensile_dd": metrics(m["mensile"])["max DD %"],
            "mesi": len(m)}


# --------------------------------------------------------------------------- #
# Portafoglio: rendimento scomposto per leva
# --------------------------------------------------------------------------- #
def r0_Lb(a, b, g, pos, Rs, Re, Rb, Rg, rf, quota):
    """r0 = rendimento a leva 1; Lb = blocco rischioso netto del prestito.
    a,b,g sono i pesi del mese t+1; pos[1:] e' la posizione short dello stesso mese."""
    s = quota * a * pos[1:]
    Re1, Rb1, Rg1, Rs1, rf0 = Re[1:], Rb[1:], Rg[1:], Rs[1:], rf[:-1]
    r0 = (a - s) * Re1 + s * Rs1 + b * Rb1 + g * Rg1 + (1 - a - b - g) * rf0 / 12.0
    Lb = (a - s) * Re1 + s * Rs1 + g * Rg1 - (a + g) * (rf0 + SPREAD) / 12.0
    return r0, Lb


def leva_regola(r0, Lb, nd):
    """Tetto di leva dallo storico (DD 35%), poi regola mensile con margine e carry."""
    ddv = np.array([metrics(pd.Series(r0 + (m - 1) * Lb, index=nd))["max DD %"] / 100.0
                    for m in GRID])
    levs = np.array(GRID)
    m_star = 1.0
    for k in range(1, len(levs)):
        if ddv[k - 1] > -TARGET_DD >= ddv[k]:
            m_star = levs[k - 1] + (levs[k] - levs[k - 1]) * (
                (-TARGET_DD - ddv[k - 1]) / (ddv[k] - ddv[k - 1]))
            break
    CAP = float(np.floor(m_star * 10) / 10)

    dd_exp = {}
    for m in GRID:
        nav = np.cumprod(1 + r0 + (m - 1) * Lb)
        dd_exp[m] = np.minimum.accumulate(nav / np.maximum.accumulate(nav) - 1)
    carry = pd.Series(Lb, index=nd).rolling(FINESTRA_CARRY).mean().to_numpy()
    leva = np.ones(len(nd))
    for t in range(len(nd)):
        if np.isnan(carry[t]) or carry[t] <= 0:
            continue
        ok = [m for m in GRID if m <= CAP + 1e-9 and dd_exp[m][t] >= -TARGET_DD * MARGINE]
        leva[t] = max(ok) if ok else 1.0
    return CAP, m_star, leva


def simula(a, b, g, pos, Rs, Re, Rb, Rg, rf, quota, leva):
    """Simulazione vera (costi compresi). sim() usa W[t] per R[t+1] e restituisce
    len(W)-1 rendimenti: l'ultima riga dei pesi e' di servizio."""
    aa, bb, gg = np.r_[a, a[-1]], np.r_[b, b[-1]], np.r_[g, g[-1]]
    ll = np.r_[leva, leva[-1]]
    s = quota * aa * np.r_[pos[1:], pos[-1]]
    W = np.column_stack([(aa - s) * ll, bb, gg * ll, s * ll])
    _, r, _ = sim(W, np.column_stack([Re, Rb, Rg, Rs]), rf)
    return r, W


def sotto(r, nd):
    rs = pd.Series(r, index=nd)
    out = {}
    for nome, a0, b0 in (("69-89", "1969-07-31", "1989-12-31"),
                         ("90-06", "1990-01-01", "2006-12-31"),
                         ("07-26", "2007-01-01", "2026-12-31")):
        x = rs[(rs.index >= pd.Timestamp(a0)) & (rs.index <= pd.Timestamp(b0))]
        st = metrics(x)
        out[f"CAGR {nome}"], out[f"DD {nome}"] = st["CAGR %"], st["max DD %"]
    return out


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    dates = pd.read_csv("ibrido_serie_sleeve.csv", index_col=0, parse_dates=True).index
    dates, ff, rf = carica_french(dates)
    BM = bench_data(dates)
    fx = fx_monthly(dates)
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0

    # --- azioni: fattori fino al 2006, ETF veri dal 2007 ---
    mkt_usd = (ff["Mkt-RF"] + ff["RF"]).reindex(dates).fillna(0.0).to_numpy()
    hml = ff["HML"].reindex(dates).fillna(0.0).to_numpy()
    fr_spx = (1 + mkt_usd) * fxr - 1
    fr_value = (1 + mkt_usd + 0.37 * hml) * fxr - 1
    px = pd.read_csv("cache/etf_reali.csv", index_col=0, parse_dates=True)
    px.index = px.index + pd.offsets.MonthEnd(0)
    px = px.reindex(dates).ffill().bfill()
    etf = {}
    for t, lab in (("SPY", "SPX"), ("IWD", "value")):
        etf[lab] = (px[t] / px[t].shift(1)).to_numpy() * fxr - 1
        etf[lab][0] = 0.0
    etf_mix = 0.5 * (etf["SPX"] + etf["value"])
    Re = np.where(np.asarray(dates < TAGLIO), 0.5 * (fr_spx + fr_value), etf_mix)
    Rg = (1 + BM["GOLD"].to_numpy()) * fxr - 1

    # --- bond in euro, pesi dal tasso reale, Bollinger ---
    b_sint, y_eur = bond_eur_sintetico(dates)
    b_em = em710_reale(dates).to_numpy()
    i_em = int(np.argmax(b_em != 0))
    Rb = b_em.copy()
    Rb[:i_em] = b_sint[:i_em]
    cash_bond = y_eur.to_numpy() < SOGLIA_BOND
    real = tasso_reale(dates)
    real_f = real.fillna(real.median()).to_numpy()
    pesi = bond_nei_rischi(pesi_reattivi(real_f, k_eq=0.07, eq_min=0.35, slope=0.07,
                                         gmax=0.35, gmin=0.05), cash_bond)

    # --- segnale short mensile (1926-2026), riallineato al portafoglio ---
    sec_m, mkt_m = settori_e_mercato()
    pos_s, rs_s, trades, stato = strategia_short(sec_m, mkt_m)
    pos = pos_s.reindex(dates).fillna(0.0).to_numpy()
    Rs_usd = rs_s.reindex(dates).fillna(0.0).to_numpy()
    Rs = Rs_usd * fxr + (1 - fxr)          # short di un'attivita' in dollari, visto in euro
    print("=" * 92)
    print(f"SHORT mensile ricostruito: {len(trades)} operazioni dal {trades['ingresso'].min()} "
          f"al {trades['ingresso'].max()} | mesi con short {100*pos.mean():.0f}% | "
          f"mesi medi per operazione {trades['mesi'].mean():.1f}")
    print("=" * 92)

    v = valida_daily(rs_s, mkt_m)
    if v:
        print(f"validazione 1982-2026 contro il daily ({v['mesi']} mesi): correlazione mensile "
              f"{v['corr']:.2f} | CAGR daily {v['daily_cagr']:.2f}% vs mensile "
              f"{v['mensile_cagr']:.2f}% | DD {v['daily_dd']:.1f}% vs {v['mensile_dd']:.1f}%")

    R3 = np.column_stack([Re, Rb, Rg])
    _, r15, _ = sim(pesi * np.array([1.5, 1.0, 1.5]), R3, rf)
    e0 = mask_boll(np.concatenate([[1.0], np.cumprod(1 + r15)]))
    nd = dates[1:]

    # --- BASE: Bollinger e leva calcolati senza short ---
    a0_, b0_, g0_ = pesi[:, 0] * e0, pesi[:, 1] * e0, pesi[:, 2] * e0
    zero = np.zeros(len(dates))
    r0b, Lbb = r0_Lb(a0_[:-1], b0_[:-1], g0_[:-1], zero, Rs, Re, Rb, Rg, rf, 0.0)
    CAPb, mstarb, levb = leva_regola(r0b, Lbb, nd)
    rb, Wb = simula(a0_[:-1], b0_[:-1], g0_[:-1], zero, Rs, Re, Rb, Rg, rf, 0.0, levb)

    # --- SHORT con Bollinger e leva gia' calcolati senza short ---
    r0s, Lbs = r0_Lb(a0_[:-1], b0_[:-1], g0_[:-1], pos, Rs, Re, Rb, Rg, rf, QUOTA)
    rs_sim, Ws = simula(a0_[:-1], b0_[:-1], g0_[:-1], pos, Rs, Re, Rb, Rg, rf, QUOTA, levb)

    # --- SHORT ricalibrato: Bollinger sulla NAV con short, poi tetto di leva ---
    e_s = mask_boll(np.concatenate([[1.0], np.cumprod(1 + r0s + 0.5 * Lbs)]))
    a1_, b1_, g1_ = pesi[:, 0] * e_s, pesi[:, 1] * e_s, pesi[:, 2] * e_s
    r0c, Lbc = r0_Lb(a1_[:-1], b1_[:-1], g1_[:-1], pos, Rs, Re, Rb, Rg, rf, QUOTA)
    CAPs, mstars, levs = leva_regola(r0c, Lbc, nd)
    rc, Wc = simula(a1_[:-1], b1_[:-1], g1_[:-1], pos, Rs, Re, Rb, Rg, rf, QUOTA, levs)

    res = {"BASE (senza short)": (rb, levb, CAPb, mstarb, Wb),
           "SHORT 30%, stessa leva": (rs_sim, levb, CAPb, mstarb, Ws),
           "SHORT 30% ricalibrato": (rc, levs, CAPs, mstars, Wc)}

    print(f"\nBollinger: esposizione media {100*e0.mean():.0f}% senza short, "
          f"{100*e_s.mean():.0f}% con short")
    print(f"leva massima a DD 35%: {mstarb:.2f}x senza short, {mstars:.2f}x con short "
          f"(tetti {CAPb:.1f}x / {CAPs:.1f}x)")

    # --- tabella ---
    rows = []
    for nome, (r, lev, cap, mstar, W) in res.items():
        rows.append({"strategia": nome, **metrics(pd.Series(r, index=nd)),
                     "leva massima DD35": mstar, "tetto": cap, "leva media": float(np.mean(lev)),
                     **sotto(r, nd), "short medio % NAV": 100 * float(np.mean(np.abs(W[:, 3])))})
    df = pd.DataFrame(rows).set_index("strategia")
    m68.safe_save(df.round(2), "overlay_short68.csv")

    # --- scala di leva costante, con e senza short ---
    lad = []
    for m in (1.0, 1.5, 2.0, 2.2, 2.5, 2.8, 3.0):
        sb = metrics(pd.Series(r0b + (m - 1) * Lbb, index=nd))
        ss = metrics(pd.Series(r0c + (m - 1) * Lbc, index=nd))
        lad.append({"leva": m, "BASE CAGR": sb["CAGR %"], "BASE DD": sb["max DD %"],
                    "SHORT CAGR": ss["CAGR %"], "SHORT DD": ss["max DD %"]})
    lad = pd.DataFrame(lad).set_index("leva")

    print("\n=== 1969-2026, leva dinamica con tetto DD 35% ===")
    cols = ["CAGR %", "vol %", "Sharpe", "max DD %", "CAGR 69-89", "DD 69-89",
            "CAGR 90-06", "DD 90-06", "CAGR 07-26", "DD 07-26", "leva massima DD35",
            "leva media", "short medio % NAV"]
    print(df[cols].round(2).to_string())

    print("\n=== leva costante: dove sta il 35% ===")
    print(lad.round(2).to_string())

    # --- anni peggiori ---
    ye = pd.DataFrame({k: (1 + pd.Series(v[0], index=nd)).groupby(nd.year).prod() - 1
                       for k, v in res.items()})
    print("\n=== i 7 anni peggiori del mercato ===")
    print((ye.loc[ye["BASE (senza short)"].nsmallest(7).index] * 100).round(1).to_string())

    # --- oggi: stato del segnale e composizione dell'ultimo mese ---
    ult = pos_s.index[-1]
    aperti = trades[trades["motivo"] == "aperta"]
    cand = stato[(stato["z"] > 1.5) & stato["regime"] & stato["trigger"]]
    print(f"\n=== segnale all'ultimo mese disponibile ({ult.date()}) ===")
    print(f"  posizioni short in essere: {len(aperti)}" +
          (f" -> {', '.join(aperti['settore'])}" if len(aperti) else ""))
    print(f"  regime debole {bool(stato['regime'].iloc[0])} | candidati con z>1,5: "
          f"{len(cand)}" + (f" ({', '.join(cand.index)})" if len(cand) else ""))
    print("  z per settore: " + ", ".join(f"{k} {v_:+.2f}"
                                          for k, v_ in stato["z"].sort_values(ascending=False).items()))

    p_last = pesi_reattivi(np.array([real_f[-1]]), k_eq=0.07, eq_min=0.35,
                           slope=0.07, gmax=0.35, gmin=0.05)
    p_last = bond_nei_rischi(p_last, np.array([cash_bond[-1]]))[0]
    w = p_last * np.array([levs[-1], 1.0, levs[-1]]) * e_s[-1]
    s_now = QUOTA * w[0] * pos_s.iloc[-1]
    print(f"  leva {levs[-1]:.1f}x, overlay {100*e_s[-1]:.0f}%, reale {real_f[-1]:+.2f}%")
    print(f"  azioni lorde {100*w[0]:5.1f}%  di cui short {100*s_now:4.1f}%  "
          f"nette {100*(w[0]-s_now):5.1f}%  oro {100*w[2]:5.1f}%  bond {100*w[1]:4.1f}%  "
          f"prestito {100*(1-w.sum()):5.1f}%")
    wb = p_last * np.array([levb[-1], 1.0, levb[-1]]) * e0[-1]
    print(f"  per confronto, senza short: leva {levb[-1]:.1f}x  azioni {100*wb[0]:5.1f}%  "
          f"oro {100*wb[2]:5.1f}%  bond {100*wb[1]:4.1f}%  prestito {100*(1-wb.sum()):5.1f}%")

    # --- serie mensile della strategia ricalibrata ---
    out = pd.DataFrame({"base_pct": 100 * pd.Series(rb, index=nd),
                        "rendimento_pct": 100 * pd.Series(rc, index=nd),
                        "leva": levs, "overlay_pct": 100 * e_s[1:],
                        "short_pct_nav": 100 * Wc[:-1, 3],
                        "azioni_nette_pct": 100 * Wc[:-1, 0],
                        "bond_pct": 100 * Wc[:-1, 1],
                        "oro_pct": 100 * Wc[:-1, 2],
                        "nav": (1 + pd.Series(rc, index=nd)).cumprod()})
    out.index.name = "data"
    m68.safe_save(out.round(3), "overlay_short68_mensile.csv")

    m68.salva_rolling({"BASE": pd.Series(rb, index=nd),
                       "SHORT ricalibrato": pd.Series(rc, index=nd)}, "overlay_short68", 60)
    print("\nFatto: overlay_short68.csv, overlay_short68_mensile.csv")


if __name__ == "__main__":
    main()
