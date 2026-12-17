"""
Analisi reale su TUTTE le configurazioni (stile x finestra x leva): costi 0,3% per operazione,
capital gain 26% con compensazione delle minusvalenze, 100.000 EUR + 1.000 EUR/mese.

Ogni finestra rolling e' una simulazione indipendente (portafoglio comprato da zero al suo inizio,
quindi costo di carico pulito) con contributi mensili, esattamente come in
backtest_regimi_sharpe_reale.py, ma vettorizzata su tutte le 646 finestre insieme.

  python backtest_regimi_sharpe_reale_tutte.py
"""
import numpy as np
import pandas as pd

import backtest_regimi_sharpe_1968 as m68
from backtest_regimi_sharpe_reale import (SYN, build_targets, carica_cash, load_selections,
                                          monthly_stock_returns, salva_rolling_5y, simulate)

STYLES = ["none", "value", "growth"]
WINDOWS = [2, 5, 10, 14, 19]
LEVS = [1.0, 1.5]
COST = 0.003
TAX = 0.26
BORROW = 0.04
INITIAL = 100000.0
CONTRIB = 1000.0
L = 60


def rolling_vec(W, R, L, contrib, cost, tax, borrow, initial=INITIAL, rf=None):
    """Valore finale di tutte le finestre di L mesi, in parallelo. Ritorna array (n_finestre,).
    rf: tasso ANNUO del cash positivo (rende rf/12 al mese)."""
    T = len(W)
    starts = np.arange(T - L)
    A = R.shape[1]
    price = np.ones((len(starts), A))
    units = np.zeros((len(starts), A))
    basis = np.zeros((len(starts), A))
    cash = np.full(len(starts), initial)
    loss = np.zeros(len(starts))
    for j in range(L):
        t = starts + j
        cash += contrib
        v = units * price
        delta = W[t] * (v.sum(axis=1) + cash)[:, None] - v
        fee = np.abs(delta) * cost
        buy = delta > 0
        units += np.where(buy, delta / price, 0.0)
        basis += np.where(buy, delta, 0.0)
        S = np.where(buy, 0.0, -delta)
        frac = np.where(S > 0, np.clip(S / np.maximum(v, 1e-12), 0.0, 1.0), 0.0)
        real = S - basis * frac
        basis -= basis * frac
        units -= S / price
        z = real.sum(axis=1)
        off = np.minimum(loss, np.maximum(z, 0.0))
        taxnow = tax * (np.maximum(z, 0.0) - off)
        loss = np.where(z > 0, loss - off, loss - z)
        cash = cash - delta.sum(axis=1) - fee.sum(axis=1) - taxnow
        price = price * (1.0 + R[t + 1])
        if rf is None:
            cash = np.where(cash < 0, cash * (1.0 + borrow / 12.0), cash)
        else:
            cash = np.where(cash < 0, cash * (1.0 + borrow / 12.0), cash * (1.0 + rf[t] / 12.0))
    return (units * price).sum(axis=1) + cash


def irr_vec(initial, contrib, n, final):
    lo = np.full(len(final), -0.9)
    hi = np.full(len(final), 0.9)
    for _ in range(120):
        mid = (lo + hi) / 2
        g = (1 + mid) ** n
        with np.errstate(divide="ignore", invalid="ignore"):
            ann = np.where(np.abs(mid) > 1e-12, (1 + mid) * (g - 1) / mid, n)
        f = initial * g + contrib * ann - final
        pos = f > 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    return (lo + hi) / 2


def metrics(r):
    r = pd.Series(r).dropna()
    eq = (1 + r).cumprod()
    return {"CAGR %": 100 * (eq.iloc[-1] ** (12 / len(r)) - 1), "vol %": 100 * r.std() * np.sqrt(12),
            "Sharpe": r.mean() / r.std() * np.sqrt(12), "max DD %": 100 * (eq / eq.cummax() - 1).min()}


def run_all(sl, dates, rf, out_csv="reale_tutte.csv", verbose=True):
    gross = pd.read_csv("ibrido_confronto.csv")
    gross["leva"] = gross["leva"].astype(float)
    rows, r5 = [], {}
    for style in STYLES:
        sel = load_selections(style)
        tick = sorted({t for c in sel.values() for ts in c.values() for t in ts})
        Rst, _ = monthly_stock_returns(tick, dates)
        assets = SYN + tick
        aidx = {a: i for i, a in enumerate(assets)}
        M = np.zeros((len(dates), len(assets)))
        for k in SYN:
            M[:, aidx[k]] = sl[k].fillna(0.0).to_numpy()
        for t in tick:
            M[:, aidx[t]] = Rst[t].fillna(0.0).to_numpy()
        for w in WINDOWS:
            for lev in LEVS:
                levmap = {c: lev for c in ["gold", "refl", "infl", "defl", "oro"]} if lev > 1 else {}
                W, _ = build_targets(sl, sel, w, lev, levmap)
                nv, rets, ex = simulate(0, len(dates) - 1, W, M, INITIAL, 0.0, COST, TAX, BORROW, rf=rf)
                r = pd.Series(rets, index=dates[1:1 + len(rets)])
                st = metrics(r[r.index >= pd.Timestamp("1969-07-31")])
                nav = pd.Series(nv, index=dates[1:1 + len(nv)])
                yr = len(r) / 12.0
                avg_nav = nav[nav.index >= pd.Timestamp("1969-07-31")].mean()
                fin = rolling_vec(W, M, L, CONTRIB, COST, TAX, BORROW, rf=rf)
                fin0 = rolling_vec(W, M, L, 0.0, COST, TAX, BORROW, rf=rf)
                irr = 100 * ((1 + irr_vec(INITIAL, CONTRIB, L, fin)) ** 12 - 1)
                s5 = 100 * (fin0 / INITIAL - 1)
                r5[f"{style} | Sharpe{w}m" + ("" if lev == 1 else f" x{lev:g}")] = s5
                row = {"stile": style, "finestra_mesi": w, "leva": lev, **st,
                       "costi %/anno": 100 * ex["costi"] / yr / avg_nav,
                       "tasse %/anno": 100 * ex["tasse"] / yr / avg_nav,
                       "5a media %": s5.mean(), "5a mediana %": np.median(s5),
                       "IRR mediano %": np.median(irr), "IRR p5 %": np.percentile(irr, 5),
                       "IRR minimo %": irr.min(), "IRR massimo %": irr.max(),
                       "valore mediano": np.median(fin), "valore min": fin.min(),
                       "sotto versato %": 100 * (fin < INITIAL + CONTRIB * L).mean()}
                g = gross[(gross.stile == style) & (gross.finestra_mesi == w) & (gross.leva == lev)]
                if len(g):
                    row["CAGR lordo %"] = float(g["CAGR %"].iloc[0])
                    row["Sharpe lordo"] = float(g["Sharpe"].iloc[0])
                    row["max DD lordo %"] = float(g["max DD %"].iloc[0])
                row["trascinamento CAGR"] = row.get("CAGR lordo %", np.nan) - row["CAGR %"]
                rows.append(row)
                if verbose:
                    print(f"  {style:6s} {w:2d}m {lev:.1f}x -> CAGR {row['CAGR %']:6.2f}% "
                          f"(lordo {row['CAGR lordo %']:6.2f}%) Sharpe {row['Sharpe']:.2f} "
                          f"| IRR med {row['IRR mediano %']:5.2f}% | tasse {row['tasse %/anno']:.2f}%/anno")
    df = pd.DataFrame(rows)
    m68.safe_save(df.round(2), out_csv, index=False)
    salva_rolling_5y(r5, dates, L, "reale_tutte")
    return df


def show(df):
    for lev in (1.5, 1.0):
        d = df[df.leva == lev].sort_values("CAGR %", ascending=False)
        print(f"\n=== leva {lev}x: ordinate per CAGR netto ===")
        print(d[["stile", "finestra_mesi", "CAGR %", "Sharpe", "max DD %", "CAGR lordo %",
                 "trascinamento CAGR", "costi %/anno", "tasse %/anno", "IRR mediano %", "IRR p5 %",
                 "IRR minimo %", "valore mediano"]]
              .to_string(index=False, float_format=lambda v: f"{v:8.2f}"))
        print("  per Sharpe netto: " + ", ".join(
            f"{r['stile']}/{int(r['finestra_mesi'])}m {r['Sharpe']:.2f}"
            for _, r in d.nlargest(4, "Sharpe").iterrows()))
        print("  per IRR mediano: " + ", ".join(
            f"{r['stile']}/{int(r['finestra_mesi'])}m {r['IRR mediano %']:.2f}%"
            for _, r in d.nlargest(4, "IRR mediano %").iterrows()))
        print("  per peggior quinquennio (IRR minimo): " + ", ".join(
            f"{r['stile']}/{int(r['finestra_mesi'])}m {r['IRR minimo %']:.2f}%"
            for _, r in d.nlargest(4, "IRR minimo %").iterrows()))


def minusvalenze(sl, dates, rf):
    print("\n=== Minusvalenze compensate: SI vs NO ===")
    for style, w, lev in [("none", 14, 1.5), ("value", 10, 1.5), ("none", 19, 1.0)]:
        sel = load_selections(style)
        tick = sorted({t for c in sel.values() for ts in c.values() for t in ts})
        Rst, _ = monthly_stock_returns(tick, dates)
        assets = SYN + tick
        aidx = {a: i for i, a in enumerate(assets)}
        M = np.zeros((len(dates), len(assets)))
        for k in SYN:
            M[:, aidx[k]] = sl[k].fillna(0.0).to_numpy()
        for t in tick:
            M[:, aidx[t]] = Rst[t].fillna(0.0).to_numpy()
        levmap = {c: lev for c in ["gold", "refl", "infl", "defl", "oro"]} if lev > 1 else {}
        W, _ = build_targets(sl, sel, w, lev, levmap)
        res = {}
        for carry in (True, False):
            nv, rets, ex = simulate(0, len(dates) - 1, W, M, INITIAL, CONTRIB, COST, TAX, BORROW,
                                    carry=carry, rf=rf)
            r = pd.Series(rets, index=dates[1:1 + len(rets)])
            st = metrics(r[r.index >= pd.Timestamp("1969-07-31")])
            irr = 100 * ((1 + irr_vec(INITIAL, CONTRIB, len(r), np.array([nv[-1]]))[0]) ** 12 - 1)
            res[carry] = (st["CAGR %"], ex["tasse"], nv[-1], irr, ex["minus_pendenti"])
            print(f"  {style}/{w}m/{lev}x compensa {'SI' if carry else 'NO'}: CAGR {st['CAGR %']:5.2f}% | "
                  f"tasse {ex['tasse']:>9,.0f} EUR | finale {nv[-1]:>12,.0f} | IRR {irr:+5.2f}%")
        a, b = res[True], res[False]
        print(f"    -> compensazione: {a[1]-b[1]:+,.0f} EUR di tasse | "
              f"{(a[2]/b[2]-1)*100:+.2f}% di capitale | {a[3]-b[3]:+.2f} punti di IRR")


def main():
    sl = pd.read_csv("ibrido_serie_sleeve.csv", index_col=0, parse_dates=True)
    sl, rf = carica_cash(sl)
    dates = sl.index
    df = run_all(sl, dates, rf)
    show(df)
    minusvalenze(sl, dates, rf)


if __name__ == "__main__":
    main()
