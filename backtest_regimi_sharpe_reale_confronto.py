"""
Confronto reale completo: strategie (3 stili x 5 finestre x 2 livelli di leva) e benchmark
60/40 e 60/20/20, tutti con:
  - spread 0,1% + commissioni 0,2% per operazione;
  - capital gain 26% sul realizzato, con compensazione delle minusvalenze;
  - 100.000 EUR iniziali + 1.000 EUR/mese;
  - rolling a 5 anni (646 finestre) per ogni strategia e confronto con i benchmark.

I benchmark sono ribilanciati SEMESTRALMENTE (giugno e dicembre), le strategie mensilmente
(e' il loro segnale). I contributi vengono investiti subito anche nei mesi senza ribilanciamento.

  python backtest_regimi_sharpe_reale_confronto.py
"""
import numpy as np
import pandas as pd
import requests

import backtest_regimi_sharpe_1968 as m68
from backtest_regimi_sharpe_reale import (SYN, build_targets, carica_cash, load_selections,
                                          monthly_stock_returns, salva_rolling_5y, simulate)
from backtest_regimi_sharpe_reale_tutte import (BORROW, CONTRIB, COST, INITIAL, L, LEVS, STYLES,
                                                TAX, WINDOWS, irr_vec, metrics)

BENCHES = {"60/40 mercato-bond": {"MKT": 0.6, "BOND": 0.4},
           "60/20/20 mercato-oro-bond": {"MKT": 0.6, "BOND": 0.2, "GOLD": 0.2}}


def rolling_vec(W, R, L, contrib, cost, tax, borrow, rebal=None, initial=INITIAL, rf=None):
    """Valore finale di tutte le finestre di L mesi in parallelo (base fiscale pulita per finestra).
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
        nav = v.sum(axis=1) + cash
        full = W[t] * nav[:, None] - v
        if rebal is None:
            delta = full
        else:
            m = rebal[:, j]
            spend = np.where(m, 0.0, np.maximum(cash, 0.0))
            wt = W[t]
            bo = wt / np.maximum(wt.sum(axis=1, keepdims=True), 1e-12) * spend[:, None]
            delta = np.where(m[:, None], full, bo)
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
        cash = cash - delta.sum(axis=1) - fee.sum(axis=1) - tax * (np.maximum(z, 0.0) - off)
        loss = np.where(z > 0, loss - off, loss - z)
        price = price * (1.0 + R[t + 1])
        if rf is None:
            cash = np.where(cash < 0, cash * (1.0 + borrow / 12.0), cash)
        else:
            cash = np.where(cash < 0, cash * (1.0 + borrow / 12.0), cash * (1.0 + rf[t] / 12.0))
    return (units * price).sum(axis=1) + cash


def bench_data(dates):
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"})
    ff = m68.french_monthly(s, "F-F_Research_Data_Factors_CSV.zip", "french_ff.csv", False)
    bond = m68.bond_monthly(s, False)
    gold = m68.gold_monthly(s, False).pct_change()
    M = pd.DataFrame({"MKT": (ff["Mkt-RF"] + ff["RF"]).reindex(dates),
                      "BOND": bond.reindex(dates),
                      "GOLD": gold.reindex(dates)})
    for c in M.columns:          # i mesi senza dato diventano rendimento 0%: almeno segnalarlo
        valido = M[c].dropna()
        if len(valido) and valido.index[-1] < dates[-1]:
            print(f"ATTENZIONE: {c} finisce al {valido.index[-1].date()}: gli ultimi "
                  f"{int((dates > valido.index[-1]).sum())} mesi valgono 0%")
    return M.fillna(0.0)


def main():
    sl = pd.read_csv("ibrido_serie_sleeve.csv", index_col=0, parse_dates=True)
    sl, rf = carica_cash(sl)
    dates = sl.index
    BM = bench_data(dates)
    semi = np.array([d.month in (6, 12) for d in dates])
    semi[0] = True          # il portafoglio iniziale si compra subito
    print(f"benchmark: mercato {BM['MKT'].notna().sum()} mesi, bond {BM['BOND'].notna().sum()}, "
          f"oro {BM['GOLD'].notna().sum()} | ribilanciamento semestrale (giu/dic)")

    rows, r5 = [], {}
    # ---- benchmark
    for name, w in BENCHES.items():
        for lev in LEVS:
            lmap = {} if lev == 1 else {k: (lev if k in ("MKT", "GOLD") else 1.0) for k in w}
            wf, _ = m68.financed(dict(w), lmap)
            wf.pop(m68.CASH, None)
            Wb = np.tile(np.array([wf.get("MKT", 0.0), wf.get("BOND", 0.0), wf.get("GOLD", 0.0)]),
                         (len(dates), 1))
            nv, rets, ex = simulate(0, len(dates) - 1, Wb, BM.to_numpy(), INITIAL, 0.0, COST, TAX,
                                    BORROW, rebal=semi, rf=rf)
            r = pd.Series(rets, index=dates[1:1 + len(rets)])
            st = metrics(r[r.index >= pd.Timestamp("1969-07-31")])
            nav = pd.Series(nv, index=dates[1:1 + len(nv)])
            yr = len(r) / 12.0
            avg = nav[nav.index >= pd.Timestamp("1969-07-31")].mean()
            rebal_mat = np.array([[semi[s + j] for j in range(L)] for s in range(len(dates) - L)])
            rebal_mat[:, 0] = True    # compra all'inizio di ogni finestra
            fin = rolling_vec(Wb, BM.to_numpy(), L, CONTRIB, COST, TAX, BORROW, rebal_mat, rf=rf)
            fin0 = rolling_vec(Wb, BM.to_numpy(), L, 0.0, COST, TAX, BORROW, rebal_mat, rf=rf)
            irr = 100 * ((1 + irr_vec(INITIAL, CONTRIB, L, fin)) ** 12 - 1)
            s5 = 100 * (fin0 / INITIAL - 1)
            rows.append({"strategia": f"{name}" + ("" if lev == 1 else f" x{lev:g}"),
                         "stile": "riferimento", "finestra_mesi": 0, "leva": lev, **st,
                         "ribilanciamento": "semestrale",
                         "costi %/anno": 100 * ex["costi"] / yr / avg,
                         "tasse %/anno": 100 * ex["tasse"] / yr / avg,
                         "5a media %": s5.mean(), "5a std %": s5.std(), "5a mediana %": np.median(s5),
                         "5a min %": s5.min(), "5a max %": s5.max(), "5a negative %": 100 * (s5 < 0).mean(),
                         "IRR mediano %": np.median(irr), "IRR p5 %": np.percentile(irr, 5),
                         "IRR minimo %": irr.min(), "valore mediano": np.median(fin),
                         "sotto versato %": 100 * (fin < INITIAL + CONTRIB * L).mean()})
            r5[f"{name}" + ("" if lev == 1 else f" x{lev:g}")] = s5
            print(f"  {name:26s} x{lev:g} -> CAGR {st['CAGR %']:5.2f}% Sharpe {st['Sharpe']:.2f} "
                  f"| 5a media {s5.mean():6.1f}% | IRR med {np.median(irr):5.2f}%")

    # ---- strategie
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
                avg = nav[nav.index >= pd.Timestamp("1969-07-31")].mean()
                fin = rolling_vec(W, M, L, CONTRIB, COST, TAX, BORROW, rf=rf)
                fin0 = rolling_vec(W, M, L, 0.0, COST, TAX, BORROW, rf=rf)
                irr = 100 * ((1 + irr_vec(INITIAL, CONTRIB, L, fin)) ** 12 - 1)
                s5 = 100 * (fin0 / INITIAL - 1)
                rows.append({"strategia": f"{style} | Sharpe{w}m" + ("" if lev == 1 else f" x{lev:g}"),
                             "stile": style, "finestra_mesi": w, "leva": lev, **st,
                             "ribilanciamento": "mensile",
                             "costi %/anno": 100 * ex["costi"] / yr / avg,
                             "tasse %/anno": 100 * ex["tasse"] / yr / avg,
                             "5a media %": s5.mean(), "5a std %": s5.std(), "5a mediana %": np.median(s5),
                             "5a min %": s5.min(), "5a max %": s5.max(), "5a negative %": 100 * (s5 < 0).mean(),
                             "IRR mediano %": np.median(irr), "IRR p5 %": np.percentile(irr, 5),
                             "IRR minimo %": irr.min(), "valore mediano": np.median(fin),
                             "sotto versato %": 100 * (fin < INITIAL + CONTRIB * L).mean()})
                r5[f"{style} | Sharpe{w}m" + ("" if lev == 1 else f" x{lev:g}")] = s5
                print(f"  {style:6s} {w:2d}m x{lev:g} -> CAGR {st['CAGR %']:5.2f}% | 5a media {s5.mean():6.1f}% "
                      f"| IRR med {np.median(irr):5.2f}%")

    df = pd.DataFrame(rows)
    salva_rolling_5y(r5, dates, L, "reale_confronto")
    # quante finestre battono il benchmark dello stesso livello di leva
    for name in BENCHES:
        for lev in LEVS:
            key = f"sopra {name}" + ("" if lev == 1 else f" x{lev:g}")
            bench_name = f"{name}" + ("" if lev == 1 else f" x{lev:g}")
            df[key] = np.nan
            for i, row in df.iterrows():
                if row["leva"] == lev and row["strategia"] in r5:
                    df.at[i, key] = 100 * (r5[row["strategia"]] > r5[bench_name]).mean()
    m68.safe_save(df.round(2), "reale_confronto.csv", index=False)

    cols = ["strategia", "CAGR %", "Sharpe", "max DD %", "costi %/anno", "tasse %/anno",
            "5a media %", "5a std %", "5a min %", "5a negative %", "IRR mediano %", "IRR p5 %",
            "valore mediano"]
    for lev in (1.5, 1.0):
        d = df[df.leva == lev].sort_values("CAGR %", ascending=False)
        print(f"\n=== leva {lev}x, strategie e benchmark (riferimenti in fondo) ===")
        print(d[cols].to_string(index=False, float_format=lambda v: f"{v:8.2f}"))
        b20 = f"sopra 60/20/20 mercato-oro-bond" + ("" if lev == 1 else f" x{lev:g}")
        b40 = f"sopra 60/40 mercato-bond" + ("" if lev == 1 else f" x{lev:g}")
        print(f"  finestre a 5 anni che battono il 60/20/20: " + ", ".join(
            f"{r['strategia']} {r[b20]:.0f}%" for _, r in d[d.stile != "riferimento"].nlargest(4, b20).iterrows()))
        print(f"  finestre a 5 anni che battono il 60/40:   " + ", ".join(
            f"{r['strategia']} {r[b40]:.0f}%" for _, r in d[d.stile != "riferimento"].nlargest(4, b40).iterrows()))
        print(f"  peggiori 5 anni: 60/40 {d[d.strategia.str.startswith('60/40')]['5a min %'].iloc[0]:.1f}%, "
              f"60/20/20 {d[d.strategia.str.startswith('60/20/20')]['5a min %'].iloc[0]:.1f}%, "
              f"strategia migliore {d[d.stile != 'riferimento']['5a min %'].max():.1f}%")


if __name__ == "__main__":
    main()
