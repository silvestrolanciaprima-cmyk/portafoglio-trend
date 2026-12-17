"""
Ribilanciamento fiscalmente intelligente: confronto di politiche sulla stessa strategia.

Politiche testate (tutte con lo stesso segnale Sharpe, gli stessi costi 0,3% per operazione e il
26% sul realizzato con compensazione delle minusvalenze):
  exact            ogni mese ai pesi target (baseline)
  band X%           ribilancia un'attivita' solo se si scosta di piu' di X% del NAV; i contributi
                    vengono investiti subito nelle proporzioni target (nessuna vendita inutile)
  band X% + wide K  la banda si allarga K volte in proporzione alla plusvalenza latente del titolo:
                    chi ha guadagnato molto viene venduto piu' tardi, chi e' in perdita prima
  quarterly         il segnale viene applicato solo a fine marzo/giugno/settembre/dicembre
  min_trade EUR     ignora le operazioni piu' piccole di N EUR (le commissioni uccidono il resto)

  python backtest_regimi_sharpe_reale_fiscale.py
"""
import numpy as np
import pandas as pd

import backtest_regimi_sharpe_1968 as m68
from backtest_regimi_sharpe_reale import SYN, build_targets, carica_cash, load_selections, monthly_stock_returns
from backtest_regimi_sharpe_reale_tutte import BORROW, CONTRIB, COST, INITIAL, L, TAX, irr_vec, metrics

BAND, WIDE, MINTRADE = 0.0, 0.0, 0.0


def pol_delta(v, w, nav, basis, cash, band=0.0, wide=0.0, min_trade=0.0):
    """Delta di ribilanciamento con banda, banda pesata sulla plusvalenza e soglia minima."""
    tgt = w * nav[:, None]
    delta = tgt - v
    if band > 0:
        gain = np.where(v > 1e-9, (v - basis) / np.maximum(v, 1e-9), 0.0)
        b = band * (1.0 + wide * np.clip(gain, 0.0, None))
        delta = np.where(np.abs(delta) <= b * nav[:, None], 0.0, delta)
    if min_trade > 0:
        delta = np.where(np.abs(delta) < min_trade, 0.0, delta)
    return delta


def simulate_pol(d0, d1, W, R, contrib, cost, tax, borrow, band=0.0, wide=0.0, min_trade=0.0,
                 rebal=None, rf=None):
    """Simulazione mensile. W[t] vale per i rendimenti R[t+1]. rf: tasso ANNUO del cash (ogni mese il cash
    positivo rende rf/12, quello negativo paga borrow/12): per i T-bill French passare RF mensile x 12.
    borrow: tasso ANNUO del prestito, scalare oppure serie di lunghezza len(R): passando rf + 1 punto
    il cash attivo e quello passivo seguono lo stesso mercato monetario, senza tassi fissi fuori mercato."""
    A = R.shape[1]
    bor = np.asarray(borrow, dtype=float)
    bor_mese = bor.ndim > 0
    price = np.ones((1, A))
    units = np.zeros((1, A))
    basis = np.zeros((1, A))
    cash = np.array([float(INITIAL)])
    loss = np.zeros(1)
    traded = 0.0
    paid_tax = 0.0
    navs = []
    for t in range(d0, d1):
        cash = cash + contrib
        v = units * price
        nav = v.sum(axis=1) + cash
        if rebal is not None and not rebal[t]:
            spend = np.maximum(cash, 0.0)
            wn = W[t] / max(float(W[t].sum()), 1e-12)
            delta = wn[None, :] * spend[:, None]
        else:
            delta = pol_delta(v, W[t][None, :], nav, basis, cash, band, wide, min_trade)
        fee = np.abs(delta) * cost
        traded += float(np.abs(delta).sum())
        buy = delta > 0
        units += np.where(buy, delta / price, 0.0)
        basis += np.where(buy, delta, 0.0)
        S = np.where(buy, 0.0, -delta)
        frac = np.where(S > 0, np.clip(S / np.maximum(v, 1e-9), 0.0, 1.0), 0.0)
        real = S - basis * frac
        basis -= basis * frac
        units -= S / price
        z = real.sum(axis=1)
        off = np.minimum(loss, np.maximum(z, 0.0))
        tx = tax * (np.maximum(z, 0.0) - off)
        paid_tax += float(tx.sum())
        loss = np.where(z > 0, loss - off, loss - z)
        cash = cash - delta.sum(axis=1) - fee.sum(axis=1) - tx
        price = price * (1.0 + R[t + 1])
        r_t = 0.0 if rf is None else float(rf[t]) / 12.0
        b_t = float(bor[t]) / 12.0 if bor_mese else float(bor) / 12.0
        cash = np.where(cash < 0, cash * (1.0 + b_t), cash * (1.0 + r_t))
        navs.append(float((units * price).sum() + cash[0]))
    return np.array(navs), {"costi": traded * cost, "tasse": paid_tax, "scambiato": traded}


def roll_pol(W, R, L, contrib, cost, tax, borrow, band=0.0, wide=0.0, min_trade=0.0, rebal=None,
             rf=None):
    T = len(W)
    starts = np.arange(T - L)
    if rebal is not None and np.ndim(rebal) == 1:
        rebal = np.array([[bool(rebal[s + j]) for j in range(L)] for s in starts])
        rebal[:, 0] = True
    A = R.shape[1]
    price = np.ones((len(starts), A))
    units = np.zeros((len(starts), A))
    basis = np.zeros((len(starts), A))
    cash = np.full(len(starts), INITIAL)
    loss = np.zeros(len(starts))
    bor = np.asarray(borrow, dtype=float)
    for j in range(L):
        t = starts + j
        cash = cash + contrib
        v = units * price
        nav = v.sum(axis=1) + cash
        if rebal is None:
            delta = pol_delta(v, W[t], nav, basis, cash, band, wide, min_trade)
        else:
            m = rebal[:, j]
            full = pol_delta(v, W[t], nav, basis, cash, band, wide, min_trade)
            spend = np.where(m, 0.0, np.maximum(cash, 0.0))
            wt = W[t]
            bo = wt / np.maximum(wt.sum(axis=1, keepdims=True), 1e-12) * spend[:, None]
            delta = np.where(m[:, None], full, bo)
        fee = np.abs(delta) * cost
        buy = delta > 0
        units += np.where(buy, delta / price, 0.0)
        basis += np.where(buy, delta, 0.0)
        S = np.where(buy, 0.0, -delta)
        frac = np.where(S > 0, np.clip(S / np.maximum(v, 1e-9), 0.0, 1.0), 0.0)
        real = S - basis * frac
        basis -= basis * frac
        units -= S / price
        z = real.sum(axis=1)
        off = np.minimum(loss, np.maximum(z, 0.0))
        cash = cash - delta.sum(axis=1) - fee.sum(axis=1) - tax * (np.maximum(z, 0.0) - off)
        loss = np.where(z > 0, loss - off, loss - z)
        price = price * (1.0 + R[t + 1])
        b_t = bor[t] / 12.0 if bor.ndim > 0 else float(bor) / 12.0
        if rf is None:
            cash = np.where(cash < 0, cash * (1.0 + b_t), cash)
        else:
            cash = np.where(cash < 0, cash * (1.0 + b_t),
                            cash * (1.0 + rf[t] / 12.0))
    return (units * price).sum(axis=1) + cash


def main():
    sl = pd.read_csv("ibrido_serie_sleeve.csv", index_col=0, parse_dates=True)
    dates = sl.index
    sl, rf = carica_cash(sl)      # taglia all'ultimo mese con dati completi; rf = tasso annuo (RF mensile x 12)
    dates = sl.index
    print(f"T-bill creduto sul cash positivo: media {100*rf.mean():.2f}% annuo")
    qmask = np.array([d.month in (3, 6, 9, 12) for d in dates])
    qmask[0] = True
    rows = []
    roll = {}
    for style, w, lev in [("none", 14, 1.5), ("none", 19, 1.5), ("none", 14, 1.0)]:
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
        scen = [("esatto mensile", 0.0, 0.0, 0, None),
                ("banda 2% mensile", 0.02, 0.0, 0, None),
                ("banda 5% mensile", 0.05, 0.0, 0, None),
                ("esatto trimestrale", 0.0, 0.0, 0, qmask),
                ("banda 5% trim. + wide 3", 0.05, 3.0, 0, qmask),
                ("banda 10% trim. + wide 3 + 500 EUR", 0.10, 3.0, 500.0, qmask)]
        for lab, band, wide, mt, rb in scen:
            nv, ex = simulate_pol(0, len(dates) - 1, W, M, 0.0, COST, TAX, BORROW, band, wide, mt, rb, rf)
            nav = pd.Series(nv, index=dates[1:1 + len(nv)])
            r = pd.concat([pd.Series([float(INITIAL)], index=[dates[0]]), nav]).pct_change().dropna()  # col primo mese
            r = r[r.index >= pd.Timestamp("1969-07-31")]
            st = metrics(r)
            roll[f"{style}/{w}m x{lev:g} | {lab}"] = r
            yr = len(r) / 12.0
            avg = nav[nav.index >= pd.Timestamp("1969-07-31")].mean()
            fin = roll_pol(W, M, L, CONTRIB, COST, TAX, BORROW, band, wide, mt, rb, rf)
            irr = 100 * ((1 + irr_vec(INITIAL, CONTRIB, L, fin)) ** 12 - 1)
            rows.append({"strategia": f"{style}/{w}m x{lev:g}", "politica": lab,
                         "CAGR %": st["CAGR %"], "Sharpe": st["Sharpe"], "max DD %": st["max DD %"],
                         "costi %/anno": 100 * ex["costi"] / yr / avg,
                         "tasse %/anno": 100 * ex["tasse"] / yr / avg,
                         "turnover %/anno": 100 * ex["scambiato"] / yr / avg,
                         "IRR mediano %": np.median(irr), "valore mediano": np.median(fin)})
            print(f"  {style}/{w}m x{lev:g} | {lab:34s} CAGR {st['CAGR %']:5.2f}% "
                  f"Sharpe {st['Sharpe']:.2f} | costi {rows[-1]['costi %/anno']:.2f}% "
                  f"tasse {rows[-1]['tasse %/anno']:.2f}% | IRR {np.median(irr):5.2f}%")

    df = pd.DataFrame(rows)
    m68.safe_save(df.round(2), "reale_fiscale.csv", index=False)
    m68.salva_rolling(roll, "reale_fiscale", 60, stampa=[k for k in roll if k.startswith("none/14m x1.5")])
    for key in df.strategia.unique():
        d = df[df.strategia == key]
        print(f"\n=== {key}: politiche di ribilanciamento ===")
        print(d[["politica", "CAGR %", "Sharpe", "max DD %", "costi %/anno", "tasse %/anno",
                 "turnover %/anno", "IRR mediano %", "valore mediano"]]
              .to_string(index=False, float_format=lambda v: f"{v:9.2f}"))


if __name__ == "__main__":
    main()
