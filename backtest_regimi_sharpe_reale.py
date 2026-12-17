"""
Analisi "reale" della strategia Sharpe del file ibrido: costi di transazione veri, capital gain e
contributi mensili.

Differenze rispetto a backtest_regimi_sharpe_ibrido.py (che resta il modello teorico):
  - ogni acquisto e ogni vendita costa spread + commissioni sul nozionale scambiato
    (default 0,1% + 0,2% = 0,3% per operazione, quindi ~0,6% per una rotazione completa);
  - il 26% del capital gain realizzato viene pagato al momento della vendita (regime amministrato,
    tassa prelevata subito), con compensazione delle minusvalenze precedenti (senza limite dei 4 anni);
  - il portafoglio e' tenuto titolo per titolo con il suo costo di carico, quindi le tasse dipendono
    da quali titoli sono stati venduti e con quale guadagno, non da un'aliquota media;
  - si possono aggiungere contributi mensili (default 1.000 EUR dal mese 1).

Configurazione di default: stile none, Sharpe 14 mesi, leva 1,5x (la scelta dell'utente),
100.000 EUR iniziali + 1.000 EUR al mese.

  python backtest_regimi_sharpe_reale.py
  python backtest_regimi_sharpe_reale.py --commission 0.001 --spread 0.0005 --contrib 0
"""
import argparse
import numpy as np
import pandas as pd

import backtest_regimi_sharpe_1968 as m68

SPLICE = pd.Timestamp("2007-04-01")
SYN = ["gold", "refl", "infl", "defl", "oro", "tlt"]
NOMI = m68.NOMI_REGIME


def ultimo_mese_disponibile():
    """Ultimo mese per cui French (mercato, T-bill), Treasury 10Y e oro hanno tutti il dato. Ritorna (data, ff).
    Oltre quella data i rendimenti mancanti diventerebbero 0 (azioni, bond o oro fermi a 0%)."""
    s = m68._session()
    ff = m68.french_monthly(s, "F-F_Research_Data_Factors_CSV.zip", "french_ff.csv", False)
    bond = m68.bond_monthly(s, False)
    gold = m68.gold_monthly(s, False)
    return min(ff.index.max(), bond.index.max(), gold.index.max()), ff


def carica_cash(sl):
    """Taglia gli sleeve all'ultimo mese con dati completi e ritorna (sl, rf): rf = tasso ANNUO del cash
    = RF mensile French (gia' in frazioni) x 12, perche' simulate/rolling_vec dividono per 12.
    Prima il cash non rendeva nulla, mentre nel modello lordo (m68) rende il T-bill."""
    ultimo, ff = ultimo_mese_disponibile()
    if sl.index[-1] > ultimo:
        print(f"Dati completi fino al {ultimo.date()}: taglio gli sleeve ({int((sl.index > ultimo).sum())} mesi in meno)")
        sl = sl.loc[:ultimo]
    rf = ff["RF"].reindex(sl.index)
    if rf.isna().any():
        raise SystemExit("French: mancano mesi di RF all'interno del campione")
    return sl, rf.to_numpy() * 12.0


def salva_rolling_5y(r5, dates, L, prefisso):
    """r5: dict nome -> array (T-L,) del rendimento cumulato % a L mesi (senza contributi, netto di costi e
    tasse), una finestra per ogni mese di inizio. Scrive <prefisso>_rolling5y_cumulato.csv e
    ..._annualizzato.csv con una riga per mese di FINE finestra."""
    n = len(next(iter(r5.values())))
    cum = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in r5.items()}, index=dates[L:L + n])
    ann = ((1 + cum / 100.0) ** (12.0 / L) - 1) * 100.0
    f1 = m68.safe_save(cum.round(2), f"{prefisso}_rolling{L // 12}y_cumulato.csv")
    f2 = m68.safe_save(ann.round(2), f"{prefisso}_rolling{L // 12}y_annualizzato.csv")
    print(f"Rendimento rolling {L // 12} anni mese per mese: {f1} e {f2}")


# ----------------------------------------------------------------------------------------------
# dati
# ----------------------------------------------------------------------------------------------
def monthly_stock_returns(tickers, index):
    """Rendimenti mensili (total return, prezzi aggiustati) allineati all'indice mensile degli sleeve."""
    px = pd.read_pickle("cache_ishares/prices.pkl")
    cols = [t for t in tickers if t in px.columns]
    mancanti = [t for t in tickers if t not in px.columns]
    if mancanti:
        print(f"  ATTENZIONE: ticker senza prezzi in cache: {mancanti}")
    r = px[cols].ffill().pct_change(fill_method=None)
    m = (1 + r).groupby(r.index.to_period("M")).prod(min_count=1) - 1
    m.index = m.index.to_timestamp("M")
    return m.reindex(index), mancanti


def load_selections(style):
    df = pd.read_csv("ibrido_selezioni.csv")
    df = df[df.stile == style].copy()
    df["data"] = pd.to_datetime(df["data"])
    out = {}
    for d, g in df.groupby("data"):
        out[d] = {k: list(v.ticker) for k, v in g.groupby("regime")}
    return out


def build_targets(sl, sel, window, lev, levmap):
    """Matrice (data x attivita') dei pesi target; ogni riga e' il portafoglio impostato a quella data,
    che vale per il mese successivo (come nel motore)."""
    dates = sl.index
    tickers = sorted({t for comp in sel.values() for ts in comp.values() for t in ts})
    assets = SYN + [t for t in tickers]
    aidx = {a: i for i, a in enumerate(assets)}
    T = len(dates)
    W = np.zeros((T, len(assets)))
    comp, last = {}, None
    for d in dates:
        if d in sel:
            last = sel[d]
        comp[d] = last
    for t, d in enumerate(dates):
        p, _ = m68.sharpe_weights(sl, d, window, None, False)
        wts = {k: float(p[k]) for k in m68.REGIMI}
        rest = 1.0 - sum(wts.values())
        if rest > 1e-9:
            wts[m68.CASH] = rest
        wf, _ = m68.financed(wts, levmap)
        c = comp[d]
        if d < SPLICE or c is None:
            for k in ["gold", "refl", "infl", "defl", "oro", "tlt"]:
                W[t, aidx[k]] = wf.get(k, 0.0)
        else:
            for k in ["gold", "refl", "infl", "defl"]:
                ts = c.get(k)
                if ts:
                    for tk in ts:
                        W[t, aidx[tk]] += wf.get(k, 0.0) / len(ts)
            W[t, aidx["oro"]] = wf.get("oro", 0.0)
            W[t, aidx["tlt"]] = wf.get("tlt", 0.0)
    return W, assets


# ----------------------------------------------------------------------------------------------
# motore
# ----------------------------------------------------------------------------------------------
def simulate(d0, d1, W, R, initial, contrib, cost, tax_rate, borrow, track_nav=True, carry=True,
             rebal=None, rf=None):
    """Simula il portafoglio dal mese d0 al mese d1 (60 mesi = 60 rendimenti).
    Contributi versati all'inizio di ogni mese (quindi subito investiti al ribilanciamento).
    rf: tasso ANNUO del cash positivo (rende rf/12 al mese); cash negativo: paga borrow/12.
    Ritorna (nav finali per mese, statistiche di costi/tasse, serie dei rendimenti del periodo)."""
    A = R.shape[1]
    price = np.ones(A)
    units = np.zeros(A)
    basis = np.zeros(A)
    cash = float(initial)
    loss = 0.0
    paid_cost = 0.0
    paid_tax = 0.0
    navs, rets = [], []
    for t in range(d0, d1):
        cash += contrib
        v = units * price
        nav = float(v.sum() + cash)          # capitale a lavoro nel mese (contributo incluso)
        if rebal is not None and not rebal[t]:
            # nessun ribilanciamento: si tengono le posizioni e si investe solo il contributo
            spend = max(cash, 0.0)
            delta = (W[t] / float(W[t].sum() or 1.0)) * spend if spend > 0 else np.zeros_like(W[t])
        else:
            delta = W[t] * nav - v
        fee = np.abs(delta) * cost
        paid_cost += float(fee.sum())
        buy = delta > 0
        if buy.any():
            units[buy] += delta[buy] / price[buy]
            basis[buy] += delta[buy]
        tax_now = 0.0
        sell = delta < 0
        if sell.any():
            S = -delta[sell]
            vv = np.maximum(v[sell], 1e-12)
            frac = np.clip(S / vv, 0.0, 1.0)
            real = S - basis[sell] * frac
            basis[sell] -= basis[sell] * frac
            units[sell] = np.maximum(units[sell] - S / price[sell], 0.0)
            z = float(real.sum())
            if z > 0:
                off = min(loss, z) if carry else 0.0
                loss -= off
                tax_now = tax_rate * (z - off)
                paid_tax += tax_now
            elif carry:
                loss += -z
        cash = cash - float(delta.sum()) - float(fee.sum()) - tax_now
        price = price * (1.0 + R[t + 1])
        if cash < 0:
            cash += cash * borrow / 12.0
        elif rf is not None:
            cash += cash * float(rf[t]) / 12.0
        nav_end = float((units * price).sum() + cash)
        if track_nav and nav > 0:
            rets.append(nav_end / nav - 1.0)
        navs.append(nav_end)
    return navs, rets, {"costi": paid_cost, "tasse": paid_tax, "minus_pendenti": loss}


def irr_monthly(initial, contrib, n, final):
    """Tasso mensile x che uguaglia i versamenti (inizio mese) al valore finale."""
    def f(x):
        tot = initial * (1 + x) ** n + sum(contrib * (1 + x) ** (n - j) for j in range(n))
        return tot - final
    lo, hi = -0.5, 0.5
    if f(lo) * f(hi) > 0:
        return float("nan")
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def stats(r):
    r = pd.Series(r).dropna()
    if len(r) < 12:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / 12.0
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(12)
    dd = (eq / eq.cummax() - 1).min()
    return {"CAGR %": 100 * cagr, "vol %": 100 * vol,
            "Sharpe": r.mean() / r.std() * np.sqrt(12) if r.std() > 0 else np.nan,
            "max DD %": 100 * dd, "mesi": len(r)}


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", default="none")
    ap.add_argument("--window", type=int, default=14, help="finestra Sharpe in mesi")
    ap.add_argument("--leverage", type=float, default=1.5)
    ap.add_argument("--borrow-rate", type=float, default=0.04)
    ap.add_argument("--spread", type=float, default=0.001, help="spread per operazione (0.001 = 0,1%%)")
    ap.add_argument("--commission", type=float, default=0.002, help="commissioni per operazione")
    ap.add_argument("--tax", type=float, default=0.26, help="aliquota capital gain")
    ap.add_argument("--initial", type=float, default=100000.0)
    ap.add_argument("--contrib", type=float, default=1000.0)
    ap.add_argument("--roll", type=int, default=60, help="finestra rolling in mesi")
    ap.add_argument("--rebal-months", default="1,2,3,4,5,6,7,8,9,10,11,12",
                    help="mesi in cui si ribilancia (default tutti; 6,12 = semestrale)")
    a = ap.parse_args()

    cost = a.spread + a.commission
    levmap = {c: a.leverage for c in ["gold", "refl", "infl", "defl", "oro"]}
    print(f"Strategia: {a.style} | Sharpe {a.window} mesi | leva {a.leverage}x | prestito {100*a.borrow_rate:.1f}%")
    print(f"Costi: spread {100*a.spread:.2f}% + commissioni {100*a.commission:.2f}% = "
          f"{100*cost:.2f}% per operazione | capital gain {100*a.tax:.0f}%")

    sl = pd.read_csv("ibrido_serie_sleeve.csv", index_col=0, parse_dates=True)
    sl, rf = carica_cash(sl)
    sel = load_selections(a.style)
    dates = sl.index
    print(f"sleeve: {len(dates)} mesi {dates[0].date()} -> {dates[-1].date()} | "
          f"selezioni: {len(sel)} mesi dal {min(sel).date()}")

    tickers = sorted({t for c in sel.values() for ts in c.values() for t in ts})
    R_st, _ = monthly_stock_returns(tickers, dates)
    W, assets = build_targets(sl, sel, a.window, a.leverage, levmap)
    aidx = {x: i for i, x in enumerate(assets)}
    R = np.zeros((len(dates), len(assets)))
    for k in SYN:
        R[:, aidx[k]] = sl[k].fillna(0.0).to_numpy()
    for t in tickers:
        R[:, aidx[t]] = R_st[t].fillna(0.0).to_numpy()

    # controllo: titoli tenuti ma senza prezzo nel mese in cui sono comprati
    bad = 0
    for t, d in enumerate(dates):
        if d >= SPLICE and W[t].sum() > 1.2:
            held = np.where(W[t] > 0)[0]
            for i in held:
                if assets[i] not in SYN and np.isnan(R_st.iloc[t][assets[i]]):
                    bad += 1
    print(f"  titoli tenuti con rendimento mancante nel mese di ingresso: {bad}")

    meses = {int(x) for x in a.rebal_months.split(",") if x.strip()}

    def rb_da(i0):
        """Maschera dei mesi di ribilanciamento (--rebal-months), con acquisto iniziale forzato al mese i0."""
        if len(meses) >= 12:
            return None
        rb = np.array([d.month in meses for d in dates])
        rb[i0] = True
        return rb

    # ---------- 1) strategia netta, senza contributi: confronto con il lordo
    navs, rets, extra = simulate(0, len(dates) - 1, W, R, a.initial, 0.0, cost, a.tax, a.borrow_rate,
                                 rebal=rb_da(0), rf=rf)
    ser = pd.Series(rets, index=dates[1:1 + len(rets)])
    ser = ser[ser.index >= pd.Timestamp("1969-07-31")]
    st_net = stats(ser)
    yrs = len(ser) / 12.0
    yrs_tot = len(rets) / 12.0       # costi e tasse si sommano su TUTTO il periodo simulato, non solo dal 1969-07
    nav_end = navs[-1]
    print(f"\n=== Strategia netta (senza contributi), {ser.index[0].date()} -> {ser.index[-1].date()} ===")
    print(f"  CAGR {st_net['CAGR %']:.2f}% | vol {st_net['vol %']:.2f}% | Sharpe {st_net['Sharpe']:.2f} | "
          f"max DD {st_net['max DD %']:.2f}%")
    print(f"  costi pagati {extra['costi']:,.0f} EUR ({100*extra['costi']/(a.initial*yrs_tot):.2f}%/anno "
          f"su {a.initial/1000:.0f}k), tasse {extra['tasse']:,.0f} EUR ({100*extra['tasse']/(a.initial*yrs_tot):.2f}%/anno), "
          f"minusvalenze residue {extra['minus_pendenti']:,.0f}")
    print("  (riferimento lordo 5 bps: CAGR 14.63%, Sharpe 1.08, max DD -26.81%)")

    # ---------- 2) percorsi con contributi, da date diverse
    print(f"\n=== Percorsi reali: {a.initial:,.0f} EUR + {a.contrib:,.0f} EUR/mese ===")
    starts = [("1968-01 (nominale)", 0), ("2007-04", int(np.searchsorted(dates, SPLICE))),
              ("20 anni fa", len(dates) - 1 - 20 * 12), ("15 anni fa", len(dates) - 1 - 15 * 12),
              ("10 anni fa", len(dates) - 1 - 10 * 12), ("5 anni fa", len(dates) - 1 - 5 * 12)]
    rows = []
    for lab, i0 in starts:
        if i0 < 0 or i0 >= len(dates) - 1:
            continue
        n = len(dates) - 1 - i0
        nv, _, ex = simulate(i0, len(dates) - 1, W, R, a.initial, a.contrib, cost, a.tax, a.borrow_rate,
                             rebal=rb_da(i0), rf=rf)
        versato = a.initial + a.contrib * n
        x = irr_monthly(a.initial, a.contrib, n, nv[-1])
        rows.append({"inizio": dates[i0].date(), "mesi": n, "versato": versato, "valore": nv[-1],
                     "moltiplicatore": nv[-1] / versato, "IRR %": 100 * ((1 + x) ** 12 - 1),
                     "tasse": ex["tasse"], "costi": ex["costi"]})
        print(f"  {lab:18s} {dates[i0].date()} -> {dates[-1].date()} | versato {versato:>10,.0f} | "
              f"valore {nv[-1]:>12,.0f} | x{nv[-1]/versato:.2f} | IRR {100*((1+x)**12-1):+.2f}% | "
              f"tasse {ex['tasse']:>9,.0f} | costi {ex['costi']:>8,.0f}")
    pd.DataFrame(rows).to_csv("reale_percorsi.csv", index=False)

    # ---------- 3) rolling a 5 anni con contributi
    L = a.roll
    out = []
    for s in range(0, len(dates) - L):
        rbs = rb_da(s)
        nv, _, ex = simulate(s, s + L, W, R, a.initial, a.contrib, cost, a.tax, a.borrow_rate, rebal=rbs, rf=rf)
        nv0, _, _ = simulate(s, s + L, W, R, a.initial, 0.0, cost, a.tax, a.borrow_rate, rebal=rbs, rf=rf)
        versato = a.initial + a.contrib * L
        x = irr_monthly(a.initial, a.contrib, L, nv[-1])
        out.append({"inizio": dates[s], "fine": dates[s + L], "versato": versato,
                    "valore": nv[-1], "guadagno": nv[-1] - versato,
                    "IRR %": 100 * ((1 + x) ** 12 - 1),
                    "rendimento_strategia_5a_%": 100 * (nv0[-1] / a.initial - 1),
                    "tasse": ex["tasse"], "costi": ex["costi"]})
    roll = pd.DataFrame(out)
    m68.safe_save(roll, "reale_rolling_5y.csv", index=False)
    rs5 = roll[["inizio", "fine", "rendimento_strategia_5a_%"]].copy()
    rs5["annualizzato_%"] = 100 * ((1 + rs5["rendimento_strategia_5a_%"] / 100.0) ** (12.0 / L) - 1)
    m68.safe_save(rs5.round(2), "reale_rolling_5y_strategia.csv", index=False)
    summ = {
        "finestre": len(roll),
        "valore medio": roll["valore"].mean(), "valore mediano": roll["valore"].median(),
        "valore std": roll["valore"].std(), "valore min": roll["valore"].min(),
        "valore max": roll["valore"].max(),
        "IRR medio %": roll["IRR %"].mean(), "IRR mediano %": roll["IRR %"].median(),
        "IRR std %": roll["IRR %"].std(), "IRR min %": roll["IRR %"].min(),
        "IRR max %": roll["IRR %"].max(),
        "quota sotto il versato %": 100 * (roll["valore"] < roll["versato"]).mean(),
        "rendimento strategia medio 5a %": roll["rendimento_strategia_5a_%"].mean(),
        "tasse medie su 5a (EUR)": roll["tasse"].mean(),
        "costi medi su 5a (EUR)": roll["costi"].mean(),
    }
    print(f"\n=== Rolling {L} mesi con contributi: {len(roll)} finestre "
          f"({roll['inizio'].iloc[0].date()} -> {roll['fine'].iloc[-1].date()}) ===")
    print(f"  versato in ogni finestra: {roll['versato'].iloc[0]:,.0f} EUR")
    print(f"  valore finale: medio {summ['valore medio']:,.0f} | mediano {summ['valore mediano']:,.0f} | "
          f"dev.std {summ['valore std']:,.0f} | min {summ['valore min']:,.0f} | max {summ['valore max']:,.0f}")
    print(f"  IRR: medio {summ['IRR medio %']:.2f}% | mediano {summ['IRR mediano %']:.2f}% | "
          f"dev.std {summ['IRR std %']:.2f}% | min {summ['IRR min %']:.2f}% | max {summ['IRR max %']:.2f}%")
    print(f"  finestre che chiudono sotto il versato: {summ['quota sotto il versato %']:.1f}%")
    print("  percentili del valore finale:")
    for q in (0, 5, 25, 50, 75, 95, 100):
        print(f"    p{q:>3}: {roll['valore'].quantile(q/100):>10,.0f} EUR  "
              f"(IRR {roll['IRR %'].quantile(q/100):+.2f}%)")
    print(f"  rendimento della strategia a 5 anni (senza contributi): media "
          f"{summ['rendimento strategia medio 5a %']:.1f}%, mediana "
          f"{roll['rendimento_strategia_5a_%'].median():.1f}% (con 5 bps e senza tasse: media 101,6%)")
    print(f"  tasse medie per finestra {summ['tasse medie su 5a (EUR)']:,.0f} EUR | "
          f"costi medi {summ['costi medi su 5a (EUR)']:,.0f} EUR")
    worst = roll.nsmallest(3, "valore")[["inizio", "fine", "valore", "IRR %"]]
    best = roll.nlargest(3, "valore")[["inizio", "fine", "valore", "IRR %"]]
    print("\n  3 finestre peggiori:")
    print(worst.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print("  3 finestre migliori:")
    print(best.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    pd.DataFrame([summ]).to_csv("reale_rolling_sommario.csv", index=False)

    # ---------- 4) sensibilità al costo del prestito
    print("\n=== Sensibilità: costo del denaro (percorso 2007-04 -> oggi, con contributi) ===")
    i0 = int(np.searchsorted(dates, SPLICE))
    n = len(dates) - 1 - i0
    for br in (0.04, 0.05, 0.06, 0.07):
        nv, _, _ = simulate(i0, len(dates) - 1, W, R, a.initial, a.contrib, cost, a.tax, br,
                            rebal=rb_da(i0), rf=rf)
        x = irr_monthly(a.initial, a.contrib, n, nv[-1])
        print(f"  prestito {100*br:.0f}%: valore finale {nv[-1]:>12,.0f} | IRR {100*((1+x)**12-1):+.2f}%")


if __name__ == "__main__":
    main()
