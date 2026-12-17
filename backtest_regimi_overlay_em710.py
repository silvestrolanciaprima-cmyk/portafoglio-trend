"""
Bond in EURO (EM710, Amundi Euro Government Bond 7-10Y) e azioni SPX / value / growth.

  - bond euro reale: EM710.MI (Borsa Italiana, EUR, accumulazione) dal 2008-01;
  - bond euro sintetico per la storia precedente: Treasury 10Y USA meno 1 punto (ipotesi),
    stessa meccanica di un'obbligazione alla pari che invecchia di un mese, ma SENZA rischio
    cambio (e' gia' in euro);
  - azioni: mercato USA (SPX), value = mercato + 0,37 x HML, growth = mercato - 0,37 x HML (0,37 = carico
    HML misurato sugli ETF veri IWD/IWF contro SPY, 2000-2026; HML pieno lo sovrastima), in euro;
  - oro: LBMA in dollari convertito in euro.

Leva 1,5 su azioni e oro, bond a leva 1. Fiscalita' zero, costo 0,05% per operazione,
overlay Bollinger 14 mesi 2 sigma sulla NAV (100% sopra la media, 35% sulla banda inferiore).

  python backtest_regimi_overlay_em710.py
"""
import os

import numpy as np
import pandas as pd

import backtest_regimi_sharpe_1968 as m68
from backtest_regimi_sharpe_reale_confronto import bench_data
from backtest_regimi_sharpe_reale_tutte import metrics
from backtest_regimi_overlay_eur import carica_french, fx_monthly, mask_boll, serie_mensile, sim, stats

EM_PATH = os.path.join("dati_lunghi", "em710.csv")
SPREAD_EUR = 1.0        # ipotesi: rendimento 10Y europeo = 10Y USA - 1 punto
HML_QUOTA = 0.37        # value = mercato + 0,37 x HML, growth = mercato - 0,37 x HML (carico misurato sugli ETF)
MIX = ((60, 20, 20), (50, 20, 30))


def prezzo(y, n, c):
    """Prezzo di un'obbligazione; accetta rendimenti negativi (Bund 2019-2021)."""
    if abs(y) < 1e-9:
        return 1.0 + c * n
    disc = (1 + y) ** n
    return c / y * (1 - 1 / disc) + 1 / disc


def bond_eur_sintetico(dates):
    """Rendimenti mensili di un 10Y europeo sintetico, gia' in euro (nessun effetto cambio)."""
    y_us = pd.read_csv(os.path.join("dati_lunghi", "ust10y_monthly.csv"),
                       index_col=0, parse_dates=True).iloc[:, 0]
    y = ((y_us * 100.0 - SPREAD_EUR) / 100.0).reindex(dates).ffill()
    out = np.zeros(len(dates))
    for i in range(1, len(dates)):
        y0, y1 = y.iloc[i - 1], y.iloc[i]
        out[i] = prezzo(y1, 10 - 1 / 12, y0) + y0 / 12.0 - 1.0
    return out, y


def em710_reale(dates):
    """Rendimenti mensili di EM710 (EUR, accumulazione) dalle chiusure di fine mese."""
    if os.path.exists(EM_PATH):
        px = pd.read_csv(EM_PATH, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        import yfinance as yf
        d = yf.download("EM710.MI", start="2008-01-01", progress=False, auto_adjust=True)["Close"]
        d = d.iloc[:, 0] if isinstance(d, pd.DataFrame) else d
        px = d.dropna().resample("ME").last()
        px.rename("em710").to_csv(EM_PATH)
    return px.reindex(dates).ffill().pct_change().fillna(0.0)


def stats_breve(r, dates, ex, nv, start):
    """Statistiche sul solo periodo indicato (niente sottoperiodi)."""
    rs = pd.Series(r, index=dates[1:1 + len(r)])
    rs = rs[rs.index >= pd.Timestamp(start)]
    out = {**metrics(rs)}
    yr = len(rs) / 12.0
    avg = pd.Series(nv, index=dates[1:1 + len(nv)]).loc[rs.index].mean()
    out["costi %/anno"] = 100 * ex["costi"] / yr / avg
    return out


def main():
    dates = pd.read_csv("ibrido_serie_sleeve.csv", index_col=0, parse_dates=True).index
    dates, ff, rf = carica_french(dates)
    BM = bench_data(dates)
    fx = fx_monthly(dates)
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0

    mkt = (ff["Mkt-RF"] + ff["RF"]).reindex(dates).fillna(0.0).to_numpy()
    hml = ff["HML"].reindex(dates).fillna(0.0).to_numpy()
    stili = {"SPX": mkt, "value": mkt + HML_QUOTA * hml, "growth": mkt - HML_QUOTA * hml}
    stili = {k: (1 + v) * fxr - 1 for k, v in stili.items()}         # in euro
    oro = (1 + BM["GOLD"].to_numpy()) * fxr - 1

    b_sint, y_eur = bond_eur_sintetico(dates)
    b_em = em710_reale(dates).to_numpy()
    i_em = int(np.argmax(b_em != 0))      # primo mese con un rendimento EM710: servono due chiusure (da febbraio 2008)
    b_mix = b_em.copy()
    b_mix[:i_em] = b_sint[:i_em]                                     # sintetico prima del 2008

    print(f"bond euro sintetico: 10Y da {y_eur.min()*100:.2f}% a {y_eur.max()*100:.2f}% "
          f"(media {y_eur.mean()*100:.2f}%) | EM710 reale da {dates[i_em].date()}")
    ov = np.arange(len(dates)) >= i_em
    corr = float(np.corrcoef(b_sint[ov], b_em[ov])[0, 1])
    cag = {k: 100 * (np.prod(1 + v[ov]) ** (12 / ov.sum()) - 1) for k, v in
           (("sintetico", b_sint), ("EM710", b_em))}
    print(f"validazione 2008-2026: correlazione mensile {corr:.3f} | "
          f"CAGR sintetico {cag['sintetico']:.2f}% vs EM710 {cag['EM710']:.2f}% "
          f"({cag['sintetico'] - cag['EM710']:+.2f} punti)")

    def prova(stile, bond, mix, start="1969-07-31", breve=False):
        eq, bd, gd = np.array(mix) / 100.0
        R = np.column_stack([stili[stile], bond, oro])
        W = np.tile(np.array([eq * 1.5, bd, gd * 1.5]), (len(dates), 1))
        nv, r, ex = sim(W, R, rf)
        e = mask_boll(np.concatenate([[1.0], np.cumprod(1 + r)]))
        nv, r, ex = sim(W * e[:, None], R, rf)
        st = stats_breve(r, dates, ex, nv, start) if breve else stats(r, dates, ex, nv, start)
        return st, r

    rows = []
    roll = {}
    print("\n=== 1969-2026, bond in euro (sintetico fino al 2008, poi EM710) ===")
    for stile in stili:
        for mix in MIX:
            st, r_ = prova(stile, b_mix, mix)
            roll[f"{stile} {'/'.join(map(str, mix))} bond euro"] = serie_mensile(r_, dates)
            rows.append({"campione": "1969-2026", "azioni": stile, "bond": "euro",
                         "mix": "/".join(map(str, mix)), **st})
            print(f"  {stile:7s} {'/'.join(map(str, mix))} -> CAGR {st['CAGR %']:5.2f}% "
                  f"vol {st['vol %']:5.2f}% Sharpe {st['Sharpe']:.2f} DD {st['max DD %']:6.1f}%")

    print("\n=== 2008-2026: EM710 reale contro sintetico (mix 60/20/20) ===")
    for stile in stili:
        for nome, bond in (("EM710", b_em), ("sintetico", b_sint)):
            st, _ = prova(stile, bond, (60, 20, 20), start="2008-02-28", breve=True)
            rows.append({"campione": "2008-2026", "azioni": stile, "bond": nome,
                         "mix": "60/20/20", **st})
            print(f"  {stile:7s} {nome:9s} -> CAGR {st['CAGR %']:5.2f}% Sharpe {st['Sharpe']:.2f} "
                  f"DD {st['max DD %']:6.1f}%")

    print("\n=== 1969-2026: bond USA (riferimento delle analisi precedenti) ===")
    for stile in stili:
        st, r_ = prova(stile, BM["BOND"].to_numpy(), (60, 20, 20))
        roll[f"{stile} 60/20/20 bond USA"] = serie_mensile(r_, dates)
        rows.append({"campione": "1969-2026", "azioni": stile, "bond": "USA",
                     "mix": "60/20/20", **st})
        print(f"  {stile:7s} USA       -> CAGR {st['CAGR %']:5.2f}% Sharpe {st['Sharpe']:.2f} "
              f"DD {st['max DD %']:6.1f}%")

    df = pd.DataFrame(rows)
    m68.safe_save(df.round(2), "overlay_em710.csv", index=False)
    m68.salva_rolling(roll, "overlay_em710", 60, stampa=[k for k in roll if k.startswith(tuple(f"{x} 60/20/20" for x in stili))])
    cols = ["campione", "azioni", "bond", "mix", "CAGR %", "vol %", "Sharpe", "max DD %",
            "CAGR 69-89", "CAGR 90-06", "CAGR 07-26", "DD 69-89", "DD 90-06", "DD 07-26"]
    print("\n=== riepilogo ===")
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:8.2f}"))


if __name__ == "__main__":
    main()
