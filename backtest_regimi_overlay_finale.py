"""
Tutto insieme: pesi guidati dal tasso reale, bond in EURO (EM710 o sintetico),
azioni SPX / value / growth, overlay di Bollinger 14 mesi 2 sigma sulla NAV.

  regola base      azioni fisse al 60%; il 40% restante fra oro e bond:
                     oro = 30% quando il reale e' 0%, -5 punti per punto di reale, minimo 10%
                     bond = 40% - oro
  azioni reattive  anche l'azionario scende col reale (60% -> 36% a reale 4%), e il peso
                     liberato va nelle obbligazioni, cosi' il totale resta 100%
                     variante morbida: 60% -> 45%

  bond: EM710 reale dal 2008-01, prima 10Y europeo sintetico (USA - 1 punto), sempre in euro;
        se il rendimento del decennale in euro e' sotto l'1%, il bond va a zero e il suo peso si
        ridistribuisce fra azioni e oro in proporzione (il totale resta 100%, il gross sale)
  azioni: mercato USA, mercato + 0,37 x HML (value), mercato - 0,37 x HML (growth), convertite in euro
        (0,37 = carico HML misurato sugli ETF veri IWD/IWF contro SPY, 2000-2026)
  oro: LBMA in dollari convertito in euro

Leva 1,5 su azioni e oro, bond a 1. Fiscalita' zero, costo 0,05% per operazione.

  python backtest_regimi_overlay_finale.py
"""
import numpy as np
import pandas as pd

import backtest_regimi_sharpe_1968 as m68
from backtest_regimi_sharpe_reale_confronto import bench_data
from backtest_regimi_overlay_em710 import bond_eur_sintetico, em710_reale
from backtest_regimi_overlay_eur import (bond_nei_rischi, carica_french, fx_monthly, mask_boll, serie_mensile,
                                         sim, stats)
from backtest_regimi_overlay_reale10y import pesi_da_reale, tasso_reale

SPREAD = 1.0        # il reale europeo e' quello americano meno 1 punto
HML_QUOTA = 0.37    # carico HML di un lato, misurato sugli ETF veri (IWD/IWF - SPY): 0,37
SOGLIA_BOND = 0.01  # sotto l'1% di rendimento il decennale in euro si ridistribuisce su azioni e oro


def pesi_reattivi(real, k_eq=0.06, eq_max=0.60, eq_min=0.35,
                  slope=0.05, gmax=0.30, gmin=0.10):
    """Azioni che scendono col reale; il peso liberato va nei bond, totale sempre 100%."""
    r = np.asarray(real, dtype=float)
    oro = np.clip(gmax - slope * r, gmin, gmax)
    azioni = np.clip(eq_max - k_eq * r, eq_min, eq_max)
    return np.column_stack([azioni, 1.0 - azioni - oro, oro])


def main():
    dates = pd.read_csv("ibrido_serie_sleeve.csv", index_col=0, parse_dates=True).index
    dates, ff, rf = carica_french(dates)
    BM = bench_data(dates)
    fx = fx_monthly(dates)
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0

    mkt = (ff["Mkt-RF"] + ff["RF"]).reindex(dates).fillna(0.0).to_numpy()
    hml = ff["HML"].reindex(dates).fillna(0.0).to_numpy()
    stili = {k: (1 + v) * fxr - 1 for k, v in
             (("SPX", mkt), ("value", mkt + HML_QUOTA * hml), ("growth", mkt - HML_QUOTA * hml))}
    oro = (1 + BM["GOLD"].to_numpy()) * fxr - 1

    b_sint, y_eur = bond_eur_sintetico(dates)
    b_em = em710_reale(dates).to_numpy()
    i_em = int(np.argmax(b_em != 0))      # primo mese con un rendimento EM710: servono due chiusure (da febbraio 2008)
    bond = b_em.copy()
    bond[:i_em] = b_sint[:i_em]
    cash_bond = y_eur.to_numpy() < SOGLIA_BOND      # rendimento di fine mese t -> pesi del mese t+1

    real_raw = tasso_reale(dates)
    ultimo_reale = real_raw.dropna()
    real_us = real_raw.fillna(real_raw.median()).to_numpy()

    regole = [("fisso 60/20/20", lambda r: np.tile([0.60, 0.20, 0.20], (len(r), 1))),
              ("reale USA", lambda r: pesi_da_reale(r, slope=0.05, gmax=0.30, gmin=0.10)),
              ("reale euro", lambda r: pesi_da_reale(r - SPREAD, slope=0.05, gmax=0.30, gmin=0.10)),
              ("reale USA agg.", lambda r: pesi_da_reale(r, slope=0.07, gmax=0.35, gmin=0.05)),
              ("reale + azioni reattive",
               lambda r: pesi_reattivi(r, k_eq=0.06, eq_min=0.35)),
              ("reattive morbide", lambda r: pesi_reattivi(r, k_eq=0.0375, eq_min=0.45)),
              ("reattive agg.",
               lambda r: pesi_reattivi(r, k_eq=0.07, eq_min=0.35, slope=0.07, gmax=0.35, gmin=0.05))]

    rows = []
    roll = {}
    att = cash_bond & (dates >= pd.Timestamp("1969-07-31"))
    print(f"overlay: Bollinger 14 mesi 2 sigma, pavimento 35% | ultimo reale disponibile "
          f"{ultimo_reale.iloc[-1]:+.2f}% ({ultimo_reale.index[-1].date()})")
    print(f"bond ridistribuito sotto l'1%: {int(att.sum())} mesi su {int((dates >= pd.Timestamp('1969-07-31')).sum())} "
          f"({100*att.sum()/max(int((dates >= pd.Timestamp('1969-07-31')).sum()), 1):.0f}%), "
          f"rendimento euro oggi {100*y_eur.iloc[-1]:.2f}% -> "
          f"bond {'nei rischi' if cash_bond[-1] else 'investito'}")
    for stile in stili:
        R = np.column_stack([stili[stile], bond, oro])
        for nome, fn in regole:
            pesi = bond_nei_rischi(fn(real_us), cash_bond)
            W = pesi * np.array([1.5, 1.0, 1.5])
            nv, r, ex = sim(W, R, rf)
            e = mask_boll(np.concatenate([[1.0], np.cumprod(1 + r)]))
            nv_ov, r_ov, ex_ov = sim(W * e[:, None], R, rf)
            roll[f"{stile} | {nome}"] = serie_mensile(r_ov, dates)
            st = stats(r_ov, dates, ex_ov, nv_ov)
            rows.append({"azioni": stile, "regola": nome, "overlay": "si", **st,
                         "azioni espos.": 100 * W[:, 0].mean(),
                         "bond espos.": 100 * W[:, 1].mean(),
                         "oro espos.": 100 * W[:, 2].mean()})
            print(f"  {stile:7s} {nome:24s} CAGR {st['CAGR %']:5.2f}% vol {st['vol %']:5.2f}% "
                  f"Sharpe {st['Sharpe']:.2f} DD {st['max DD %']:6.1f}% | "
                  f"az {100*W[:,0].mean():4.1f}% bond {100*W[:,1].mean():4.1f}% "
                  f"oro {100*W[:,2].mean():4.1f}%")
            if nome == "reale + azioni reattive":      # contributo dell'overlay
                st0 = stats(r, dates, ex, nv)
                roll[f"{stile} | {nome} (senza overlay)"] = serie_mensile(r, dates)
                rows.append({"azioni": stile, "regola": nome + " (senza overlay)", "overlay": "no",
                             **st0, "azioni espos.": 100 * W[:, 0].mean(),
                             "bond espos.": 100 * W[:, 1].mean(), "oro espos.": 100 * W[:, 2].mean()})

    df = pd.DataFrame(rows)
    m68.safe_save(df.round(2), "overlay_finale.csv", index=False)
    m68.salva_rolling(roll, "overlay_finale", 60,
                      stampa=[k for k in roll if k.endswith(("| fisso 60/20/20", "| reale + azioni reattive"))])
    cols = ["azioni", "regola", "overlay", "CAGR %", "vol %", "Sharpe", "max DD %",
            "CAGR 69-89", "CAGR 90-06", "CAGR 07-26", "DD 69-89", "DD 90-06", "DD 07-26",
            "azioni espos.", "bond espos.", "oro espos."]
    print("\n=== riepilogo (bond in euro, 1969-2026) ===")
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:8.2f}"))

    print("\n=== solo la differenza: azioni fisse contro azioni reattive ===")
    for stile in stili:
        d = df[df.azioni == stile].set_index("regola")
        for a, b in (("reale USA", "reale + azioni reattive"),
                     ("reale USA", "reattive morbide"),
                     ("reale USA agg.", "reattive agg.")):
            if a in d.index and b in d.index:
                x, y = d.loc[a], d.loc[b]
                print(f"  {stile:7s} {a:15s} -> {b:24s} CAGR {y['CAGR %']-x['CAGR %']:+5.2f} | "
                      f"Sharpe {y['Sharpe']-x['Sharpe']:+5.2f} | DD {y['max DD %']-x['max DD %']:+6.1f}")


if __name__ == "__main__":
    main()
