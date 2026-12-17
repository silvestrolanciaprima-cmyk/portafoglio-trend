"""
Quanto oro e quanto bond, in funzione del rendimento REALE a 10 anni.

Tasso reale = rendimento nominale del Treasury 10Y (fine mese) meno l'inflazione CPI media
degli ultimi FINESTRA mesi (proxy delle attese, disponibile dal 1968; i TIPS esistono solo
nel 1997).
Al posto della media sono state provate le aspettative adattive (EMA dell'inflazione a 12
mesi, emivite 3-120): sono piu' fedeli alla serie Cleveland REAINTRATREARAT10Y (RMSE 1,22
-> 0,96-0,98 punti, correlazione 0,80 -> 0,89-0,92) ma rendono meno, e la migliore (18-24
mesi) chiude a 11,10% contro 11,27% di CAGR sull'overlay (12,46% contro 12,85% su
portafoglio_trend). Anche la griglia delle finestre 12-180 mesi conferma la media a 60:
altopiano 54-72 tutte entro 0,06 punti dal massimo, e la 60 e' seconda su 29 (la 63 pareggia).
Il valore del mese t e' noto a fine mese t e decide i pesi del mese t+1: nessun look-ahead.

Regola: azioni fisse al 60%; il restante 40% si divide fra oro e bond in base al tasso reale.
  oro  = 30% quando il reale e' 0%, scende di 5 punti per ogni punto di reale in piu',
         con pavimento al 10%;
  bond = 40% - oro.
Quindi reale 0% -> 10% bond; reale +2% -> 20%; reale +4% -> 30%.

Confronto con pesi fissi, tutto in EURO, fiscalita' zero, overlay Bollinger 14 mesi 2 sigma.

  python backtest_regimi_overlay_reale10y.py
"""
import os
from io import StringIO

import numpy as np
import pandas as pd
import requests

import backtest_regimi_sharpe_1968 as m68
from backtest_regimi_sharpe_reale_confronto import bench_data
from backtest_regimi_overlay_em710 import bond_eur_sintetico
from backtest_regimi_overlay_eur import (SOGLIA_BOND, bond_nei_rischi, carica_french, fx_monthly, mask_boll,
                                         serie_mensile, sim, stats)

FINESTRA = 60   # mesi di inflazione media usati come proxy delle aspettative
REALE_PATH = os.path.join("dati_lunghi", "reale10y.csv")
REALE2Y_PATH = os.path.join("dati_lunghi", "reale2y.csv")
INFL_PATH = os.path.join("dati_lunghi", "inflazione12m.csv")


def inflazione12m(refresh=False):
    """Inflazione CPI a 12 mesi in punti percentuali: dalla cache, o da FRED se manca o se
    refresh=True (FRED a volte va in timeout)."""
    if os.path.exists(INFL_PATH) and not refresh:
        s = pd.read_csv(INFL_PATH, index_col=0, parse_dates=True).iloc[:, 0]
        return s[~s.index.duplicated(keep="last")].sort_index()

    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    txt = None
    for _ in range(4):          # FRED a volte va in timeout
        try:
            r = s.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL", timeout=120)
            if r.status_code == 200 and len(r.text) > 1000:
                txt = r.text
                break
        except Exception:
            pass
    if txt is None:
        raise RuntimeError("CPI non scaricabile da FRED (e nessuna cache): riprova con la rete attiva")
    c = pd.read_csv(StringIO(txt))
    c.columns = ["d", "v"]
    c["d"] = pd.to_datetime(c["d"], errors="coerce")
    c["v"] = pd.to_numeric(c["v"], errors="coerce")
    cpi = c.set_index("d")["v"].resample("ME").last()
    # mesi singoli non pubblicati (es. ottobre 2025): interpolati, altrimenti il pct_change a 12
    # mesi propaga NaN per un anno
    buchi = int(cpi.isna().sum())
    if buchi:
        cpi = cpi.interpolate(limit=3, limit_area="inside")
        print(f"CPI: {buchi} mesi mancanti, interpolati ({int(cpi.isna().sum())} restano vuoti)")
    infl = (cpi.pct_change(12) * 100).rename("inflazione12m")
    infl.to_csv(INFL_PATH)
    return infl


def tasso_reale(dates, refresh=False):
    """Rendimento reale 10Y in punti percentuali, sui mesi di `dates`.
    Nominale 10Y meno l'inflazione media degli ultimi FINESTRA mesi. Solo dati passati,
    quindi nessun look-ahead."""
    if os.path.exists(REALE_PATH) and not refresh:
        return pd.read_csv(REALE_PATH, index_col=0, parse_dates=True).iloc[:, 0].reindex(dates)

    nom = pd.read_csv(os.path.join("dati_lunghi", "ust10y_monthly.csv"),
                      index_col=0, parse_dates=True).iloc[:, 0] * 100.0
    attese = inflazione12m(refresh=refresh).rolling(FINESTRA).mean().reindex(nom.index)
    real = (nom - attese).dropna()
    if real.index.max() < nom.index.max() - pd.Timedelta(days=40):
        print(f"ATTENZIONE: tasso reale fermo a {real.index.max().date()}, "
              f"gli ultimi mesi usano il valore mediano")
    real.rename("reale10y").to_csv(REALE_PATH)
    print(f"tasso reale 10Y (attese = inflazione 12m, media {FINESTRA} mesi): "
          f"{real.index.min().date()} -> {real.index.max().date()} | "
          f"min {real.min():.2f}% mediana {real.median():.2f}% max {real.max():.2f}%")
    for dt in ("1969-12-31", "1981-09-30", "1990-06-30", "2000-12-31", "2013-12-31",
               "2020-08-31", "2022-10-31", "2026-10-31"):
        t = pd.Timestamp(dt)
        print(f"  {dt}: nominale {nom.asof(t):5.2f}% | attese {attese.asof(t):5.2f}% | "
              f"reale {real.asof(t):6.2f}%")
    return real.reindex(dates)


def inflazione5y(dates):
    """Inflazione media dei 60 mesi precedenti, in punti percentuali, dalla cache del CPI a 12 mesi."""
    infl = pd.read_csv(INFL_PATH, index_col=0, parse_dates=True).iloc[:, 0]
    infl = infl[~infl.index.duplicated(keep="last")].sort_index()
    return infl.rolling(60).mean().reindex(dates)


def tasso_reale_2y(dates, refresh=False):
    """Reale a 2 anni: Treasury 2 anni (dati_lunghi/ust2y_monthly.csv) meno l'inflazione media a 5 anni.
    Stessa meccanica del reale a 10 anni, ma il 2 anni segue il tasso di policy: e' piu' volatile."""
    if os.path.exists(REALE2Y_PATH) and not refresh:
        return pd.read_csv(REALE2Y_PATH, index_col=0, parse_dates=True).iloc[:, 0].reindex(dates)
    nom = pd.read_csv(os.path.join("dati_lunghi", "ust2y_monthly.csv"),
                      index_col=0, parse_dates=True).iloc[:, 0] * 100.0
    real = (nom - inflazione5y(nom.index)).dropna()
    real.rename("reale2y").to_csv(REALE2Y_PATH)
    print(f"tasso reale 2 anni: {real.index.min().date()} -> {real.index.max().date()} | "
          f"min {real.min():.2f}% mediana {real.median():.2f}% max {real.max():.2f}%")
    return real.reindex(dates)


def pesi_da_reale(real, slope=0.05, gmax=0.30, gmin=0.10, eq=0.60, tot=0.40):
    """Matrice pesi (azionario, bond, oro) senza leva, mese per mese."""
    r = np.asarray(real, dtype=float)
    oro = np.clip(gmax - slope * r, gmin, gmax)
    bond = tot - oro
    return np.column_stack([np.full(len(r), eq), bond, oro])


def run(pesi, R, rf, overlay=True):
    """Simulazione con leva 1,5 su mercato e oro (bond a 1)."""
    W = np.asarray(pesi, dtype=float) * np.array([1.5, 1.0, 1.5])
    nv, r, ex = sim(W, R, rf)
    if not overlay:
        return nv, r, ex, np.ones(len(nv))
    e = mask_boll(np.concatenate([[1.0], np.cumprod(1 + r)]))
    nv, r, ex = sim(W * e[:, None], R, rf)
    return nv, r, ex, e


def main():
    dates = pd.read_csv("ibrido_serie_sleeve.csv", index_col=0, parse_dates=True).index
    dates, ff, rf = carica_french(dates)
    BM = bench_data(dates)
    fx = fx_monthly(dates)
    real = tasso_reale(dates)

    R = BM[["MKT", "BOND", "GOLD"]].to_numpy()
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0
    R = (1 + R) * fxr[:, None] - 1

    r_sm = real.rolling(12).mean()
    casi = [("fisso 60/20/20", np.tile([0.60, 0.20, 0.20], (len(dates), 1))),
            ("fisso 50/20/30", np.tile([0.50, 0.20, 0.30], (len(dates), 1))),
            ("fisso 60/10/30", np.tile([0.60, 0.10, 0.30], (len(dates), 1))),
            ("reale: 30->10 oro", pesi_da_reale(real.fillna(real.median()))),
            ("reale smussato 12m", pesi_da_reale(r_sm.fillna(real.median()))),
            ("reale: 35->5 oro", pesi_da_reale(real.fillna(real.median()), slope=0.07, gmax=0.35, gmin=0.05))]

    rows = []
    roll = {}
    _, y_eur = bond_eur_sintetico(dates)          # rendimento 10Y in euro: segnale del bond-in-cash
    cash_bond = y_eur.to_numpy() < SOGLIA_BOND
    print(f"bond nei rischi sotto l'1%: {int(cash_bond.sum())} mesi su {len(dates)} "
          f"({100*cash_bond.mean():.0f}%)")
    for lab, pesi in casi:
        pesi = bond_nei_rischi(pesi, cash_bond)
        for ov in (True, False):
            nv, r, ex, e = run(pesi, R, rf, overlay=ov)
            st = stats(r, dates, ex, nv)
            roll[f"{lab} | overlay {'si' if ov else 'no'}"] = serie_mensile(r, dates)
            w_eff = pesi * np.array([1.5, 1.0, 1.5])
            rows.append({"regola": lab, "overlay": "si" if ov else "no", **st,
                         "oro espos. %": 100 * w_eff[:, 2].mean(),
                         "bond espos. %": 100 * w_eff[:, 1].mean(),
                         "gross medio %": 100 * w_eff.sum(axis=1).mean(),
                         "esposizione overlay": float(e.mean())})
            if ov:
                print(f"  {lab:22s} CAGR {st['CAGR %']:5.2f}% vol {st['vol %']:5.2f}% "
                      f"Sharpe {st['Sharpe']:.2f} DD {st['max DD %']:6.1f}% | "
                      f"oro {100*w_eff[:,2].mean():4.1f}% bond {100*w_eff[:,1].mean():4.1f}%")

    df = pd.DataFrame(rows)
    m68.safe_save(df.round(2), "overlay_reale10y.csv", index=False)
    m68.salva_rolling(roll, "overlay_reale10y", 60, stampa=[k for k in roll if k.endswith("overlay si")])
    cols = ["regola", "overlay", "CAGR %", "vol %", "Sharpe", "max DD %", "costi %/anno",
            "CAGR 69-89", "CAGR 90-06", "CAGR 07-26", "DD 69-89", "DD 90-06", "DD 07-26",
            "oro espos. %", "bond espos. %", "gross medio %"]
    print("\n=== risultati (in euro, con e senza overlay) ===")
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:8.2f}"))

    # --- rendimento per fascia di tasso reale: la logica e' sostenuta dai dati?
    tag = pd.cut(real, [-np.inf, -2, 0, 2, 4, np.inf],
                 labels=["< -2%", "-2/0%", "0/2%", "2/4%", "> 4%"])
    print("\n=== rendimento annuo medio per fascia di tasso reale (euro, 1969-2026) ===")
    tbl = []
    for b in tag.cat.categories:
        m = (tag == b).to_numpy() & (dates >= pd.Timestamp("1969-07-31"))
        if m.sum() < 12:
            continue
        tbl.append({"fascia": b, "mesi": int(m.sum()),
                    "azioni": 100 * (np.prod(1 + R[m, 0]) ** (12 / m.sum()) - 1),
                    "bond": 100 * (np.prod(1 + R[m, 1]) ** (12 / m.sum()) - 1),
                    "oro": 100 * (np.prod(1 + R[m, 2]) ** (12 / m.sum()) - 1)})
    print(pd.DataFrame(tbl).to_string(index=False, float_format=lambda v: f"{v:8.2f}"))

    print("\n=== pesi impliciti dalla regola (senza leva; con leva 1,5 oro e azioni x1,5) ===")
    for rv in (-2, -1, 0, 1, 2, 3, 4, 5):
        p = pesi_da_reale(np.array([rv]))[0]
        print(f"  reale {rv:+d}% -> azioni {100*p[0]:.0f}% bond {100*p[1]:.0f}% oro {100*p[2]:.0f}%")


if __name__ == "__main__":
    main()
