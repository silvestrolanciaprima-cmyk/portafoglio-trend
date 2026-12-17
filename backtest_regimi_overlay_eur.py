"""
Portafoglio mercato/bond/oro a leva 1,5x (fiscalita' zero, mini futures) in EURO,
con overlay di bande di Bollinger sulla NAV per ridurre il drawdown.

Pesi testati: 15 combinazioni di mercato (S&P), Treasury 10Y e oro. Leva 1,5 su mercato e oro,
bond a leva 1. Costo 0,05% per operazione, nessuna imposta.

Cambio EUR/USD (dollari per euro), tutto su chiusure di fine mese:
  - 1999-01 in poi: cambio reale (serie giornaliera della Fed, chiusura di fine mese);
  - 1971-1998: forma mensile dall'indice del dollaro invertito (DXY), con la deriva corretta
    perche' il livello coincida con quello implicito dal marco tedesco. Il DXY da solo
    sottostima l'apprezzamento dell'euro di circa 2 punti all'anno, perche' il paniere
    contiene anche yen e sterlina;
  - 1968-1970: cambi fissi di Bretton Woods, con la rivalutazione del marco dell'ottobre 1969.

Overlay: bande di Bollinger 14 mesi, 2 sigma, sulla NAV del portafoglio senza overlay.
Esposizione 100% sopra la media mobile, poi lineare fino al 35% sulla banda inferiore.
Il segnale al mese t usa solo dati fino a t (nessun look-ahead) e si applica al mese t+1.

  python backtest_regimi_overlay_eur.py
"""
import os
from io import StringIO

import numpy as np
import pandas as pd
import requests

import backtest_regimi_sharpe_1968 as m68
from backtest_regimi_sharpe_reale import ultimo_mese_disponibile
from backtest_regimi_sharpe_reale_confronto import bench_data
from backtest_regimi_sharpe_reale_fiscale import simulate_pol
from backtest_regimi_sharpe_reale_tutte import INITIAL, metrics

COST = 0.0005          # mini futures: spread + commissione per operazione
SPREAD_BORROW = 0.01   # il prestito costa il T-bill + 1 punto, mese per mese: coerente col cash che rende rf
SOGLIA_BOND = 0.01     # sotto l'1% di rendimento del decennale in euro la quota bond va in cash
K, M, LO = 14, 2.0, 0.35
FXPATH = os.path.join("cache", "fx_monthly.csv")

PESI = [(60, 20, 20), (65, 15, 20), (70, 10, 20), (70, 20, 10), (75, 15, 10), (80, 10, 10),
        (60, 30, 10), (60, 10, 30), (55, 25, 20), (50, 30, 20), (50, 20, 30), (50, 10, 40),
        (45, 15, 40), (40, 40, 20), (40, 20, 40)]

# livello EUR/USD implicito dal marco tedesco (1,95583 marchi per euro) nel 1971-01 e nel 1998-12
ANCORA_DEM = {pd.Timestamp("1971-01-31"): 1.95583 / 3.66,
              pd.Timestamp("1998-12-31"): 1.95583 / 1.673}
BW = {False: 4.00, True: 3.66}      # marchi per dollaro prima / dopo la rivalutazione dell'ottobre 1969
RIVALUTAZIONE = pd.Timestamp("1969-10-01")


def _leggi_fred(session):
    """EUR/USD giornaliero della Fed, ridotto a chiusure di fine mese."""
    r = session.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXUSEU", timeout=120)
    r.raise_for_status()
    d = pd.read_csv(StringIO(r.text))
    d.columns = ["d", "v"]
    d["d"] = pd.to_datetime(d["d"], errors="coerce")
    d["v"] = pd.to_numeric(d["v"], errors="coerce")
    return d.dropna().set_index("d")["v"].resample("ME").last().dropna()


def fx_monthly(dates, refresh=False):
    """EUR/USD mensile (dollari per euro) sulle stesse chiusure di fine mese dei prezzi."""
    if os.path.exists(FXPATH) and not refresh:
        fx = pd.read_csv(FXPATH, index_col=0, parse_dates=True).iloc[:, 0]
        return fx.reindex(dates).ffill().bfill()

    import yfinance as yf
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    reale = _leggi_fred(s)                       # 1999-01 in poi
    dxy = yf.download("DX-Y.NYB", start="1970-01-01", progress=False, auto_adjust=False)["Close"]
    dxy = (dxy.iloc[:, 0] if isinstance(dxy, pd.DataFrame) else dxy)
    dxy = dxy.dropna().resample("ME").last()

    a = reale.index[0]
    logd = np.log(dxy)
    # EUR/USD implicito dal DXY: 1,17 * DXY(a)/DXY(t), poi corretto di una deriva lineare
    implicito = np.log(reale[a]) - (logd - logd.asof(a))
    t0 = min(ANCORA_DEM)
    deriva = (np.log(ANCORA_DEM[t0]) - implicito.asof(t0)) * 365.25 / (a - t0).days
    anni = np.array([(a - t).days / 365.25 for t in implicito.index])
    pre = np.exp(implicito + deriva * anni)
    pre = pre[pre.index < a]

    # Bretton Woods: cambio fisso, con la rivalutazione del marco dell'ottobre 1969
    bw = (dates < pd.Timestamp("1971-01-01"))
    riveduto = (dates >= RIVALUTAZIONE)
    prima = pd.Series(1.95583 / np.array([BW[bool(x)] for x in riveduto[bw]]), index=dates[bw])

    fx = pd.concat([prima, pre, reale]).sort_index()
    fx = fx[~fx.index.duplicated(keep="last")]      # nessuna data doppia (sovrapposizione 1970 Bretton Woods / DXY)
    os.makedirs("cache", exist_ok=True)
    fx.rename("eurusd").to_csv(FXPATH)

    ch = np.log(fx).diff().dropna()
    dx = -np.log(dxy).diff().reindex(ch.index)
    m = ch.index >= pd.Timestamp("1999-02-01")
    print(f"cambio: {fx.index.min().date()} -> {fx.index.max().date()} | correlazione mensile "
          f"DXY invertito / EURUSD reale (1999+): {ch[m].corr(dx[m]):.3f}")
    print(f"  EUR/USD: 1971-01 {fx.asof(min(ANCORA_DEM)):.3f} (marco {ANCORA_DEM[min(ANCORA_DEM)]:.3f}), "
          f"1998-12 {fx.asof(max(ANCORA_DEM)):.3f} (marco {ANCORA_DEM[max(ANCORA_DEM)]:.3f}), "
          f"1999-01 {reale[a]:.3f}")
    return fx.reindex(dates).ffill().bfill()


def mask_boll(idx, k=K, m=M, lo=LO):
    """Esposizione per mese: 1 sopra la media, lineare fino a `lo` sulla banda inferiore."""
    sr = pd.Series(idx)
    mid = sr.rolling(k).mean().to_numpy()
    sd = sr.rolling(k).std().to_numpy()
    ok = ~np.isnan(mid) & (sd > 0)
    z = np.where(ok, (idx - np.nan_to_num(mid)) / np.where(ok, sd, 1.0), 0.0)
    return np.where(z >= 0, 1.0, np.clip(1 - (1 - lo) * (-z / m), lo, 1.0))


def sim(W, R, rf):
    """W[t] vale per R[t+1]. Cash positivo al T-bill (rf) e cash negativo (leva) a rf + 1 punto:
    prima il prestito costava il 4% fisso anche quando il cash rendeva il 16%."""
    borrow = np.asarray(rf, dtype=float) + SPREAD_BORROW
    nv, ex = simulate_pol(0, len(W) - 1, W, R, 0.0, COST, 0.0, borrow, 0.0, 0.0, 0.0, None, rf)
    nv = np.array(nv)
    r = np.diff(np.concatenate([[INITIAL], nv])) / np.concatenate([[INITIAL], nv[:-1]])
    return nv, r, ex


def bond_nei_rischi(pesi, cond):
    """Nei mesi in cui `cond` e' vero il bond va a zero e il suo peso si ridistribuisce fra azioni e oro
    in proporzione ai loro pesi, lasciando il totale a 100% (il gross sale, perche' azioni e oro sono
    a leva 1,5 e il bond a 1). Cond = rendimento del decennale in euro sotto la soglia, noto a fine mese
    e valido per il mese dopo."""
    p = np.array(pesi, dtype=float, copy=True)
    m = np.asarray(cond, dtype=bool)
    if m.any():
        az, oro = p[m, 0].copy(), p[m, 2].copy()
        somma = az + oro
        k = 1.0 + p[m, 1] / np.where(somma > 1e-12, somma, 1.0)
        p[m, 0] = az * k
        p[m, 2] = oro * k
        p[m, 1] = 0.0
    return p


def stats(r, dates, ex, nv, start="1969-07-31"):
    """Statistiche da luglio 1969 (12 mesi di rodaggio) piu' i tre sottoperiodi."""
    rs = pd.Series(r, index=dates[1:1 + len(r)])
    rs = rs[rs.index >= pd.Timestamp(start)]
    out = {**metrics(rs)}
    yr = len(rs) / 12.0
    avg = pd.Series(nv, index=dates[1:1 + len(nv)]).loc[rs.index].mean()
    out["costi %/anno"] = 100 * ex["costi"] / yr / avg
    for lab, a, b in (("69-89", "1969-07-31", "1989-12-31"), ("90-06", "1990-01-01", "2006-12-31"),
                      ("07-26", "2007-01-01", "2026-12-31")):
        x = rs[(rs.index >= pd.Timestamp(a)) & (rs.index <= pd.Timestamp(b))]
        out["CAGR " + lab] = metrics(x)["CAGR %"]
        out["DD " + lab] = metrics(x)["max DD %"]
    return out


def carica_french(dates):
    """Fattori French allineati a `dates`. French (e oro/bond) pubblicano con 1-2 mesi di ritardo: `dates`
    viene tagliato all'ultimo mese con tutti i dati (prima i mesi mancanti diventavano rendimento 0).
    Ritorna (dates, ff, rf): ff in frazioni (french_monthly divide gia' per 100); rf = tasso ANNUO del cash
    = RF mensile x 12, perche' simulate_pol divide per 12 (prima: RF /100 una seconda volta, cash ~0)."""
    ultimo, ff = ultimo_mese_disponibile()      # ultimo mese con French, Treasury 10Y e oro tutti disponibili
    if dates[-1] > ultimo:
        print(f"Dati completi fino al {ultimo.date()}: taglio le serie ({int((dates > ultimo).sum())} mesi in meno)")
        dates = dates[dates <= ultimo]
    if ff[["Mkt-RF", "RF", "HML"]].reindex(dates).isna().any().any():
        raise SystemExit("French: mancano mesi all'interno del campione")
    rf = ff["RF"].reindex(dates).to_numpy() * 12.0
    return dates, ff, rf


def serie_mensile(r, dates, start="1969-07-31"):
    """Rendimenti mensili di sim() come Series con la loro data (dal 1969-07, dopo il rodaggio)."""
    rs = pd.Series(r, index=dates[1:1 + len(r)])
    return rs[rs.index >= pd.Timestamp(start)]


def main():
    dates = pd.read_csv("ibrido_serie_sleeve.csv", index_col=0, parse_dates=True).index
    dates, ff, rf = carica_french(dates)
    BM = bench_data(dates)
    fx = fx_monthly(dates)

    R_usd = BM[["MKT", "BOND", "GOLD"]].to_numpy()
    fxr = (fx.shift(1) / fx).to_numpy().copy()
    fxr[0] = 1.0
    R_eur = (1 + R_usd) * fxr[:, None] - 1        # rendimento in euro di un'attivita' in dollari

    rows = []
    roll = {}
    for (a, b, c) in PESI:
        pesi = np.array([a * 1.5, b, c * 1.5]) / 100.0    # leva 1,5 su mercato e oro
        Wflat = np.tile(pesi, (len(dates), 1))
        res = {}
        for tag, R in (("EUR", R_eur), ("USD", R_usd)):
            nv, r, ex = sim(Wflat, R, rf)
            res[tag] = stats(r, dates, ex, nv)
            if tag == "EUR":
                roll[f"{a}/{b}/{c} | senza overlay"] = serie_mensile(r, dates)
            rows.append({"pesi": f"{a}/{b}/{c}", "valuta": tag, "overlay": "no", **res[tag]})
            e = mask_boll(np.concatenate([[1.0], np.cumprod(1 + r)]))
            nv2, r2, ex2 = sim(Wflat * e[:, None], R, rf)
            st = stats(r2, dates, ex2, nv2)
            if tag == "EUR":
                roll[f"{a}/{b}/{c} | overlay"] = serie_mensile(r2, dates)
            st["esposizione"] = float(e.mean())
            res[tag + "ov"] = st
            rows.append({"pesi": f"{a}/{b}/{c}", "valuta": tag, "overlay": "si", **st})
        print(f"  {a}/{b}/{c}: EUR con overlay {res['EURov']['CAGR %']:5.2f}% "
              f"DD {res['EURov']['max DD %']:6.1f}% Sharpe {res['EURov']['Sharpe']:.2f} | "
              f"senza overlay {res['EUR']['CAGR %']:5.2f}% DD {res['EUR']['max DD %']:6.1f}%")

    df = pd.DataFrame(rows)
    m68.safe_save(df.round(2), "overlay_eur.csv", index=False)
    m68.salva_rolling(roll, "overlay_eur", 60, stampa=[k for k in roll if k.startswith("60/20/20")])

    cols = ["pesi", "CAGR %", "vol %", "Sharpe", "max DD %", "costi %/anno",
            "CAGR 69-89", "CAGR 90-06", "CAGR 07-26", "DD 69-89", "DD 90-06", "DD 07-26"]
    print("\n=== IN EURO, con overlay k14 s2 (ordinato per Sharpe) ===")
    d = df[(df.valuta == "EUR") & (df.overlay == "si")].sort_values("Sharpe", ascending=False)
    print(d[cols].to_string(index=False, float_format=lambda v: f"{v:8.2f}"))
    print("\n=== IN EURO, senza overlay (per confronto) ===")
    d0 = df[(df.valuta == "EUR") & (df.overlay == "no")].sort_values("CAGR %", ascending=False)
    print(d0[cols].to_string(index=False, float_format=lambda v: f"{v:8.2f}"))
    print("\n=== effetto del cambio: EUR meno USD, con overlay ===")
    for p in df.pesi.unique():
        x = df[(df.pesi == p) & (df.overlay == "si")]
        e_, u_ = x[x.valuta == "EUR"].iloc[0], x[x.valuta == "USD"].iloc[0]
        print(f"  {p:12s} CAGR EUR {e_['CAGR %']:5.2f}% - USD {u_['CAGR %']:5.2f}% = "
              f"{e_['CAGR %'] - u_['CAGR %']:+5.2f} | DD EUR {e_['max DD %']:6.1f}% / "
              f"USD {u_['max DD %']:6.1f}%")


if __name__ == "__main__":
    main()
