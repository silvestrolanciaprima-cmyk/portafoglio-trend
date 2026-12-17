#!/usr/bin/env python3
"""
La stessa strategia Sharpe della v6, ma dal 1968, ricostruita con dati di portafoglio
invece che con le holdings dei titoli. File autonomo: non importa backtest_regimi*.py e
non ha bisogno di yfinance per gli sleeve (solo per il rendimento del Treasury a 10 anni).

PERCHE' NON SI PUO' USARE LA v6 PRIMA DEL 2007
  Le holdings IVE/IVW dell'archivio iShares partono da aprile 2007, la lista storica dei
  componenti S&P 500 dal 1996, e nel 1996 solo il 38% dei titoli ha ancora prezzi su Yahoo
  (delisting e fusioni): un backtest a titoli pre-2007 sarebbe sopravvivenza, non storia.
  Qui quindi il "top N per capitalizzazione nel settore" e' sostituito da cestini di settore
  value-weighted ricostruiti da CRSP (Ken French Data Library), che non hanno quel problema
  perche' sono ricostruiti mese per mese su TUTTI i titoli dell'epoca, delisted compresi.

FREQUENZA: MENSILE. E' l'unica frequenza omogenea: i rendimenti dei settori e quelli degli
  stili sono mensili dal 1926, il cash (T-bill) e' mensile, e l'oro e' mensile (LBMA).

I 6 SLEEVE (uguali per struttura a v5/v6, cambia solo la fonte dei rendimenti):
  gold : media di BusEq + Shops + Telcm        (IT + Consumer Discretionary + Communication)
  refl : media di Money + Manuf                (Financials + Industrials)
  infl : media di Enrgy + NoDur                (Energy + Consumer Staples)
  defl : 0.30 x (media Utils + Hlth) + 0.35 x oro + 0.35 x TLT   (difensivi + oro + bond)
  oro  : oro (LBMA, 1833-2026)
  tlt  : Treasury 10 anni sintetico (vedi sotto)
  Durbl (beni durevoli) e Chems non entrano in nessuno sleeve, come Materials nella v5.

STILE (value o growth): i settori di French NON sono incrociati con lo stile, quindi il filtro
  "top N nella intersezione settore ∩ fondo" non e' riproducibile. Si usa un TILT: la parte
  azionaria di ogni sleeve diventa
        (1 - s) x cestino settoriale + s x portafoglio di stile
  con s = --style-share (default 0.5). value = media dei due portafogli HiBM (small e big),
  growth = media dei due LoBM, dal file 6 Portfolios 2x3. E' un'approssimazione dichiarata:
  riproduce la direzione del tilt, non la selezione dei singoli titoli.
  Valori di --styles: none, value, growth (default tutti e tre).

PESI DEI 6 REGIMI: identici alla v6. peso_i = max(S_i, 0) / somma|S_j|, con S = Sharpe
  annualizzato degli ultimi W mesi di rendimenti degli sleeve; il resto in cash (T-bill a 1
  mese, da F-F_Research_Data_Factors: RF). Con meno di W mesi di storia: 1/6 a ciascun regime.
  Finestre di default 2, 5, 10, 14, 19 mesi (= circa 50, 100, 200, 300, 400 giorni di borsa,
  le stesse della v6). --rf-adj sottrae il T-bill dal rendimento degli sleeve nel calcolo dello
  Sharpe; di default no, come nella v6 (dove --rf vale 0).

BOND SINTETICO (sleeve tlt): non esiste un ETF obbligazionario nel 1968. Si usa il rendimento
  del Treasury a 10 anni (^TNX, dal 1962-01-02) e si prezza ogni mese un'obbligazione comprata
  alla pari con cedola = rendimento iniziale e scadenza 10 anni che invecchia di un mese:
        r = [P(y_t, 10 - 1/12, c) + c/12] / 1 - 1
  E' un proxy, non TLT: il 10 anni ha duration ~7-8 anni, il 20+ di TLT ~15-16, quindi questo
  sleeve e' meno reattivo ai tassi di quanto lo sarebbe TLT.

LEVA (--leverage, default 1.5): ogni portafoglio e' confrontato a 1x e a 1.5x con GLI STESSI pesi.
  La leva si applica alle 4 sleeve azionarie e all'oro; TLT (bond) e cash restano a 1x, come in v5/v6.
  REGOLA DEL CASH: prima di prendere denaro a prestito si usa il cash che il portafoglio gia' tiene.
  Se la strategia ha il 30% in cash e le serve il 35% di esposizione extra, il cash ne copre il 86%
  e si paga l'interesse solo sul 5% residuo; se il cash basta (cash >= leva-1 per la parte investita)
  non si paga nulla. Il cash tolto dal portafoglio smette di rendere il T-bill.
  I costi di negoziazione si pagano sul nozionale, quindi anche sulla parte a leva. L'interesse e'
  calcolato sul prestito all'inizio di ogni mese (--borrow-rate, default 4% annuo).

DATI E FONTI (tutte gratuite, nessuna chiave):
  - Ken French: 12_Industry_Portfolios (mensile, value-weighted, dal 1926-07),
    6_Portfolios_2x3 (mensile, value-weighted, dal 1926-07), F-F_Research_Data_Factors
    (Mkt-RF e RF mensili dal 1926-07)
  - oro: fixing LBMA mensile (datasets/gold-prices, 1833-2026)
  - Treasury 10 anni: Yahoo ^TNX dal 1962
  NB: FRED e il sito LBMA sono bloccati/renderizzati via JS da questa macchina, quindi non si
  usano: il T-bill arriva da French e i rendimenti da Yahoo.

Riferimenti: 60/40 mercato-bond, 60/20/20 mercato-oro-bond, e il mercato da solo (CRSP
  value-weighted, rendimento totale). Tutto ribilanciato mensilmente con gli stessi costi.

Uso:
  python backtest_regimi_sharpe_1968.py
  python backtest_regimi_sharpe_1968.py --start 1968-01-31 --windows 2,5,10,14,19 --styles none
Opzioni: --cost-bps 5 --style-share 0.5 --rf-adj --refresh
"""
import argparse
import io
import os
import re
import zipfile

import numpy as np
import pandas as pd
import requests

START_DEFAULT = "1968-01-31"
REGIMI = ["gold", "refl", "infl", "defl", "oro", "tlt"]
NOMI_REGIME = {"gold": "Goldilocks", "refl": "Reflation", "infl": "Inflation", "defl": "Deflation",
               "oro": "Oro", "tlt": "TLT 10Y"}
EQ_W = 1 / len(REGIMI)
CASH = "CASH"

# mappatura GICS -> settori Fama-French (12 industry portfolios)
SLEEVE_SECTORS = {
    "gold": ["BusEq", "Shops", "Telcm"],   # IT + Consumer Discretionary + Communication
    "refl": ["Money", "Manuf"],            # Financials + Industrials
    "infl": ["Enrgy", "NoDur"],            # Energy + Consumer Staples
    "defl": ["Utils", "Hlth"],             # Utilities + Health Care
}
STYLE_COLS = {"value": ["SMALL HiBM", "BIG HiBM"], "growth": ["SMALL LoBM", "BIG LoBM"]}
FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
GOLD_URL = "https://raw.githubusercontent.com/datasets/gold-prices/master/data/monthly.csv"
DATA_DIR = "dati_lunghi"


# ----------------------------------------------------------------------------------------------
# Fonti dati
# ----------------------------------------------------------------------------------------------
def safe_save(obj, path, **kw):
    """Scrive un CSV; se il file e' aperto in Excel/LibreOffice usa un nome alternativo."""
    try:
        obj.to_csv(path, **kw)
        return path
    except PermissionError:
        alt = path.replace(".csv", f"_{pd.Timestamp.now():%H%M%S}.csv")
        obj.to_csv(alt, **kw)
        print(f"ATTENZIONE: {path} e' aperto in un altro programma, salvato come {alt}")
        return alt


def rolling_return(r, months=60):
    """Rendimento rolling a `months` mesi, mese per mese. r: Series dei rendimenti mensili.
    Ritorna (annualizzato %, cumulato %); il primo valore e' al mese numero `months`."""
    lg = np.log1p(pd.Series(r, dtype=float))
    tot = lg.rolling(months, min_periods=months).sum()
    return 100 * (np.exp(tot * 12.0 / months) - 1), 100 * (np.exp(tot) - 1)


def salva_rolling(serie, prefisso, months=60, stampa=None):
    """Rendimento rolling (default 5 anni) mese per mese, una colonna per strategia. Scrive
    <prefisso>_rolling5y_annualizzato.csv e <prefisso>_rolling5y_cumulato.csv e stampa un riepilogo
    (finestre, minimo, mediana, massimo, % di finestre negative, fine della finestra peggiore).
    serie: dict nome -> Series dei rendimenti mensili; stampa: nomi da mostrare nel riepilogo (default tutti)."""
    ann = pd.DataFrame({k: rolling_return(v, months)[0] for k, v in serie.items()}).dropna(how="all")
    cum = pd.DataFrame({k: rolling_return(v, months)[1] for k, v in serie.items()}).dropna(how="all")
    y = months // 12
    f1 = safe_save(ann.round(2), f"{prefisso}_rolling{y}y_annualizzato.csv")
    f2 = safe_save(cum.round(2), f"{prefisso}_rolling{y}y_cumulato.csv")
    cols = [c for c in (stampa if stampa is not None else ann.columns) if c in ann.columns]
    print(f"\nRendimento rolling {y} anni mese per mese: {f1} (annualizzato) e {f2} (cumulato)")
    if cols:
        sub = ann[cols]
        riep = pd.DataFrame({"finestre": sub.count(), "min %": sub.min(), "mediana %": sub.median(),
                             "max %": sub.max(), "% negative": 100 * (sub < 0).sum() / sub.count(),
                             "fine peggiore": sub.idxmin().map(lambda d: d.date() if pd.notna(d) else None)})
        print(f"Riepilogo (rendimento annualizzato su {y} anni):")
        print(riep.round(2).to_string())
    return ann, cum


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"})
    return s


def french_monthly(session, fn, cache, refresh=False):
    """Prima sezione mensile di un file Ken French ('Average Value Weighted Returns -- Monthly'
    oppure il file dei fattori): righe YYYYMM con valori in percentuale."""
    path = os.path.join(DATA_DIR, cache)
    if os.path.exists(path) and not refresh:
        txt = open(path, encoding="latin-1").read()
    else:
        z = zipfile.ZipFile(io.BytesIO(session.get(FRENCH_URL + fn, timeout=120).content))
        txt = z.read(z.namelist()[0]).decode("latin-1")
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(path, "w", encoding="latin-1", newline="") as f:
            f.write(txt)
    lines = txt.splitlines()
    # prima riga di dati della PRIMA sezione mensile + header delle colonne che la precede
    rows_start = next(i for i, x in enumerate(lines) if re.match(r"^\s*\d{6}\s*,", x))
    head = max(i for i in range(rows_start) if lines[i].lstrip().startswith(","))
    cols = [c.strip() for c in lines[head].split(",")][1:]
    rows = {}
    for x in lines[rows_start:]:
        m = re.match(r"^\s*(\d{6})\s*,(.*)$", x)
        if not m:
            break
        vals = [v.strip() for v in m.group(2).split(",")]
        if len(vals) < len(cols):
            break
        rows[m.group(1)] = [float(v) if v not in ("", "-99.99", "-999") else np.nan for v in vals[:len(cols)]]
    if not rows:
        raise SystemExit(f"{fn}: nessuna riga mensile riconosciuta (formato Ken French cambiato?)")
    df = pd.DataFrame.from_dict(rows, orient="index", columns=cols)
    df.index = pd.to_datetime(pd.Index(df.index), format="%Y%m") + pd.offsets.MonthEnd(0)
    return df.sort_index() / 100.0


def gold_monthly(session, refresh=False):
    path = os.path.join(DATA_DIR, "gold_lbma_monthly.csv")
    if os.path.exists(path) and not refresh:
        txt = open(path, encoding="utf-8").read()
    else:
        txt = session.get(GOLD_URL, timeout=60).text
        os.makedirs(DATA_DIR, exist_ok=True)
        open(path, "w", encoding="utf-8").write(txt)
    g = pd.read_csv(io.StringIO(txt))
    d = pd.to_datetime(g.iloc[:, 0].astype(str), format="%Y-%m", errors="coerce")
    px = pd.Series(pd.to_numeric(g.iloc[:, 1], errors="coerce").to_numpy(), index=d).dropna()
    px = px[~px.index.isna()]
    px.index = px.index.to_period("M").to_timestamp("M")
    return px.sort_index()


def bond_price(y, n, c):
    """Prezzo di un'obbligazione con cedola annuale c, scadenza n anni, rendimento y."""
    y = np.maximum(y, 1e-6)
    n = np.maximum(n, 0.0)
    disc = (1 + y) ** n
    return c / y * (1 - 1 / disc) + 1 / disc


def bond_monthly(session, refresh=False):
    """Rendimenti mensili di un Treasury 10 anni sintetico: obbligazione alla pari comprata al
    rendimento del mese precedente, che invecchia di un mese e si rivaluta al rendimento corrente."""
    import yfinance as yf
    path = os.path.join(DATA_DIR, "ust10y_monthly.csv")
    if os.path.exists(path) and not refresh:
        y = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        cl = yf.download("^TNX", start="1962-01-01", progress=False, auto_adjust=False)["Close"]
        cl = cl.iloc[:, 0] if isinstance(cl, pd.DataFrame) else cl
        if cl.median() > 20:      # alcune fonti quotano il rendimento x10
            cl = cl / 10.0
        y = cl.dropna().resample("ME").last() / 100.0
        os.makedirs(DATA_DIR, exist_ok=True)
        y.rename("ust10y").to_csv(path)
    y = y.dropna()
    out = {}
    for i in range(1, len(y)):
        y0, y1 = float(y.iloc[i - 1]), float(y.iloc[i])
        out[y.index[i]] = (bond_price(y1, 10 - 1 / 12, y0) + y0 / 12.0) - 1.0
    return pd.Series(out).sort_index()


# ----------------------------------------------------------------------------------------------
# Costruzione dei 6 sleeve
# ----------------------------------------------------------------------------------------------
def build_sleeves(ind, style_df, market, bond, gold, style):
    """Rendimenti mensili dei 6 regimi. style: 'none' | 'value' | 'growth' (tilt con --style-share)."""
    eq = {}
    for k, cols in SLEEVE_SECTORS.items():
        eq[k] = ind[cols].mean(axis=1, skipna=True)
    if style != "none" and style_df is not None:
        tilt = style_df[STYLE_COLS[style]].mean(axis=1, skipna=True)
        s = build_sleeves.style_share
        for k in eq:
            eq[k] = (1 - s) * eq[k] + s * tilt.reindex(eq[k].index)
    g = gold.reindex(ind.index).ffill()
    out = pd.DataFrame({
        "gold": eq["gold"],
        "refl": eq["refl"],
        "infl": eq["infl"],
        "defl": 0.30 * eq["defl"] + 0.35 * g + 0.35 * bond,
        "oro": g,
        "tlt": bond,
    })
    return out


build_sleeves.style_share = 0.5


# ----------------------------------------------------------------------------------------------
# Motore e statistiche mensili
# ----------------------------------------------------------------------------------------------
def sharpe_weights(sl, d, window, rf=None, rf_adj=False):
    """Pesi dei 6 regimi alla data d: Sharpe annualizzato sugli ultimi `window` mesi,
    peso = max(S,0)/somma|S|, resto in cash. Meno di `window` mesi: 1/6 ciascuno."""
    hist = sl.loc[:d]
    if len(hist) < window:
        return pd.Series(EQ_W, index=REGIMI), None
    x = hist.tail(window)
    if rf_adj and rf is not None:
        x = x.sub(rf.reindex(x.index).fillna(0.0), axis=0)
    sd = x.std()
    s = (x.mean() / sd * np.sqrt(12)).where(sd > 0, 0.0).fillna(0.0)
    den = s.abs().sum()
    p = pd.Series(EQ_W, index=REGIMI) if den == 0 else s.clip(lower=0) / den
    return p, s


def financed(raw, lev):
    """Pesi dopo la leva. La leva si applica solo alle colonne con leva > 1; il cash in portafoglio
    finanzia PRIMA quella parte extra, quindi si paga interesse solo sul residuo preso a prestito.
    raw: dict colonna -> peso (somma 1, cash incluso). Ritorna (pesi finali, quota a prestito)."""
    cols = list(raw)
    lv = np.array([float(lev.get(c, 1.0)) for c in cols])
    is_cash = np.array([c == CASH for c in cols])
    w = np.array([float(raw[c]) for c in cols])
    extra = np.where(is_cash, 0.0, w * np.maximum(lv - 1.0, 0.0))
    tot = float(extra.sum())
    if tot <= 0:
        return dict(raw), 0.0
    cash = float(w[is_cash].sum())
    f = min(1.0, cash / tot) if cash > 0 else 0.0
    w2 = w + extra                     # l'INTERA esposizione extra va investita
    w2[is_cash] = w[is_cash] - f * tot  # il cash copre f*tot, il resto e' debito
    return {c: float(x) for c, x in zip(cols, w2)}, (1.0 - f) * tot


def run_monthly(rets, targets, cost_bps, lev=None, borrow=0.0):
    """Rendimenti mensili. I pesi letti alla data target valgono dal mese successivo e derivano con i
    prezzi tra un ribilanciamento e l'altro. Con `lev` la leva si applica al ribilanciamento: il cash
    disponibile finanzia prima l'esposizione extra e solo il residuo paga `borrow` (annuo).
    Costo: cost_bps sul nozionale scambiato."""
    cols = list(rets.columns)
    R = rets.fillna(0.0).to_numpy(float)
    idx = rets.index
    lev = lev or {}
    tg = {}
    for d, w in targets.items():
        p = idx.searchsorted(pd.Timestamp(d), side="right")   # primo mese successivo alla data
        if p < len(idx):
            wf, bor = financed(w, lev)
            tg[p] = (np.array([float(wf.get(c, 0.0)) for c in cols]), bor)
    w = np.zeros(len(cols))
    bor = 0.0
    out = np.zeros(len(idx))
    for i in range(len(idx)):
        cost = 0.0
        if i in tg:
            new, new_bor = tg[i]
            cost = float(np.abs(new - w).sum()) * cost_bps / 1e4
            w, bor = new, new_bor
        r = R[i]
        port = float(w @ r) - bor * borrow / 12.0 - cost
        out[i] = port
        if 1 + port > 0:
            w = w * (1 + r) / (1 + port)
        else:
            w = np.zeros(len(cols))
            bor = 0.0
    return pd.Series(out, index=idx)


def monthly_stats(ret, name):
    eq = (1 + ret).cumprod()
    years = len(ret) / 12.0     # n rendimenti mensili = n/12 anni (prima: scarto fra prima e ultima data, un mese in meno)
    cagr = eq.iloc[-1] ** (1 / years) - 1 if eq.iloc[-1] > 0 else -1.0
    sd = ret.std()
    sharpe = (ret.mean() / sd * np.sqrt(12)) if sd > 0 else np.nan
    dd = eq / eq.cummax() - 1
    mdd, trough = dd.min(), dd.idxmin()
    peak_date = eq.loc[:trough].idxmax()
    after = eq.loc[trough:]
    back = after[after >= eq.loc[peak_date]]
    rec = back.index[0] if len(back) else None
    longest, start_uw = 0, None
    for d, v in zip(dd.index, dd.values):
        if v < 0 and start_uw is None:
            k = dd.index.get_loc(d)
            start_uw = dd.index[k - 1] if k > 0 else d
        if v >= 0 and start_uw is not None:
            longest = max(longest, (d - start_uw).days)
            start_uw = None
    if start_uw is not None:
        longest = max(longest, (dd.index[-1] - start_uw).days)
    return {
        "strategia": name,
        "moltiplicatore": round(float(eq.iloc[-1]), 2),
        "CAGR %": round(float(100 * cagr), 2),
        "vol ann. %": round(float(100 * sd * np.sqrt(12)), 2),
        "Sharpe": round(float(sharpe), 2),
        "max DD %": round(float(100 * mdd), 2),
        "data min DD": trough.date(),
        "recupero dal minimo (gg)": (rec - trough).days if rec is not None else "non recuperato",
        "picco->recupero (gg)": (rec - peak_date).days if rec is not None else "non recuperato",
        "max sott'acqua (gg)": longest,
    }


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=START_DEFAULT, help="prima data (default 1968-01-31)")
    ap.add_argument("--windows", default="2,5,10,14,19",
                    help="finestre Sharpe in MESI (default 2,5,10,14,19 = circa 50,100,200,300,400 giorni)")
    ap.add_argument("--styles", default="none,value,growth", help="none,value,growth")
    ap.add_argument("--style-share", type=float, default=0.5,
                    help="quota di tilt di stile dentro gli sleeve azionari (0 = solo settori)")
    ap.add_argument("--cost-bps", type=float, default=5)
    ap.add_argument("--leverage", type=float, default=1.5,
                    help="leva sulle 4 sleeve azionarie e sull'oro (TLT e cash restano a 1x); 1 = nessuna")
    ap.add_argument("--borrow-rate", type=float, default=0.04,
                    help="costo annuo del denaro sulla parte a leva NON coperta dal cash")
    ap.add_argument("--rf-adj", action="store_true", help="Sharpe in eccesso al T-bill")
    ap.add_argument("--refresh", action="store_true", help="riscarica i dati")
    a = ap.parse_args()
    windows = [int(x) for x in a.windows.split(",") if x.strip()]
    styles = [x.strip() for x in a.styles.split(",") if x.strip()]
    build_sleeves.style_share = a.style_share
    start, end = pd.Timestamp(a.start), pd.Timestamp.today().normalize()

    s = _session()
    print("Scarico i dati (French, oro LBMA, Treasury 10Y)...")
    ind = french_monthly(s, "12_Industry_Portfolios_CSV.zip", "french_12_industry.csv", a.refresh)
    st = french_monthly(s, "6_Portfolios_2x3_CSV.zip", "french_6_2x3.csv", a.refresh)
    ff = french_monthly(s, "F-F_Research_Data_Factors_CSV.zip", "french_ff.csv", a.refresh)
    gold_px = gold_monthly(s, a.refresh)
    bond = bond_monthly(s, a.refresh)
    gold = gold_px.pct_change()
    market = (ff["Mkt-RF"] + ff["RF"])      # rendimento totale del mercato (CRSP VW)
    rf = ff["RF"]                           # T-bill a 1 mese
    print(f"  settori: {ind.index[0].date()} -> {ind.index[-1].date()} | stili: {st.index[0].date()} "
          f"-> {st.index[-1].date()} | oro: {gold_px.index[0].date()} -> {gold_px.index[-1].date()} "
          f"| bond 10Y: {bond.index[0].date()} -> {bond.index[-1].date()}")

    dates = pd.date_range(start, end, freq="ME")
    sl_by_style = {}
    for style in styles:
        sl = build_sleeves(ind, st, market, bond, gold, style).reindex(dates)
        sl_by_style[style] = sl.loc[sl.notna().all(axis=1)]
        print(f"  sleeve '{style}': {sl_by_style[style].index[0].date()} -> "
              f"{sl_by_style[style].index[-1].date()} ({len(sl_by_style[style])} mesi)")

    # target e serie: per ogni stile, finestra e livello di leva (stessi target per tutti,
    # cosi' il confronto e' a parita' di portafoglio: cambia solo la leva)
    LEV_COLS = ["gold", "refl", "infl", "defl", "oro"]   # le 4 sleeve azionarie + oro; TLT e cash mai a leva
    lev_sets = [(1.0, {})]
    if a.leverage > 1:
        lev_sets.append((a.leverage, {c: a.leverage for c in LEV_COLS}))
    series, meta = {}, []
    for style in styles:
        sl = sl_by_style[style]
        for w in windows:
            tg = {}
            for d in sl.index:
                p, _ = sharpe_weights(sl, d, w, rf, a.rf_adj)
                wts = {k: float(p[k]) for k in REGIMI}
                rest = 1.0 - sum(wts.values())
                if rest > 1e-9:
                    wts[CASH] = rest
                tg[d] = wts
            rets = sl.copy()
            rets[CASH] = rf.reindex(sl.index).fillna(0.0)
            for lv, lmap in lev_sets:
                lab = f"{style} | Sharpe{w}m | 6 regimi" + ("" if lv == 1 else f" x{lv:g}")
                series[lab] = run_monthly(rets, tg, a.cost_bps, lmap, a.borrow_rate)
                meta.append({"strategia": lab, "stile": style, "finestra_mesi": w, "leva": lv})

    # riferimenti: stesso motore, ribilanciamento mensile, stessi costi e stessa leva
    idx0 = list(sl_by_style[styles[0]].index)
    ref = pd.DataFrame({
        "MKT": market.reindex(idx0),
        "BOND": bond.reindex(idx0),
        "GOLD": gold.reindex(idx0),
        CASH: rf.reindex(idx0).fillna(0.0),
    })
    for lab, w in (("60/40 mercato-bond", {"MKT": 0.6, "BOND": 0.4}),
                   ("60/20/20 mercato-oro-bond", {"MKT": 0.6, "BOND": 0.2, "GOLD": 0.2}),
                   ("mercato (CRSP VW)", {"MKT": 1.0})):
        for lv, _ in lev_sets:
            lmap = {} if lv == 1 else {k: (lv if k in ("MKT", "GOLD") else 1.0) for k in w}
            lab2 = lab + ("" if lv == 1 else f" x{lv:g}")
            series[lab2] = run_monthly(ref, {d: dict(w) for d in idx0}, a.cost_bps, lmap, a.borrow_rate)
            meta.append({"strategia": lab2, "stile": "riferimento", "finestra_mesi": 0, "leva": lv})

    # confronto a parita' di periodo: dalla prima data in cui anche la finestra piu' lunga e' completa
    sl_start = sl_by_style[styles[0]].index
    start_stats = sl_start[min(max(windows), len(sl_start)) - 1]
    idx = series[meta[0]["strategia"]].index
    idx = idx[idx >= start_stats]
    series = {nm: r.reindex(idx).fillna(0.0) for nm, r in series.items()}
    print(f"Confronto a parita' di periodo: statistiche dal {start_stats.date()} "
          f"(la finestra piu' lunga, {max(windows)} mesi, e' completa)")

    stats = pd.DataFrame([monthly_stats(r, nm) for nm, r in series.items()])
    conf = stats.merge(pd.DataFrame(meta), on="strategia", how="left")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    safe_save(conf, "lungo_1968_confronto.csv", index=False)
    print("\n" + conf[["strategia", "leva", "moltiplicatore", "CAGR %", "vol ann. %", "Sharpe", "max DD %"]]
          .to_string(index=False))

    print("\n=== Sharpe / CAGR / max DD per finestra (mesi) e leva ===")
    for style in styles:
        sub = conf[conf["stile"] == style]
        if sub.empty:
            continue
        piv = sub.pivot_table(index="finestra_mesi", columns="leva",
                              values=["Sharpe", "CAGR %", "max DD %"])
        print(f"\n{style}\n" + piv.round(2).to_string())
        best = sub.sort_values("Sharpe", ascending=False).iloc[0]
        print(f"migliore: {int(best['finestra_mesi'])} mesi a leva {best['leva']:g} "
              f"(Sharpe {best['Sharpe']:.2f}, CAGR {best['CAGR %']:.2f}%, max DD {best['max DD %']:.1f}%)")

    eqs = pd.DataFrame({nm: (1 + r).cumprod() for nm, r in series.items()})
    safe_save(eqs, "lungo_1968_equity.csv")
    annual = pd.DataFrame({nm: (1 + r).groupby(r.index.year).prod() - 1 for nm, r in series.items()})
    safe_save(annual.mul(100).round(1), "lungo_1968_annuali.csv")
    safe_save(sl_by_style[styles[0]], "lungo_1968_serie_sleeve.csv")

    # pesi dell'ultimo ribilanciamento, anche dopo il finanziamento della leva
    rows = []
    for style in styles:
        sl = sl_by_style[style]
        for w in windows:
            p, _ = sharpe_weights(sl, sl.index[-1], w, rf, a.rf_adj)
            wts = {k: float(p[k]) for k in REGIMI}
            rest = 1.0 - sum(wts.values())
            if rest > 1e-9:
                wts[CASH] = rest
            for lv, lmap in lev_sets:
                wf, bor = financed(wts, lmap)
                row = {"stile": style, "finestra_mesi": w, "leva": lv, "data": sl.index[-1].date()}
                row.update({NOMI_REGIME[k]: round(100 * wf.get(k, 0.0), 1) for k in REGIMI})
                row["Cash"] = round(100 * wf.get(CASH, 0.0), 1)
                row["prestito_%"] = round(100 * bor, 1)
                rows.append(row)
    pw = pd.DataFrame(rows)
    safe_save(pw, "lungo_1968_pesi_regimi.csv", index=False)
    print("\nPesi dei regimi all'ultima data (%):\n" + pw.to_string(index=False))

    sel = [f"{styles[0]} | Sharpe{w}m | 6 regimi" for w in windows] + ["mercato (CRSP VW)"]
    salva_rolling(series, "lungo_1968", 60, stampa=sel)
    print("\nRendimento per anno solare (%), primi anni e ultimi 8:")
    dec = annual[sel].mul(100).round(1)
    print(pd.concat([dec.head(6), dec.tail(8)]).to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(styles), len(lev_sets), figsize=(13, 3.4 * len(styles)),
                                 sharey=True, squeeze=False)
        for r, style in enumerate(styles):
            for c, (lv, _) in enumerate(lev_sets):
                ax = axes[r][c]
                suf = "" if lv == 1 else f" x{lv:g}"
                cols = [f"{style} | Sharpe{w}m | 6 regimi{suf}" for w in windows] + ["mercato (CRSP VW)"]
                eqs[cols].plot(ax=ax, logy=True)
                ax.set_title(f"Stile {style} - leva {lv:g}")
                ax.grid(alpha=.3)
        plt.tight_layout()
        png = "lungo_1968.png"
        try:
            plt.savefig(png, dpi=120)
        except Exception:      # file aperto in un visualizzatore
            png = f"lungo_1968_{pd.Timestamp.now():%H%M%S}.png"
            plt.savefig(png, dpi=120)
            print(f"ATTENZIONE: lungo_1968.png era in uso, grafico salvato come {png}")
    except Exception as e:
        print("Grafico non creato:", e)

    print("\nSalvati: lungo_1968_confronto.csv, lungo_1968_annuali.csv, lungo_1968_equity.csv, "
          "lungo_1968_serie_sleeve.csv, lungo_1968_pesi_regimi.csv, lungo_1968.png, "
          "lungo_1968_rolling5y_annualizzato.csv, lungo_1968_rolling5y_cumulato.csv "
          f"(dati grezzi in {DATA_DIR}/)")


if __name__ == "__main__":
    main()
