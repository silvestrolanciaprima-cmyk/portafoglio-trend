#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
backtest_contrarian_sector.py
=============================
Strategia contrarian: SHORT del settore "leader sovraesteso" in regime di mercato
debole, con gamba LONG variabile (altro settore, mercato, oro, BRK, basket difensivo).

Input : data/returns_daily.csv   (prodotto da download_sector_data.py)
Output: results/  (CSV, heatmap PNG, equity curve)

LOGICA (parametri di default tra parentesi)
-------------------------------------------
Segnale short su settore X, calcolato alla chiusura di t:
  1. Forza relativa: RS = rend.(X, 126g) - rend.(MKT, 126g); z-score su 756 giorni; z > 1.5
  2. Regime debole : MKT sotto media 200g  OPPURE  drawdown da max 252g > 8%
  3. Trigger rottura: prezzo X < media 50g  OPPURE  linea RS (X/MKT) < sua media 30g
  Entrata solo a cadenza settimanale (ogni 5 osservazioni).
Uscite: z < 0.5 | regime spento | stop +10% sullo short | time stop 75 giorni.

Esecuzione: segnale a chiusura t -> posizione attiva dal rendimento di t+lag (lag=1).
Dimensionamento: gross = 1 per operazione; long w_l = 1/(1+h), short w_s = h/(1+h),
con h = hedge ratio calcolato SOLO su dati fino a t (rolling 252g):
   --hedge pair   : h = cov(Y,X)/var(X)   (minimizza la varianza dello spread)   [default]
   --hedge market : h = beta_mkt(Y)/beta_mkt(X)  (coppia neutrale al mercato)
   --hedge dollar : h = 1
Pesi costanti (ribilanciati ogni giorno) durante l'operazione: approssimazione.

MODALITA'
---------
 1. MATRICE COPPIE: ogni short X (12 settori) contro ogni long Y (altri settori, MKT,
    GOLD_MINERS, GOLD, BRK, DEF3 = basket difensivo). Heatmap di Sharpe, rendimento,
    beta netto verso il mercato, percentile placebo.
 2. SELEZIONE DINAMICA DEL LONG (regole R1-R5, solo dati passati) + riferimenti fissi
    (long MKT, long basket difensivo), con max N posizioni short contemporanee.
 3. TEST PLACEBO (timing casuale in regime debole) per ogni coppia.
 4. EPISODI (1987, 1990, 2000-02, 2007-09, 2011, 2018Q4, 2020, 2022) e decenni.

Uso:
   python backtest_contrarian_sector.py
   python backtest_contrarian_sector.py --hedge market --lag 2 --lookback 252
Requisiti: pandas numpy matplotlib
NOTA: ricerca/backtest, non consulenza finanziaria.
"""
from __future__ import annotations

import argparse
from collections import namedtuple
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

Trade = namedtuple("Trade", "x ts s e reason z")  # ts = indice segnale, s/e = primo/ultimo giorno in posizione

EPISODES = {
    "1987 crash": ("1987-08-25", "1987-12-04"),
    "1990 Golfo": ("1990-07-16", "1990-10-11"),
    "2000-02 dot-com": ("2000-03-24", "2002-10-09"),
    "2007-09 GFC": ("2007-10-09", "2009-03-09"),
    "2011 estate": ("2011-07-22", "2011-10-03"),
    "2018 Q4": ("2018-10-03", "2018-12-24"),
    "2020 covid": ("2020-02-19", "2020-03-23"),
    "2022 bear": ("2022-01-03", "2022-10-12"),
}

RULES = ["R1_beta_min", "R2_momentum", "R3_corr_min", "R4_dd_min", "R5_combined"]
FIXED = ["FIX_MKT", "FIX_DEF3"]


@dataclass
class Cfg:
    lookback: int = 126
    zwin: int = 756
    z_entry: float = 1.5
    z_exit: float = 0.5
    regime_ma: int = 200
    dd_thr: float = 0.08
    regime_mode: str = "either"   # either | ma | dd | both
    trig_ma: int = 50
    rs_ma: int = 30
    trigger_mode: str = "either"  # either | price | rs | both
    stop: float = 0.10
    max_hold: int = 75
    entry_every: int = 5
    beta_win: int = 252
    hedge: str = "pair"           # pair | market | dollar
    h_min: float = 0.25
    h_max: float = 3.0
    tc_bps: float = 5.0           # costo per lato, per unita' di notional
    borrow: float = 0.005         # costo borrow annuo sullo short
    lag: int = 1
    max_pos: int = 2
    pool: str = "all"             # all | sectors
    n_placebo: int = 500
    seed: int = 42
    eval_start: str | None = None


# --------------------------------------------------------------------------- #
# Dati e contesto
# --------------------------------------------------------------------------- #
class Ctx:
    pass


def load_data(path: str, exclude: str | list[str] = ""):
    """exclude: nomi di colonne da togliere dall'universo (es. 'GOLD,GOLD_MINERS')."""
    R = pd.read_csv(path, index_col="date", parse_dates=True)
    if isinstance(exclude, str):
        exclude = [x.strip() for x in exclude.split(",") if x.strip()]
    drop = [x for x in exclude if x in R.columns]
    unknown = [x for x in exclude if x not in R.columns]
    if unknown:
        print(f"[!] --exclude: colonne non trovate {unknown}")
    if drop:
        R = R.drop(columns=drop)
        print(f"Universo: escluse le serie {drop}")
    sectors = [c for c in R.columns if c.startswith("SEC_")]
    extra = [c for c in ["MKT", "GOLD_MINERS", "GOLD", "BRK"] if c in R.columns]
    if "MKT" not in R.columns or not sectors:
        raise SystemExit("Servono le colonne SEC_* e MKT in returns_daily.csv")
    R = R[sectors + extra].copy()
    defensive = [c for c in sectors if any(k in c for k in
                 ("Utilities", "Utils", "NonDurables", "NoDur", "Healthcare", "Hlth"))]
    if defensive:
        R["DEF3"] = R[defensive].mean(axis=1)  # basket difensivo equal-weight
    return R, sectors


def build_ctx(R: pd.DataFrame, sectors: list[str], cfg: Cfg) -> Ctx:
    c = Ctx()
    c.cfg, c.R = cfg, R
    c.dates, c.cols = R.index, list(R.columns)
    c.T, c.N = len(R), R.shape[1]
    c.col = {n: i for i, n in enumerate(c.cols)}
    c.sector_idx = [c.col[s] for s in sectors]
    c.Rv = R.fillna(0.0).values
    c.C = np.vstack([np.zeros((1, c.N)), np.cumsum(c.Rv, axis=0)])  # somma r[s..e] = C[e+1]-C[s]

    Psig = (1 + R.fillna(0.0)).cumprod()   # prezzi per i segnali (settori e mercato)
    Pnan = (1 + R).cumprod()               # prezzi per le feature dei candidati long (NaN se assente)
    mkt = Psig["MKT"]

    # --- regime ---
    ma = mkt.rolling(cfg.regime_ma).mean()
    dd = mkt / mkt.rolling(252, min_periods=126).max() - 1
    reg_ma, reg_dd = mkt < ma, dd < -cfg.dd_thr
    reg = {"either": reg_ma | reg_dd, "ma": reg_ma, "dd": reg_dd, "both": reg_ma & reg_dd}[cfg.regime_mode]
    c.reg = (reg & ma.notna()).values

    # --- segnali per settore ---
    lb = cfg.lookback
    mret = mkt / mkt.shift(lb) - 1
    c.z, c.trig = {}, {}
    for s in sectors:
        x = c.col[s]
        p = Psig[s]
        rs = p / p.shift(lb) - 1 - mret
        mp = cfg.zwin // 2
        z = (rs - rs.rolling(cfg.zwin, min_periods=mp).mean()) / rs.rolling(cfg.zwin, min_periods=mp).std()
        line = p / mkt
        t_price = p < p.rolling(cfg.trig_ma).mean()
        t_rs = line < line.rolling(cfg.rs_ma).mean()
        trig = {"either": t_price | t_rs, "price": t_price, "rs": t_rs, "both": t_price & t_rs}[cfg.trigger_mode]
        c.z[x], c.trig[x] = z.values, trig.values

    # primo giorno in cui tutti i segnali sono definiti
    zdf = pd.DataFrame({k: v for k, v in c.z.items()})
    ok = zdf.notna().all(axis=1).values & ma.notna().values
    c.t0 = int(np.argmax(ok))
    if cfg.eval_start:
        c.t0 = max(c.t0, int(c.dates.searchsorted(pd.Timestamp(cfg.eval_start))))

    # --- feature per la scelta del long e hedge ratio (solo dati fino a t) ---
    win, mp = cfg.beta_win, cfg.beta_win // 2
    roll = R.rolling(win, min_periods=mp)
    var = roll.var()
    beta_mkt = roll.cov(R["MKT"]).div(var["MKT"], axis=0)
    c.bm = beta_mkt.values
    c.mom = (Pnan / Pnan.shift(lb) - 1).values
    c.dd60 = (Pnan / Pnan.rolling(60, min_periods=60).max() - 1).values
    c.h, c.corr = {}, {}
    for s in sectors:
        x = c.col[s]
        cov = roll.cov(R[s])
        if cfg.hedge == "pair":
            h = cov.div(var[s], axis=0)                 # beta del long Y sullo short X
        elif cfg.hedge == "market":
            h = beta_mkt.div(beta_mkt[s], axis=0)       # beta_mkt(Y)/beta_mkt(X)
        else:
            h = pd.DataFrame(1.0, index=R.index, columns=R.columns)
        c.h[x] = h.values
        c.corr[x] = roll.corr(R[s]).values
    c.mkt_r = R["MKT"].fillna(0.0).values
    return c


# --------------------------------------------------------------------------- #
# Generazione delle operazioni (segnali sullo short, indipendenti dal long)
# --------------------------------------------------------------------------- #
def gen_trades(c: Ctx, x: int) -> list[Trade]:
    cfg, T = c.cfg, c.T
    z, trig, reg, rx = c.z[x], c.trig[x], c.reg, c.Rv[:, x]
    idx = np.arange(T)
    cond = np.isfinite(z) & (z > cfg.z_entry) & reg & trig & (idx >= c.t0) & (idx % cfg.entry_every == 0)
    out, t = [], 0
    while t < T - 1:
        if not cond[t]:
            t += 1
            continue
        s = t + cfg.lag
        if s >= T:
            break
        cum, exit_t, reason = 1.0, None, "end"
        for u in range(s, T):
            cum *= 1 + rx[u]
            if cum - 1 > cfg.stop:
                exit_t, reason = u, "stop"; break
            if u - s + 1 >= cfg.max_hold:
                exit_t, reason = u, "time"; break
            if z[u] < cfg.z_exit:
                exit_t, reason = u, "target"; break
            if not reg[u]:
                exit_t, reason = u, "regime"; break
        if exit_t is None:
            exit_t = T - 1
        e = min(exit_t + cfg.lag - 1, T - 1)
        out.append(Trade(x, t, s, e, reason, float(z[t])))
        t = exit_t + 1
    return out


# --------------------------------------------------------------------------- #
# P&L di una singola operazione e serie giornaliere
# --------------------------------------------------------------------------- #
def weights(h: float, cfg: Cfg):
    h = float(np.clip(h, cfg.h_min, cfg.h_max))
    return 1 / (1 + h), h / (1 + h)


def trade_pnl(c: Ctx, tr: Trade, y: int, h: float) -> float:
    cfg = c.cfg
    wl, ws = weights(h, cfg)
    gross = wl * (c.C[tr.e + 1, y] - c.C[tr.s, y]) - ws * (c.C[tr.e + 1, tr.x] - c.C[tr.s, tr.x])
    cost = 2 * cfg.tc_bps * 1e-4 + cfg.borrow * ws * (tr.e - tr.s + 1) / 252
    return gross - cost


def add_trade_daily(c: Ctx, out: np.ndarray, inv: np.ndarray, tr: Trade, y: int, h: float, scale: float = 1.0):
    cfg = c.cfg
    wl, ws = weights(h, cfg)
    sl = slice(tr.s, tr.e + 1)
    out[sl] += scale * (wl * c.Rv[sl, y] - ws * c.Rv[sl, tr.x] - cfg.borrow * ws / 252)
    out[tr.s] -= scale * cfg.tc_bps * 1e-4
    out[tr.e] -= scale * cfg.tc_bps * 1e-4
    inv[sl] += 1


def perf(c: Ctx, d: np.ndarray, inv: np.ndarray, st: int) -> dict:
    d, inv = d[st:], inv[st:] > 0
    reg, mk = c.reg[st:], c.mkt_r[st:]
    n = len(d)
    if n < 50:
        return {}
    ann = d.mean() * 252
    vol = d.std(ddof=1) * np.sqrt(252)
    eq = np.cumprod(1 + d)
    res = {
        "ann_ret": ann,
        "vol": vol,
        "sharpe": ann / vol if vol > 0 else np.nan,
        "cagr": eq[-1] ** (252 / n) - 1,
        "tot_ret": eq[-1] - 1,
        "max_dd": (eq / np.maximum.accumulate(eq) - 1).min(),
        "pct_invested": inv.mean(),
        "bear_ann": d[reg].mean() * 252 if reg.sum() > 0 else np.nan,
    }
    if inv.sum() > 30 and np.var(mk[inv]) > 0:
        res["net_beta"] = np.cov(d[inv], mk[inv])[0, 1] / np.var(mk[inv], ddof=1)
    else:
        res["net_beta"] = np.nan
    return res


# --------------------------------------------------------------------------- #
# Modalita' 1: matrice di coppie fisse + placebo
# --------------------------------------------------------------------------- #
def run_pair(c: Ctx, trades: list[Trade], x: int, y: int):
    d, inv = np.zeros(c.T), np.zeros(c.T)
    valid, pnls = [], []
    for tr in trades:
        h = c.h[x][tr.ts, y]
        if not np.isfinite(h):
            continue
        add_trade_daily(c, d, inv, tr, y, h)
        valid.append(tr)
        pnls.append(trade_pnl(c, tr, y, h))
    return d, inv, valid, np.array(pnls)


def placebo_percentile(c: Ctx, x: int, y: int, valid: list[Trade], real_mean: float, st: int, rng) -> float:
    cfg = c.cfg
    if len(valid) < 5:
        return np.nan
    hcol = c.h[x][:, y]
    idx = np.arange(c.T)
    elig = np.where(c.reg & np.isfinite(hcol) & (idx >= st) & (idx <= c.T - 1 - cfg.lag))[0]
    if len(elig) < 50:
        return np.nan
    dur = np.array([t.e - t.s + 1 for t in valid])
    ts = rng.choice(elig, size=(cfg.n_placebo, len(valid)))
    s = ts + cfg.lag
    e = np.minimum(s + dur - 1, c.T - 1)
    h = np.clip(hcol[ts], cfg.h_min, cfg.h_max)
    wl, ws = 1 / (1 + h), h / (1 + h)
    gross = wl * (c.C[e + 1, y] - c.C[s, y]) - ws * (c.C[e + 1, x] - c.C[s, x])
    pnl = gross - 2 * cfg.tc_bps * 1e-4 - cfg.borrow * ws * (e - s + 1) / 252
    means = pnl.mean(axis=1)
    return float((means < real_mean).mean())


def pair_matrix(c: Ctx, trades_by_x: dict, do_placebo: bool):
    rng = np.random.default_rng(c.cfg.seed)
    rows, daily = [], {}
    for x in c.sector_idx:
        for y in range(c.N):
            if y == x:
                continue
            hcol = c.h[x][:, y]
            if not np.isfinite(hcol).any():
                continue
            st = max(c.t0, int(np.argmax(np.isfinite(hcol))))
            d, inv, valid, pnls = run_pair(c, trades_by_x[x], x, y)
            m = perf(c, d, inv, st)
            if not m:
                continue
            m.update(short=c.cols[x].replace("SEC_", ""), long=c.cols[y].replace("SEC_", ""),
                     n_trades=len(valid), start=str(c.dates[st].date()),
                     hit_rate=float((pnls > 0).mean()) if len(pnls) else np.nan,
                     avg_trade=float(pnls.mean()) if len(pnls) else np.nan)
            if do_placebo and len(pnls):
                m["placebo_pct"] = placebo_percentile(c, x, y, valid, pnls.mean(), st, rng)
            rows.append(m)
            daily[(c.cols[x], c.cols[y])] = d
    return pd.DataFrame(rows), daily


# --------------------------------------------------------------------------- #
# Modalita' 2: selezione dinamica del long
# --------------------------------------------------------------------------- #
def accepted_trades(c: Ctx, trades_by_x: dict) -> list[Trade]:
    allt = sorted([t for v in trades_by_x.values() for t in v], key=lambda t: (t.ts, -t.z))
    acc: list[Trade] = []
    for tr in allt:
        active = sum(1 for a in acc if a.s <= tr.s <= a.e)
        if active < c.cfg.max_pos:
            acc.append(tr)
    return acc


def pool_indices(c: Ctx) -> list[int]:
    if c.cfg.pool == "sectors":
        return list(c.sector_idx)
    return [i for i, n in enumerate(c.cols) if n != "DEF3"]


def rank(v):
    return np.argsort(np.argsort(v))


def choose_long(c: Ctx, rule: str, x: int, ts: int, pool: list[int]):
    if rule.startswith("FIX_"):
        y = c.col.get(rule[4:])
        if y is None or not np.isfinite(c.h[x][ts, y]):
            return None
        return y
    cand = np.array([y for y in pool if y != x])
    h, cor = c.h[x][ts, cand], c.corr[x][ts, cand]
    bm, mo, ddv = c.bm[ts, cand], c.mom[ts, cand], c.dd60[ts, cand]
    ok = np.isfinite(h) & np.isfinite(cor) & np.isfinite(bm) & np.isfinite(mo) & np.isfinite(ddv)
    if not ok.any():
        return c.col["MKT"]  # fallback
    cand, cor, bm, mo, ddv = cand[ok], cor[ok], bm[ok], mo[ok], ddv[ok]
    if rule == "R1_beta_min":
        k = np.argmin(bm)
    elif rule == "R2_momentum":
        k = np.argmax(mo)
    elif rule == "R3_corr_min":
        k = np.argmin(cor)
    elif rule == "R4_dd_min":
        k = np.argmax(ddv)  # drawdown corrente piu' piccolo negli ultimi 60g
    else:  # R5: media dei ranghi (beta basso, momentum alto, correlazione bassa)
        k = np.argmin((rank(bm) + rank(-mo) + rank(cor)) / 3.0)
    return int(cand[k])


def run_rule(c: Ctx, rule: str, acc: list[Trade], pool: list[int], scale: float | None = None):
    scale = 1.0 / c.cfg.max_pos if scale is None else scale
    d, inv, log = np.zeros(c.T), np.zeros(c.T), []
    for tr in acc:
        y = choose_long(c, rule, tr.x, tr.ts, pool)
        if y is None:
            continue
        h = c.h[tr.x][tr.ts, y]
        if not np.isfinite(h):
            continue
        add_trade_daily(c, d, inv, tr, y, h, scale)
        log.append(dict(rule=rule, short=c.cols[tr.x].replace("SEC_", ""), long=c.cols[y].replace("SEC_", ""),
                        signal=c.dates[tr.ts].date(), start=c.dates[tr.s].date(), end=c.dates[tr.e].date(),
                        days=tr.e - tr.s + 1, reason=tr.reason, z=round(tr.z, 2), hedge_h=round(float(np.clip(h, c.cfg.h_min, c.cfg.h_max)), 2),
                        pnl=trade_pnl(c, tr, y, h)))
    return d, inv, pd.DataFrame(log)


# --------------------------------------------------------------------------- #
# Grafici
# --------------------------------------------------------------------------- #
def heatmap(df, col, title, path, fmt="{:.2f}", center=None, order_cols=None, order_rows=None):
    M = df.pivot(index="short", columns="long", values=col)
    if order_cols is not None:
        M = M.reindex(columns=[x for x in order_cols if x in M.columns])
    if order_rows is not None:
        M = M.reindex(index=[x for x in order_rows if x in M.index])
    vals = M.values.astype(float)
    fig, ax = plt.subplots(figsize=(0.95 * M.shape[1] + 3, 0.62 * M.shape[0] + 2.2))
    if center is not None and np.isfinite(vals).any():
        vmax = np.nanmax(np.abs(vals - center))
        im = ax.imshow(vals, cmap="RdYlGn", aspect="auto", vmin=center - vmax, vmax=center + vmax)
    else:
        im = ax.imshow(vals, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(M.shape[1]), M.columns, rotation=45, ha="right")
    ax.set_yticks(range(M.shape[0]), M.index)
    ax.set_xlabel("LONG"); ax.set_ylabel("SHORT")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(vals[i, j]):
                ax.text(j, i, fmt.format(vals[i, j]), ha="center", va="center", fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def equity_plot(c: Ctx, curves: dict, path):
    fig, ax = plt.subplots(figsize=(11, 6))
    dates = c.dates[c.t0:]
    for name, d in curves.items():
        eq = np.cumprod(1 + d[c.t0:])
        ax.plot(dates, eq, label=name, lw=2.2 if name.startswith("MKT") else 1.2,
                ls="--" if name.startswith("MKT") else "-")
    ax.set_yscale("log")
    ax.set_title("Equity (scala log, base 1 all'inizio della valutazione)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def make_parser(description: str | None = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description or __doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/returns_daily.csv")
    ap.add_argument("--out", default="results")
    d = Cfg()
    ap.add_argument("--lookback", type=int, default=d.lookback)
    ap.add_argument("--zwin", type=int, default=d.zwin)
    ap.add_argument("--z-entry", type=float, default=d.z_entry)
    ap.add_argument("--z-exit", type=float, default=d.z_exit)
    ap.add_argument("--regime-mode", default=d.regime_mode, choices=["either", "ma", "dd", "both"])
    ap.add_argument("--dd-thr", type=float, default=d.dd_thr)
    ap.add_argument("--trigger-mode", default=d.trigger_mode, choices=["either", "price", "rs", "both"])
    ap.add_argument("--stop", type=float, default=d.stop)
    ap.add_argument("--max-hold", type=int, default=d.max_hold)
    ap.add_argument("--entry-every", type=int, default=d.entry_every)
    ap.add_argument("--hedge", default=d.hedge, choices=["pair", "market", "dollar"])
    ap.add_argument("--tc-bps", type=float, default=d.tc_bps)
    ap.add_argument("--borrow", type=float, default=d.borrow)
    ap.add_argument("--lag", type=int, default=d.lag, help="1 = esecuzione a chiusura t; 2 = piu' conservativo")
    ap.add_argument("--max-pos", type=int, default=d.max_pos)
    ap.add_argument("--pool", default=d.pool, choices=["all", "sectors"])
    ap.add_argument("--n-placebo", type=int, default=d.n_placebo)
    ap.add_argument("--no-placebo", action="store_true")
    ap.add_argument("--eval-start", default=None)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--exclude", default="",
                    help="serie da togliere dall'universo, separate da virgola (es. GOLD,GOLD_MINERS,BRK)")
    return ap


def cfg_from_args(a) -> Cfg:
    return Cfg(lookback=a.lookback, zwin=a.zwin, z_entry=a.z_entry, z_exit=a.z_exit,
               regime_mode=a.regime_mode, dd_thr=a.dd_thr, trigger_mode=a.trigger_mode, stop=a.stop,
               max_hold=a.max_hold, entry_every=a.entry_every, hedge=a.hedge, tc_bps=a.tc_bps,
               borrow=a.borrow, lag=a.lag, max_pos=a.max_pos, pool=a.pool, n_placebo=a.n_placebo,
               seed=a.seed, eval_start=a.eval_start)


def main():
    a = make_parser().parse_args()
    cfg = cfg_from_args(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    R, sectors = load_data(a.data, a.exclude)
    c = build_ctx(R, sectors, cfg)
    print(f"Dati: {c.dates[0].date()} -> {c.dates[-1].date()} ({c.T} giorni) | "
          f"valutazione da {c.dates[c.t0].date()} | hedge={cfg.hedge} lag={cfg.lag}")
    print(f"Colonne: {', '.join(c.cols)}")

    # --- operazioni sullo short ---
    trades_by_x = {x: gen_trades(c, x) for x in c.sector_idx}
    cnt = pd.Series({c.cols[x].replace('SEC_', ''): len(v) for x, v in trades_by_x.items()})
    reasons = pd.Series([t.reason for v in trades_by_x.values() for t in v]).value_counts()
    print("\nOperazioni generate per settore short:\n", cnt.to_string())
    print("Motivo di uscita:", reasons.to_dict())

    # --- Modalita' 1 ---
    print("\n[1] Matrice coppie fisse (placebo: %s)..." % ("no" if a.no_placebo else f"{cfg.n_placebo} sim"))
    pm, pdaily = pair_matrix(c, trades_by_x, not a.no_placebo)
    pm.to_csv(out / "pairs_metrics.csv", index=False, float_format="%.5f")
    long_order = [n.replace("SEC_", "") for n in c.cols]
    short_order = [s.replace("SEC_", "") for s in sectors]
    heatmap(pm, "sharpe", "Sharpe (gross=1 per operazione, flat = 0)", out / "heat_sharpe.png",
            center=0, order_cols=long_order, order_rows=short_order)
    heatmap(pm, "cagr", "CAGR della coppia", out / "heat_cagr.png", fmt="{:.1%}", center=0,
            order_cols=long_order, order_rows=short_order)
    heatmap(pm, "bear_ann", "Rendimento annualizzato nei giorni di regime debole", out / "heat_bear.png",
            fmt="{:.1%}", center=0, order_cols=long_order, order_rows=short_order)
    heatmap(pm, "net_beta", "Beta netto verso MKT (giorni in posizione)", out / "heat_net_beta.png",
            center=0, order_cols=long_order, order_rows=short_order)
    if "placebo_pct" in pm:
        heatmap(pm, "placebo_pct", "Percentile vs placebo (>0.95 = batte il caso)", out / "heat_placebo.png",
                fmt="{:.2f}", center=0.5, order_cols=long_order, order_rows=short_order)
        v = pm["placebo_pct"].dropna()
        print(f"   Placebo: {len(v)} coppie valutate | >=95° pct: {(v >= .95).sum()} "
              f"(attese per caso ~{0.05 * len(v):.0f}) | >=99° pct: {(v >= .99).sum()} (attese ~{0.01 * len(v):.1f})")
    show = ["short", "long", "n_trades", "sharpe", "cagr", "max_dd", "net_beta", "bear_ann", "hit_rate"]
    if "placebo_pct" in pm:
        show.append("placebo_pct")
    print("\n   Top 10 coppie per Sharpe (attenzione: data snooping, guarda il placebo):")
    print(pm.sort_values("sharpe", ascending=False).head(10)[show].round(3).to_string(index=False))
    print("\n   Sharpe medio per gamba LONG (su tutti gli short):")
    print(pm.groupby("long")["sharpe"].mean().sort_values(ascending=False).round(3).to_string())
    print("\n   Sharpe medio per settore SHORT (su tutti i long):")
    print(pm.groupby("short")["sharpe"].mean().sort_values(ascending=False).round(3).to_string())

    # --- Modalita' 2 ---
    print("\n[2] Selezione dinamica del long (max %d short contemporanei)" % cfg.max_pos)
    acc = accepted_trades(c, trades_by_x)
    pool = pool_indices(c)
    print(f"   Operazioni accettate: {len(acc)} su {sum(len(v) for v in trades_by_x.values())}")
    rule_rows, rule_daily, logs = [], {}, []
    for rule in FIXED + RULES:
        dly, inv, log = run_rule(c, rule, acc, pool)
        m = perf(c, dly, inv, c.t0)
        if not m:
            continue
        m.update(rule=rule, n_trades=len(log),
                 hit_rate=float((log["pnl"] > 0).mean()) if len(log) else np.nan,
                 avg_trade=float(log["pnl"].mean()) if len(log) else np.nan)
        rule_rows.append(m)
        rule_daily[rule] = dly
        logs.append(log)
    mk = c.mkt_r.copy()
    mkm = perf(c, mk, np.ones(c.T), c.t0)
    mkm.update(rule="MKT buy&hold", n_trades=np.nan)
    rule_rows.append(mkm)
    rule_daily["MKT buy&hold"] = mk
    rs_df = pd.DataFrame(rule_rows).set_index("rule")
    cols_show = ["sharpe", "cagr", "ann_ret", "vol", "max_dd", "tot_ret", "pct_invested", "net_beta",
                 "bear_ann", "n_trades", "hit_rate", "avg_trade"]
    rs_df[cols_show].to_csv(out / "rules_summary.csv", float_format="%.5f")
    print(rs_df[cols_show].round(3).to_string())
    if logs:
        pd.concat(logs).to_csv(out / "trades_rules.csv", index=False, float_format="%.5f")

    # Sceglie quanto long e' stato selezionato dalle regole
    for r in RULES:
        lg = [l for l in logs if len(l) and l["rule"].iloc[0] == r]
        if lg:
            top = lg[0]["long"].value_counts().head(5).to_dict()
            print(f"   {r}: long piu' scelti -> {top}")

    # --- Episodi ---
    print("\n[3] Rendimento negli episodi ribassisti (compounding giornaliero)")
    ep_rows = []
    for name, (a0, b0) in EPISODES.items():
        msk = (c.dates >= a0) & (c.dates <= b0)
        msk &= np.arange(c.T) >= c.t0
        if msk.sum() < 5:
            continue
        row = {"episodio": name}
        for k, dly in rule_daily.items():
            row[k] = float(np.prod(1 + dly[msk]) - 1)
        ep_rows.append(row)
    ep = pd.DataFrame(ep_rows).set_index("episodio")
    ep.to_csv(out / "episodes.csv", float_format="%.5f")
    print((ep * 100).round(1).to_string())

    # --- Sottoperiodi per decennio ---
    print("\n[4] Sharpe per decennio")
    yrs = c.dates.year.values
    dec_rows = {}
    for k, dly in rule_daily.items():
        row = {}
        for dec in sorted(set((yrs[c.t0:] // 10) * 10)):
            msk = ((yrs // 10) * 10 == dec) & (np.arange(c.T) >= c.t0)
            x = dly[msk]
            row[f"{dec}s"] = x.mean() * 252 / (x.std(ddof=1) * np.sqrt(252)) if x.std() > 0 else np.nan
        dec_rows[k] = row
    dec = pd.DataFrame(dec_rows).T
    dec.to_csv(out / "sharpe_by_decade.csv", float_format="%.4f")
    print(dec.round(2).to_string())

    # --- Equity curves ---
    top_pairs = pm.sort_values("sharpe", ascending=False).head(3)
    curves = {k: v for k, v in rule_daily.items()}
    for _, r in top_pairs.iterrows():
        key = ("SEC_" + r["short"], r["long"] if r["long"] in c.cols else "SEC_" + r["long"])
        if key in pdaily:
            curves[f"pair {r['short']}/{r['long']}"] = pdaily[key]
    equity_plot(c, curves, out / "equity_curves.png")

    pd.Series(asdict(cfg)).to_csv(out / "config_used.csv", header=["value"])
    print(f"\nFatto. File in {out.resolve()}")


if __name__ == "__main__":
    main()
