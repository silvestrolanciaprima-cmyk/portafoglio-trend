#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
backtest_overlay.py
===================
Portafoglio SEMPRE investito nel mercato USA (MKT = S&P 500 / mercato totale French).
Quando scatta il trigger della strategia contrarian (almeno un'operazione short sul
leader settoriale e' aperta), il 20% del portafoglio (--alloc) passa alla strategia;
il restante 80% resta nel mercato. Finita l'operazione si torna 100% mercato.

   rendimento_portafoglio(t) = (1 - alloc) * r_MKT(t) + alloc * r_strategia(t)    se trigger attivo
                             = r_MKT(t)                                           altrimenti

Se ci sono piu' operazioni aperte contemporaneamente, il 20% e' diviso in parti uguali
tra di loro (il totale alla strategia resta 20%).

Metodi confrontati (gamba LONG della strategia):
   SHORT_ONLY    solo lo short sul leader (l'idea originale: long SPX + short settore)
   FIX_MKT       long mercato / short leader, hedge ratio dalla coppia
   FIX_DEF3      long basket difensivo / short leader
   R1..R5        long scelto dinamicamente (beta min, momentum, correlazione min,
                 drawdown min, punteggio combinato) / short leader
Riferimento: MKT buy&hold.

Usa le stesse opzioni di backtest_contrarian_sector.py (--hedge, --lag, --lookback, ...),
piu':
   --alloc 0.20        quota del portafoglio alla strategia quando il trigger e' attivo
   --additive          la quota e' un overlay aggiuntivo (leva) invece di essere prelevata dal mercato
   --sweep 0.1,0.2,0.3,0.5   sensibilita' alla quota

Uso:  python backtest_overlay.py
Output in results_overlay/: grafici PNG + CSV.
NOTA: ricerca/backtest, non consulenza finanziaria.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest_contrarian_sector import (  # noqa: E402
    EPISODES, FIXED, RULES, accepted_trades, build_ctx, cfg_from_args, gen_trades,
    load_data, make_parser, perf, pool_indices, run_rule,
)

METHODS = ["SHORT_ONLY"] + FIXED + RULES

# ----------------------------------------------------------------------------
# IMPOSTAZIONE PER CHI LANCIA LO SCRIPT DA UN EDITOR (tasto "Run", senza argomenti):
# serie da togliere dall'universo. Metti "" per usare tutte le serie (con oro).
# Da riga di comando --exclude "..." ha la precedenza su questo valore.
# ----------------------------------------------------------------------------
EXCLUDE = "GOLD,GOLD_MINERS"


def short_only(c, acc):
    """Strategia con la sola gamba short (nessun long): somma dei rendimenti per operazione."""
    cfg = c.cfg
    d, inv = np.zeros(c.T), np.zeros(c.T)
    for tr in acc:
        sl = slice(tr.s, tr.e + 1)
        d[sl] += -c.Rv[sl, tr.x] - cfg.borrow / 252
        d[tr.s] -= cfg.tc_bps * 1e-4
        d[tr.e] -= cfg.tc_bps * 1e-4
        inv[sl] += 1
    return d, inv


def combine(mk, strat_sum, inv, alloc, additive):
    """Portafoglio = mercato + quota alla strategia (media delle operazioni attive)."""
    act = inv > 0
    strat = np.where(act, strat_sum / np.maximum(inv, 1), 0.0)
    if additive:
        return mk + alloc * strat, act
    return mk * (1 - alloc * act) + alloc * strat, act


def drawdown(eq):
    return eq / np.maximum.accumulate(eq) - 1


def main():
    ap = make_parser("Overlay: sempre long mercato, quota alla strategia quando scatta il trigger")
    ap.set_defaults(out="results_overlay_nogold" if EXCLUDE else "results_overlay", exclude=EXCLUDE)
    ap.add_argument("--alloc", type=float, default=0.20)
    ap.add_argument("--additive", action="store_true")
    ap.add_argument("--sweep", default="0.1,0.2,0.3,0.5")
    a = ap.parse_args()
    cfg = cfg_from_args(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    print("=" * 70)
    print(f"ESCLUSIONI: {a.exclude if a.exclude else 'nessuna (oro incluso)'}  |  output: {a.out}")
    print("=" * 70)
    R, sectors = load_data(a.data, a.exclude)
    c = build_ctx(R, sectors, cfg)
    mk = c.mkt_r.copy()
    st = c.t0
    dates = c.dates
    print(f"Dati {dates[0].date()} -> {dates[-1].date()} | valutazione da {dates[st].date()} | "
          f"alloc={a.alloc:.0%} ({'additivo' if a.additive else 'prelevato dal mercato'}) | "
          f"hedge={cfg.hedge} lag={cfg.lag} max_pos={cfg.max_pos}")

    trades_by_x = {x: gen_trades(c, x) for x in c.sector_idx}
    acc = accepted_trades(c, trades_by_x)
    pool = pool_indices(c)
    print(f"Trigger/operazioni accettate: {len(acc)} su {sum(len(v) for v in trades_by_x.values())} generate")

    # --- serie giornaliere della strategia per ogni metodo ---
    strat, logs = {}, []
    for m in METHODS:
        if m == "SHORT_ONLY":
            d, inv = short_only(c, acc)
        else:
            d, inv, log = run_rule(c, m, acc, pool, scale=1.0)
            if len(log):
                logs.append(log)
        strat[m] = (d, inv)

    if logs:
        print("\n[Long scelti dalle regole] (numero di operazioni)")
        for lg in logs:
            r = lg["rule"].iloc[0]
            if r in RULES:
                print(f"   {r:12s} {lg['long'].value_counts().head(5).to_dict()}  | hedge_h medio {lg['hedge_h'].mean():.2f}"
                      f", quota h al minimo {(lg['hedge_h'] <= cfg.h_min + 0.01).mean():.0%}")

    # --- portafogli ---
    port, act_by = {"MKT buy&hold": mk}, {}
    for m in METHODS:
        p, act = combine(mk, strat[m][0], strat[m][1], a.alloc, a.additive)
        port[m] = p
        act_by[m] = act

    # --- metriche ---
    rows = []
    spx_eq = np.cumprod(1 + mk[st:])
    for name, d in port.items():
        act = act_by.get(name, np.ones(c.T, bool)).astype(float)
        m = perf(c, d, act, st)
        eq = np.cumprod(1 + d[st:])
        beta = np.cov(d[st:], mk[st:])[0, 1] / np.var(mk[st:], ddof=1)
        m.update(metodo=name, final_wealth=eq[-1], vs_spx_wealth=eq[-1] / spx_eq[-1],
                 beta_vs_spx=beta, dd_worst_vs_spx=drawdown(eq).min() - drawdown(spx_eq).min())
        rows.append(m)
    summ = pd.DataFrame(rows).set_index("metodo")
    spx_cagr = summ.loc["MKT buy&hold", "cagr"]
    summ["excess_cagr"] = summ["cagr"] - spx_cagr
    summ = summ.rename(columns={"pct_invested": "pct_giorni_overlay"})
    cols = ["cagr", "excess_cagr", "vol", "sharpe", "max_dd", "dd_worst_vs_spx", "final_wealth",
            "vs_spx_wealth", "beta_vs_spx", "pct_giorni_overlay"]
    summ[cols].to_csv(out / "overlay_summary.csv", float_format="%.5f")
    print("\n[Riepilogo] (dd_worst_vs_spx > 0 = max drawdown meno profondo di SPX)")
    print(summ[cols].round(3).to_string())

    # --- episodi ---
    ep_rows = []
    for name, (a0, b0) in EPISODES.items():
        msk = (dates >= a0) & (dates <= b0) & (np.arange(c.T) >= st)
        if msk.sum() < 5:
            continue
        row = {"episodio": name, "MKT buy&hold": np.prod(1 + mk[msk]) - 1}
        for m in METHODS:
            row[m] = np.prod(1 + port[m][msk]) - 1
        ep_rows.append(row)
    ep = pd.DataFrame(ep_rows).set_index("episodio")
    ep.to_csv(out / "overlay_episodes.csv", float_format="%.5f")
    print("\n[Episodi] rendimento % (SPX e portafogli con overlay)")
    print((ep * 100).round(1).to_string())

    # --- sensibilita' alla quota ---
    sweep = [float(x) for x in a.sweep.split(",") if x.strip()]
    sw = []
    for al in sweep:
        for m in METHODS:
            p, act = combine(mk, strat[m][0], strat[m][1], al, a.additive)
            mm = perf(c, p, act.astype(float), st)
            sw.append(dict(alloc=al, metodo=m, cagr=mm["cagr"], sharpe=mm["sharpe"], max_dd=mm["max_dd"]))
    swd = pd.DataFrame(sw)
    swd.to_csv(out / "overlay_alloc_sweep.csv", index=False, float_format="%.5f")
    print("\n[Sensibilita' alla quota] CAGR - CAGR SPX (punti %)")
    piv = swd.pivot(index="metodo", columns="alloc", values="cagr").reindex(METHODS)
    print(((piv - spx_cagr) * 100).round(2).to_string())

    if logs:
        pd.concat(logs).to_csv(out / "overlay_trades.csv", index=False, float_format="%.5f")

    # ------------------------------------------------------------------ #
    # GRAFICI
    # ------------------------------------------------------------------ #
    d_idx = dates[st:]
    cmap = plt.get_cmap("tab10")
    colors = {m: cmap(i) for i, m in enumerate(METHODS)}
    colors["MKT buy&hold"] = "black"
    eqs = {n: np.cumprod(1 + d[st:]) for n, d in port.items()}

    # periodi con overlay attivo (stesse operazioni per tutti i metodi: usa SHORT_ONLY)
    act_any = act_by["SHORT_ONLY"][st:]

    def shade(ax):
        i, n = 0, len(act_any)
        while i < n:
            if act_any[i]:
                j = i
                while j + 1 < n and act_any[j + 1]:
                    j += 1
                ax.axvspan(d_idx[i], d_idx[j], color="grey", alpha=0.15, lw=0)
                i = j + 1
            else:
                i += 1

    # 1) equity + relativo
    fig, axs = plt.subplots(2, 1, figsize=(12, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1.3]})
    for n, e in eqs.items():
        axs[0].plot(d_idx, e, label=n, color=colors[n], lw=2.4 if n.startswith("MKT") else 1.2,
                    ls="--" if n.startswith("MKT") else "-")
    shade(axs[0])
    axs[0].set_yscale("log")
    axs[0].set_title(f"Equity: sempre long mercato, {a.alloc:.0%} alla strategia quando il trigger e' attivo "
                     "(bande grigie = overlay attivo)")
    axs[0].legend(ncol=3, fontsize=8)
    axs[0].grid(alpha=0.3)
    for n in METHODS:
        axs[1].plot(d_idx, eqs[n] / spx_eq, label=n, color=colors[n], lw=1.2)
    shade(axs[1])
    axs[1].axhline(1, color="black", lw=1)
    axs[1].set_title("Valore aggiunto: equity portafoglio / equity MKT buy&hold (>1 = meglio di SPX)")
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "overlay_equity.png", dpi=130)
    plt.close(fig)

    # 2) drawdown
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for n, e in eqs.items():
        ax.plot(d_idx, drawdown(e) * 100, label=n, color=colors[n], lw=2.2 if n.startswith("MKT") else 1.0,
                ls="--" if n.startswith("MKT") else "-")
    ax.set_title("Drawdown (%)")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "overlay_drawdown.png", dpi=130)
    plt.close(fig)

    # 3) episodi: differenza vs SPX (punti %)
    if len(ep):
        diff = ep[METHODS].sub(ep["MKT buy&hold"], axis=0) * 100
        fig, ax = plt.subplots(figsize=(13, 5.5))
        w = 0.8 / len(METHODS)
        x = np.arange(len(diff))
        for i, m in enumerate(METHODS):
            ax.bar(x + i * w - 0.4 + w / 2, diff[m].values, width=w, label=m, color=colors[m])
        ax.axhline(0, color="black", lw=1)
        ax.set_xticks(x, [f"{k}\nSPX {ep.loc[k, 'MKT buy&hold'] * 100:+.0f}%" for k in diff.index], fontsize=8)
        ax.set_ylabel("rendimento portafoglio - rendimento SPX (punti %)")
        ax.set_title("Valore aggiunto dell'overlay negli episodi ribassisti")
        ax.legend(ncol=4, fontsize=8)
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(out / "overlay_episodes.png", dpi=130)
        plt.close(fig)

    # 4) riepilogo metriche
    names = ["MKT buy&hold"] + METHODS
    fig, axs = plt.subplots(1, 4, figsize=(16, 5))
    for ax, (col, title, scale) in zip(axs, [("cagr", "CAGR (%)", 100), ("sharpe", "Sharpe", 1),
                                             ("max_dd", "Max drawdown (%)", 100),
                                             ("excess_cagr", "CAGR in piu' di SPX (punti %)", 100)]):
        vals = [summ.loc[n, col] * scale for n in names]
        ax.barh(names, vals, color=[colors[n] for n in names])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="x")
        if ax is not axs[0]:
            ax.set_yticklabels([])
    fig.tight_layout()
    fig.savefig(out / "overlay_summary.png", dpi=130)
    plt.close(fig)

    # 5) sensibilita' alla quota
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for m in METHODS:
        s_ = swd[swd.metodo == m]
        axs[0].plot(s_["alloc"] * 100, (s_["cagr"] - spx_cagr) * 100, marker="o", label=m, color=colors[m])
        axs[1].plot(s_["alloc"] * 100, s_["max_dd"] * 100, marker="o", label=m, color=colors[m])
    axs[0].axhline(0, color="black", lw=1)
    axs[0].set_title("CAGR - CAGR SPX (punti %) al variare della quota")
    axs[1].axhline(summ.loc["MKT buy&hold", "max_dd"] * 100, color="black", ls="--", lw=1, label="SPX")
    axs[1].set_title("Max drawdown (%) al variare della quota")
    for ax in axs:
        ax.set_xlabel("quota alla strategia (%)")
        ax.grid(alpha=0.3)
    axs[0].legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "overlay_alloc_sweep.png", dpi=130)
    plt.close(fig)

    print(f"\nFatto. Grafici e CSV in {out.resolve()}")


if __name__ == "__main__":
    main()
