#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sistema una volta sola il ripiego del cacao in aggiorna_futures: se Yahoo non
restituisce lo storico del future (capita a CC=F, che a volte ha solo l'ultimo
giorno), usa l'ETC in euro sullo stesso sottostante (COCO.MI) moltiplicato per il
cambio EUR/USD, cosi' il prezzo resta in dollari."""
from pathlib import Path

P = Path(__file__).resolve().parent / "aggiorna.py"
t = P.read_text(encoding="utf-8")

if "_serie_future" in t:
    print("aggiorna.py: ripiego cacao gia' presente")
    raise SystemExit(0)

helper = '''def _serie_future(tk: str, PREC: pd.Timestamp, L: pd.Timestamp,
                  oggi: pd.Timestamp) -> pd.Series:
    """Chiusure giornaliere del future da PREC-12 giorni a oggi, in dollari.
    Se Yahoo non da' lo storico del future (capita al cacao CC=F, che a volte ha solo
    l'ultimo giorno), usa l'ETC in euro sullo stesso sottostante (PROXY_PREZZI)
    moltiplicato per il cambio EUR/USD, cosi' il prezzo resta in dollari."""
    inizio = (PREC - pd.Timedelta(days=12)).strftime("%Y-%m-%d")
    fine = oggi + pd.Timedelta(days=1)

    def scarica(t):
        d = scarica_yf(t, inizio, fine)
        return d[t].dropna() if t in d.columns else pd.Series(dtype=float)

    def basta(s):
        return bool(len(s) and (s.index <= PREC).any()
                    and (s.index >= L - pd.Timedelta(days=7)).any())

    s = scarica(tk)
    pr = PROXY_PREZZI.get(tk)
    if basta(s) or not pr:
        return s
    d = scarica_yf([pr, "EURUSD=X"], inizio, fine)
    if pr in d.columns and "EURUSD=X" in d.columns:
        sp = (d[pr] * d["EURUSD=X"].ffill()).dropna()
        if basta(sp):
            print(f"  {tk}: dati incompleti da Yahoo, uso {pr} x cambio EUR/USD (ETC in euro)")
            return sp
    return s


def aggiorna_futures(L: pd.Timestamp, PREC: pd.Timestamp, oggi: pd.Timestamp):
'''

old_def = "def aggiorna_futures(L: pd.Timestamp, PREC: pd.Timestamp, oggi: pd.Timestamp):\n"
old_call = '''        if tk not in cache:
            d = scarica_yf(tk, (PREC - pd.Timedelta(days=12)).strftime("%Y-%m-%d"),
                           oggi + pd.Timedelta(days=1))
            cache[tk] = d[tk].dropna()
'''
new_call = '''        if tk not in cache:
            cache[tk] = _serie_future(tk, PREC, L, oggi)
'''

if t.count(old_def) != 1 or t.count(old_call) != 1:
    raise SystemExit("aggiorna.py: blocco di aggiorna_futures non trovato")

t = t.replace(old_def, helper, 1)
t = t.replace(old_call, new_call, 1)
P.write_text(t, encoding="utf-8")
print("aggiorna.py: ripiego cacao applicato")
