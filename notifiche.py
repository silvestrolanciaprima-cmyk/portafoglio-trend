#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
notifiche.py
============
Avvisi via email del portafoglio (destinatario: silvestro.lanciaprima@gmail.com).

1) --turbo: controlla i turbo Vontobel di docs/turbo.json. Se il sottostante e' a meno
   del 5% dalla barriera (distanza = (prezzo - barriera) / prezzo), manda una email di
   avviso. La email parte una volta per ogni "avvicinamento": se il turbo resta sotto
   il 5% nei giorni dopo non si ripete; si riattiva quando torna sopra il 5% e poi
   riscende. Lo stesso comando decide se oggi tocca il riepilogo mensile (il primo del
   mese) e lo comunica al workflow con l'output "riepilogo".

2) --riepilogo: fa lo screenshot della pagina del sito (Playwright) e manda una email
   con il riepilogo del target e lo screenshot in allegato.

Il workflow "avvisi.yml" gira alle 06:00 e alle 07:00 UTC: il controllo dell'ora
italiana fa partire solo il giro delle 08:00 italiane (ora solare o legale) e una sola
volta al giorno.

Servizio email: Resend (secret RESEND_API_KEY) oppure Gmail SMTP (secret GMAIL_USER e
GMAIL_APP_PASSWORD). Senza secret la email non parte e il comando finisce in errore.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import smtplib
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from email.message import EmailMessage
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
STATO = ROOT / "stato_notifiche.json"
SITO = "https://silvestrolanciaprima-cmyk.github.io/portafoglio-trend/"
DESTINATARIO = "silvestro.lanciaprima@gmail.com"
SOGLIA_TURBO = 5.0
ORA_ITALIANA = 8
FUSO = "Europe/Rome"
TURBO_NOMI = {"dji_t": "Dow Jones", "ndx_t": "Nasdaq 100", "gold_t": "Oro", "silver_t": "Argento"}


def _ora_italiana() -> datetime:
    return datetime.now(ZoneInfo(FUSO))


def _forza(args) -> bool:
    if getattr(args, "forza", False):
        return True
    return os.environ.get("FORZA", "").strip().lower() in ("true", "1", "yes")


def _num_it(v: float, dec: int = 2) -> str:
    return f"{v:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _pct_it(v: float, dec: int = 2) -> str:
    return ("+" if v >= 0 else "") + _num_it(v, dec) + "%"


def leggi_json(percorso: Path, difetto=None):
    try:
        return json.loads(Path(percorso).read_text(encoding="utf-8"))
    except Exception:
        return difetto


def leggi_stato() -> dict:
    stato = leggi_json(STATO, {})
    return stato if isinstance(stato, dict) else {}


def salva_stato(stato: dict) -> None:
    STATO.write_text(json.dumps(stato, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _scrivi_output_github(nome: str, valore: str) -> None:
    percorso = os.environ.get("GITHUB_OUTPUT")
    if percorso:
        with open(percorso, "a", encoding="utf-8") as fh:
            fh.write(f"{nome}={valore}\n")


def invia_email(oggetto: str, testo: str, html: str | None = None, allegati=None) -> None:
    """Manda una email a DESTINATARIO con Resend (RESEND_API_KEY) o Gmail SMTP
    (GMAIL_USER + GMAIL_APP_PASSWORD). allegati: lista di (nome_file, bytes)."""
    allegati = allegati or []
    chiave = os.environ.get("RESEND_API_KEY", "").strip()
    if chiave:
        mittente = os.environ.get("MAIL_MITTENTE", "onboarding@resend.dev").strip()
        payload = {"from": f"Portafoglio trend <{mittente}>", "to": [DESTINATARIO],
                   "subject": oggetto, "text": testo}
        if html:
            payload["html"] = html
        if allegati:
            payload["attachments"] = [
                {"filename": nome, "content": base64.b64encode(dati).decode("ascii")}
                for nome, dati in allegati
            ]
        req = urllib.request.Request(
            "https://api.resend.com/emails", data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": "Bearer " + chiave, "Content-Type": "application/json",
                     "Accept": "application/json", "User-Agent": "portafoglio-trend/1.0"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                risposta = r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            dettaglio = e.read().decode("utf-8", "replace")
            raise RuntimeError(f"Resend ha risposto {e.code}: {dettaglio}") from e
        print("  email inviata con Resend: " + risposta[:200])
        return
    utente = os.environ.get("GMAIL_USER", DESTINATARIO).strip() or DESTINATARIO
    password = os.environ.get("GMAIL_APP_PASSWORD", "").strip()
    if password:
        msg = EmailMessage()
        msg["From"] = utente
        msg["To"] = DESTINATARIO
        msg["Subject"] = oggetto
        msg.set_content(testo)
        if html:
            msg.add_alternative(html, subtype="html")
        for nome, dati in allegati:
            if nome.lower().endswith(".png"):
                msg.add_attachment(dati, maintype="image", subtype="png", filename=nome)
            else:
                msg.add_attachment(dati, maintype="application", subtype="octet-stream",
                                   filename=nome)
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=60) as srv:
            srv.login(utente, password)
            srv.send_message(msg)
        print("  email inviata con Gmail SMTP")
        return
    raise RuntimeError("nessun servizio email configurato: aggiungi il secret RESEND_API_KEY "
                       "(oppure GMAIL_USER e GMAIL_APP_PASSWORD) nelle impostazioni del repository")


# ---------------------------------------------------------------------------
# Avviso turbo vicino alla barriera
# ---------------------------------------------------------------------------
def invia_avviso_turbo(righe, dati_fino: str) -> None:
    """righe: lista di (chiave, voce di turbo.json, distanza %)."""
    nomi = [TURBO_NOMI.get(k, k) for k, _, _ in righe]
    oggetto = "Attenzione turbo vicino alla barriera: " + ", ".join(
        f"{n} {_num_it(d, 1)}%" if d > 0 else f"{n} barriera toccata" for (k, _, d), n in zip(righe, nomi))
    testo = ["Attenzione: un turbo Vontobel e' a meno del 5% dalla barriera.", ""]
    tr = []
    for k, t, d in righe:
        nome = TURBO_NOMI.get(k, k)
        p, b = float(t.get("prezzo", 0)), float(t.get("barriera", 0))
        leva = p / (p - b) if p > b else float("inf")
        dist = "barriera toccata" if p <= b else _num_it(d, 1) + "%"
        testo.append(f"- {nome} ({t.get('sottostante', '')}): prezzo {_num_it(p)} · barriera "
                     f"{_num_it(b)} · distanza {dist} · leva {leva:.1f}x")
        tr.append("<tr>"
                  f"<td style='padding:6px 10px;border:1px solid #ccc'>{escape(nome)}</td>"
                  f"<td style='padding:6px 10px;border:1px solid #ccc'>{escape(str(t.get('sottostante', '')))}</td>"
                  f"<td style='padding:6px 10px;border:1px solid #ccc;text-align:right'>{_num_it(p)}</td>"
                  f"<td style='padding:6px 10px;border:1px solid #ccc;text-align:right'>{_num_it(b)}</td>"
                  f"<td style='padding:6px 10px;border:1px solid #ccc;text-align:right'><b>{escape(dist)}</b></td>"
                  f"<td style='padding:6px 10px;border:1px solid #ccc;text-align:right'>{leva:.1f}x</td>"
                  "</tr>")
    testo += ["", f"Dati al {dati_fino}. Distanza = (sottostante - barriera) / sottostante.",
              "Quando la distanza resta sotto il 5% l'avviso non si ripete.",
              f"Sito: {SITO}"]
    html = (
        "<p style='font-family:sans-serif'>Attenzione: un turbo Vontobel e' vicino alla barriera "
        "(distanza sotto il 5%).</p>"
        "<table style='border-collapse:collapse;font-family:sans-serif;font-size:14px'>"
        "<tr><th style='padding:6px 10px;border:1px solid #ccc'>Turbo</th>"
        "<th style='padding:6px 10px;border:1px solid #ccc'>Sottostante</th>"
        "<th style='padding:6px 10px;border:1px solid #ccc'>Prezzo</th>"
        "<th style='padding:6px 10px;border:1px solid #ccc'>Barriera</th>"
        "<th style='padding:6px 10px;border:1px solid #ccc'>Distanza</th>"
        "<th style='padding:6px 10px;border:1px solid #ccc'>Leva</th></tr>"
        + "".join(tr) + "</table>"
        "<p style='font-family:sans-serif;font-size:13px'>"
        f"Dati al {escape(dati_fino)}. Distanza = (sottostante - barriera) / sottostante. "
        "Quando la distanza resta sotto il 5% l'avviso non si ripete.<br>"
        f"Sito: <a href='{SITO}'>{SITO}</a></p>")
    invia_email(oggetto, "\n".join(testo), html=html)


def controlla_turbo(stato: dict) -> None:
    dati = leggi_json(DOCS / "turbo.json", None)
    if not dati or not dati.get("turbo"):
        print("  turbo.json mancante: nessun avviso")
        return
    prima = set(stato.get("turbo_vicini", []))
    dentro, righe, nuovi = [], [], []
    for k, t in dati["turbo"].items():
        try:
            p, b = float(t["prezzo"]), float(t["barriera"])
        except Exception:
            continue
        if p <= 0:
            continue
        d = 100.0 * (p - b) / p
        if d < SOGLIA_TURBO:
            dentro.append(k)
            righe.append((k, t, d))
            if k not in prima:
                nuovi.append(k)
    print("  turbo sotto il 5% dalla barriera: " + (", ".join(dentro) or "nessuno"))
    if nuovi:
        invia_avviso_turbo([r for r in righe if r[0] in nuovi], dati.get("dati_fino_al", ""))
        print("  avviso turbo inviato per: " + ", ".join(nuovi))
    stato["turbo_vicini"] = dentro


# ---------------------------------------------------------------------------
# Riepilogo mensile con screenshot del sito
# ---------------------------------------------------------------------------
def fai_screenshot(dest: Path) -> None:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 900, "height": 1200}, device_scale_factor=1)
        page.goto(f"{SITO}?t={int(time.time())}", wait_until="networkidle", timeout=90000)
        try:
            page.wait_for_selector("#piano:not([hidden])", timeout=30000)
            page.wait_for_selector("#grafico-card:not([hidden])", timeout=30000)
            page.wait_for_selector("#sett-card:not([hidden])", timeout=30000)
        except Exception as e:
            print(f"  ATTENZIONE: la pagina non risulta completa ({e})")
        page.wait_for_timeout(2000)
        page.screenshot(path=str(dest), full_page=True)
        browser.close()
    print(f"  screenshot salvato: {dest} ({dest.stat().st_size} byte)")


def invia_riepilogo() -> str:
    png = Path(tempfile.gettempdir()) / "screenshot_portafoglio.png"
    fai_screenshot(png)
    ris = leggi_json(DOCS / "risultati.json", {}) or {}
    graf = leggi_json(DOCS / "grafico.json", {}) or {}
    target = ris.get("target_per", "")
    righe = [f"Target del mese: {target} (dati chiusi al {ris.get('dati_fino_al', '')})",
             f"Leva del modello: {float(ris.get('leva', 0)):.2f}x",
             f"Azioni: value {float(ris.get('value_pct', 0)):.0f}% / growth {float(ris.get('growth_pct', 0)):.0f}%",
             "Metalli: oro " + _num_it(float(ris.get("oro_pct", 0))) + "% · argento " +
             _num_it(float(ris.get("argento_pct", 0))) + "%",
             "Bond " + _num_it(float(ris.get("bond_pct", 0))) + "% · BTC " +
             _num_it(float(ris.get("btc_pct", 0))) + "% · ETH " + _num_it(float(ris.get("eth_pct", 0))) + "%"]
    if graf.get("mese_in_corso_pct") is not None:
        righe.append(f"Rendimento mese in corso ({graf.get('mese_riferimento', '')}): "
                     f"{_pct_it(float(graf['mese_in_corso_pct']))}")
    if graf.get("anno_in_corso_pct") is not None:
        righe.append(f"Rendimento da inizio anno ({graf.get('anno', '')}): "
                     f"{_pct_it(float(graf['anno_in_corso_pct']))}")
    righe += ["", "Screenshot del sito in allegato.", f"Sito: {SITO}"]
    testo = "\n".join(righe)
    oggetto = f"Portafoglio: target {target} · screenshot del sito"
    html = ("<pre style='font-family:sans-serif;font-size:14px;white-space:pre-wrap'>"
            + escape(testo) + "</pre>")
    invia_email(oggetto, testo, html=html, allegati=[("screenshot_portafoglio.png", png.read_bytes())])
    return oggetto


# ---------------------------------------------------------------------------
# Comandi
# ---------------------------------------------------------------------------
def cmd_turbo(forza: bool) -> int:
    oggi = _ora_italiana()
    stato = leggi_stato()
    data_oggi = oggi.strftime("%Y-%m-%d")
    mese = oggi.strftime("%Y-%m")
    fai_turbo = forza or (oggi.hour >= ORA_ITALIANA and stato.get("ultimo_controllo") != data_oggi)
    fai_riepilogo = ((forza or (oggi.hour >= ORA_ITALIANA and oggi.day == 1))
                     and (forza or stato.get("ultimo_riepilogo") != mese))
    if not fai_turbo and not fai_riepilogo:
        print(f"ora italiana {oggi:%H:%M} del {data_oggi}: niente da fare (si parte dalle "
              f"{ORA_ITALIANA}:00; ultimo controllo {stato.get('ultimo_controllo')})")
    if fai_turbo:
        controlla_turbo(stato)
        stato["ultimo_controllo"] = data_oggi
        salva_stato(stato)
    if fai_riepilogo:
        print("oggi tocca il riepilogo mensile: passo allo screenshot")
    else:
        print("riepilogo mensile: non oggi" + (" (gia' inviato: " + str(stato.get("ultimo_riepilogo")) + ")"
                                               if stato.get("ultimo_riepilogo") == mese else ""))
    _scrivi_output_github("riepilogo", "1" if fai_riepilogo else "0")
    return 0


def cmd_riepilogo() -> int:
    oggi = _ora_italiana()
    oggetto = invia_riepilogo()
    stato = leggi_stato()
    stato["ultimo_riepilogo"] = oggi.strftime("%Y-%m")
    salva_stato(stato)
    print(f"riepilogo mensile inviato a {DESTINATARIO}: {oggetto}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Avvisi via email del portafoglio")
    ap.add_argument("--turbo", action="store_true",
                    help="controlla i turbo vicini alla barriera e decide se tocca il riepilogo")
    ap.add_argument("--riepilogo", action="store_true",
                    help="manda il riepilogo mensile con lo screenshot del sito")
    ap.add_argument("--forza", action="store_true",
                    help="ignora orario e giorno (prova manuale)")
    args = ap.parse_args()
    forza = _forza(args)
    if args.turbo:
        return cmd_turbo(forza)
    if args.riepilogo:
        return cmd_riepilogo()
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
