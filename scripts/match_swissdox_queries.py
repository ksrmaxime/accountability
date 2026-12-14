#!/usr/bin/env python3
"""
match_swissdox_queries.py

Objectif : à partir de tous les logs logs/download*.out produits par
sbatch_download.sh / sbatch_download_yearly.sh, retrouver pour CHAQUE requête
Swissdox déjà soumise (queryId, nom "Accountability_YYYYMMDD_HHMMSS", année
réellement interrogée) son état actuel (added / started / finished...).

Pourquoi : le nom "Accountability_YYYYMMDD_HHMMSS" est généré au moment de la
soumission (voir scripts/download.py: query_name = f"Accountability_{...}")
et apparaît TEL QUEL dans la page Swissdox (colonne "name") ET dans nos propres
logs (champ 'name' du dict d'état loggé à chaque poll). C'est donc la clé qui
permet de faire correspondre une ligne Swissdox <-> un job/année de notre côté,
sans avoir à redemander quoi que ce soit à Swissdox.

Usage (depuis la racine du repo, sur Curnagl) :
    python3 scripts/match_swissdox_queries.py
    python3 scripts/match_swissdox_queries.py --logs-dir logs --csv-out query_match.csv

Sortie : un tableau trié par année de requête puis par date de soumission,
une ligne par requête distincte trouvée (dédoublonnée sur queryId), avec :
    year_in_query | name | query_id | status | addedOn | startedOn | finishedOn | source_log

Copier la colonne "name" (ou "query_id") ici en face de la ligne correspondante
dans la liste Swissdox pour savoir quelle requête correspond à quelle année.
"""
from __future__ import annotations

import argparse
import ast
import csv
import re
import sys
from pathlib import Path

# Une ligne de log ressemble à :
#   [Swissdox] attente 0.2 h — état: {'id': '...', 'yaml': "...", 'name': '...',
#    'comment': '...', 'estimateResults': 201, 'actualResults': None,
#    'addedOn': '...', 'canceledOn': None, 'status': 'added', 'startedOn': None,
#    'finishedOn': None, 'error': None, 'isAPI': True}
# -> dict Python valide (ast.literal_eval), pas du JSON (None au lieu de null,
#    quotes simples, etc.)
STATE_LINE_RE = re.compile(r"état:\s*(\{.*\})\s*$")
QUERY_ID_LINE_RE = re.compile(r"\[Swissdox\] queryId=(\S+)")
DATE_RANGE_RE = re.compile(r"from:\s*(\d{4})-\d\d-\d\d")
YEAR_HEADER_RE = re.compile(r"=== Download annuel\s*:\s*(\d{4})")
# 2026-12-14: le champ 'status'/'finishedOn' que Swissdox renvoie sur /status
# a pu se montrer en retard de plusieurs heures sur l'etat reel (file d'attente
# cote Swissdox) -- un job qui a VRAIMENT reussi peut donc avoir loggue
# 'status': 'added'/'running' et 'finishedOn': None jusqu'a la toute derniere
# ligne. Le signal fiable est que le script ait obtenu un downloadUrl, ce qui
# produit TOUJOURS ces lignes (wait_for_download_url / scripts/download.py) :
DOWNLOAD_OK_RE = re.compile(r"résultat prêt après|\[DONE\] Outputs:")


def extract_year_from_yaml(yaml_text: str) -> str:
    m = DATE_RANGE_RE.search(yaml_text)
    return m.group(1) if m else "?"


def parse_log_file(path: Path) -> list[dict]:
    """Renvoie 0 ou 1 enregistrement pour ce fichier (une requête par job)."""
    try:
        text = path.read_text(errors="replace")
    except OSError as e:
        print(f"[WARN] illisible: {path} ({e})", file=sys.stderr)
        return []

    job_year_header = None
    m = YEAR_HEADER_RE.search(text)
    if m:
        job_year_header = m.group(1)

    download_ok = bool(DOWNLOAD_OK_RE.search(text))

    # On prend la DERNIERE ligne d'etat du fichier, pas la 1ere : le statut
    # evolue au fil du polling (added -> running -> ...), la derniere est la
    # plus a jour avant que le job ne s'arrete (succes ou crash).
    last_state = None
    for line in text.splitlines():
        m = STATE_LINE_RE.search(line)
        if not m:
            continue
        try:
            state = ast.literal_eval(m.group(1))
        except (ValueError, SyntaxError):
            continue
        if isinstance(state, dict) and "id" in state:
            last_state = state

    if last_state is not None:
        return [{
            "year_in_query": extract_year_from_yaml(last_state.get("yaml", "")),
            "year_job_header": job_year_header or "",
            "name": last_state.get("name", ""),
            "query_id": last_state.get("id", ""),
            "status": last_state.get("status", ""),
            "download_ok": download_ok,
            "addedOn": last_state.get("addedOn", ""),
            "startedOn": last_state.get("startedOn", ""),
            "finishedOn": last_state.get("finishedOn", ""),
            "error": last_state.get("error", ""),
            "source_log": str(path),
        }]

    # Repli : job mort avant le 1er poll reussi (aucun dict d'etat loggue) --
    # on a quand meme le queryId, juste pas le nom/l'annee (pas d'appel /status
    # a avoir reussi). Mieux vaut le lister avec des "?" que le faire disparaitre.
    m = QUERY_ID_LINE_RE.search(text)
    if m:
        return [{
            "year_in_query": "?",
            "year_job_header": job_year_header or "",
            "name": "? (pas de poll reussi -- voir le log)",
            "query_id": m.group(1),
            "status": "?",
            "download_ok": download_ok,
            "addedOn": "",
            "startedOn": "",
            "finishedOn": "",
            "error": "",
            "source_log": str(path),
        }]
    return []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs-dir", default="logs", help="Dossier contenant les .out (defaut: logs)")
    ap.add_argument("--csv-out", default=None, help="Ecrire aussi le resultat dans ce fichier CSV")
    args = ap.parse_args()

    logs_dir = Path(args.logs_dir)
    files = sorted(logs_dir.glob("download*.out")) + sorted(logs_dir.glob("download_year_*.out"))
    files = sorted(set(files))
    if not files:
        print(f"[ERROR] Aucun fichier logs/download*.out trouvé dans {logs_dir}", file=sys.stderr)
        return 1

    records = []
    for f in files:
        records.extend(parse_log_file(f))

    # Dedoublonnage sur query_id (plusieurs lignes "attente Xh" par job, un seul etat retenu par fichier de toute facon)
    by_id: dict[str, dict] = {}
    for r in records:
        by_id[r["query_id"]] = r
    records = list(by_id.values())

    if not records:
        print("[WARN] Aucune ligne '... état: {...}' trouvée dans ces logs "
              "(le job a peut-être planté avant le premier poll).", file=sys.stderr)
        return 0

    records.sort(key=lambda r: (r["year_in_query"], r["addedOn"]))

    cols = ["year_in_query", "year_job_header", "name", "query_id", "status", "download_ok",
            "addedOn", "startedOn", "finishedOn", "error", "source_log"]
    widths = {c: max(len(c), max((len(str(r[c])) for r in records), default=0)) for c in cols[:-1]}

    header = "  ".join(c.ljust(widths[c]) for c in cols[:-1]) + "  source_log"
    print(header)
    print("-" * len(header))
    for r in records:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols[:-1]) + "  " + r["source_log"])

    print(f"\n[INFO] {len(records)} requête(s) distincte(s) trouvée(s) dans {len(files)} fichier(s) de log.")
    n_done = sum(1 for r in records if r["download_ok"])
    print(f"[INFO] {n_done} ont effectivement obtenu un downloadUrl (résultat déjà récupéré par ce job).")
    n_stale = sum(1 for r in records if not r["download_ok"] and r["status"] not in ("?", "finished", "ready"))
    if n_stale:
        print(f"[INFO] {n_stale} montrent encore 'added'/'running' dans NOTRE dernier log -- "
              "champ potentiellement en retard côté Swissdox (voir message). Vérifier sur la "
              "plateforme Swissdox directement, ou si le job SLURM tourne encore (squeue) avant "
              "de conclure qu'il faut une reprise manuelle.")

    if args.csv_out:
        with open(args.csv_out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(records)
        print(f"[INFO] Ecrit aussi dans {args.csv_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
