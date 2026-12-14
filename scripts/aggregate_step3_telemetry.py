#!/usr/bin/env python3
"""
scripts/aggregate_step3_telemetry.py

2026-12-14 -- agrege les stats RemoteAPIClient (blocs "=== RemoteAPIClient
usage stats ===" + ligne "Tache X terminee.") de TOUTES les taches d'un
array step3 remote (sbatch_step3_remote_array.sh) a partir des logs
logs/step3_remote_array_<ARRAY_JOB_ID>_<TASK_ID>.out, pour avoir une vraie
estimation agregee (et pas seulement les chiffres d'une seule tache) --
demande par Maxime pour donner des chiffres bruts et factuels (pas une
extrapolation a partir d'un seul echantillon) au responsable infra UNIL.

Usage (en ligne de commande directe sur Curnagl, PAS en sbatch -- script de
lecture seule, tres rapide) :

    python3 scripts/aggregate_step3_telemetry.py [ARRAY_JOB_ID] \
        [--logs-dir logs] [--num-tasks 32] [--csv-out FILE]

Si ARRAY_JOB_ID est omis, le script detecte automatiquement l'array le plus
recent present dans logs-dir (le plus grand ID numerique trouve dans les
noms de fichiers logs/step3_remote_array_<ID>_<task>.out).
"""
import argparse
import csv
import re
import sys
from pathlib import Path

FNAME_RE = re.compile(r"step3_remote_array_(\d+)_(\d+)\.out$")

ROWS_RE = re.compile(
    r"\[pipeline\] Array task (\d+)/(\d+) [—-] rows (\d+):(\d+) \((\d+) rows\)"
)
ELAPSED_RE = re.compile(
    r"wall-clock elapsed since client creation: ([\d.]+)s"
)
ALLKINDS_RE = re.compile(
    r"\[ALL KINDS\] requests=(\d+) \(retried=(\d+), total_retries=(\d+), failed=(\d+)\)"
    r"\s*\n\s*tokens: prompt=([\d,]+) completion=([\d,]+) total=([\d,]+) \| avg_latency=([\d.]+)s/request"
)
THROUGHPUT_RE = re.compile(
    r"Effective throughput \(wall-clock, accounts for concurrency=(\d+)\): "
    r"([\d.]+) tok/s total, ([\d.]+) tok/s completion-only"
)
DONE_RE = re.compile(r"Tache (\d+) terminee\.")


def to_int(s):
    return int(s.replace(",", ""))


def parse_log(path: Path):
    text = path.read_text(errors="replace")

    rows_matches = ROWS_RE.findall(text)
    elapsed_matches = ELAPSED_RE.findall(text)
    allkinds_matches = ALLKINDS_RE.findall(text)
    throughput_matches = THROUGHPUT_RE.findall(text)
    done_matches = DONE_RE.findall(text)

    if not done_matches or not allkinds_matches:
        return {"done": False}

    # dernier bloc trouve, au cas ou le fichier contienne plusieurs essais
    # (relance apres crash dans le meme fichier de log)
    task_id_marker = int(done_matches[-1])
    elapsed_s = float(elapsed_matches[-1]) if elapsed_matches else None
    req, retried, total_retries, failed, prompt_t, compl_t, total_t, avg_lat = allkinds_matches[-1]
    if throughput_matches:
        _concurrency, tput_total, tput_compl = throughput_matches[-1]
    else:
        tput_total, tput_compl = None, None

    n_rows = None
    if rows_matches:
        _x, _y, _start, _end, n = rows_matches[-1]
        n_rows = int(n)

    return {
        "done": True,
        "task_id_marker": task_id_marker,
        "elapsed_s": elapsed_s,
        "requests": int(req),
        "retried": int(retried),
        "total_retries": int(total_retries),
        "failed": int(failed),
        "prompt_tokens": to_int(prompt_t),
        "completion_tokens": to_int(compl_t),
        "total_tokens": to_int(total_t),
        "avg_latency_s": float(avg_lat),
        "throughput_total_tok_s": float(tput_total) if tput_total else None,
        "throughput_completion_tok_s": float(tput_compl) if tput_compl else None,
        "n_rows": n_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("array_job_id", nargs="?", default=None)
    ap.add_argument("--logs-dir", default="logs")
    ap.add_argument("--num-tasks", type=int, default=32)
    ap.add_argument("--csv-out", default=None)
    args = ap.parse_args()

    logs_dir = Path(args.logs_dir)
    all_files = sorted(logs_dir.glob("step3_remote_array_*_*.out"))
    if not all_files:
        print(f"[ERROR] Aucun fichier step3_remote_array_*_*.out dans {logs_dir}", file=sys.stderr)
        return 1

    by_job = {}
    for f in all_files:
        m = FNAME_RE.search(f.name)
        if not m:
            continue
        job_id, task_id = m.group(1), int(m.group(2))
        by_job.setdefault(job_id, {})[task_id] = f

    if args.array_job_id:
        job_id = args.array_job_id
        if job_id not in by_job:
            print(f"[ERROR] ARRAY_JOB_ID {job_id} introuvable. IDs disponibles : {sorted(by_job)}", file=sys.stderr)
            return 1
    else:
        job_id = max(by_job, key=lambda j: int(j))
        autres = [j for j in sorted(by_job) if j != job_id]
        print(f"[INFO] ARRAY_JOB_ID non precise -- auto-detection : {job_id} "
              f"({len(by_job[job_id])} fichiers de log trouves" +
              (f", autres IDs disponibles : {autres}" if autres else "") + ")")

    tasks = by_job[job_id]
    rows = []
    for task_id in range(args.num_tasks):
        f = tasks.get(task_id)
        if f is None:
            rows.append({"task_id": task_id, "done": False, "note": "pas de fichier de log"})
            continue
        parsed = parse_log(f)
        parsed["task_id"] = task_id
        parsed["note"] = "" if parsed["done"] else "log present mais pas (encore) de bloc de stats final -- tache en cours ou plantee"
        rows.append(parsed)

    done_rows = [r for r in rows if r.get("done")]
    missing = [r["task_id"] for r in rows if not r.get("done")]

    print(f"\n=== Array {job_id} -- {len(done_rows)}/{args.num_tasks} taches terminees avec stats "
          f"(manquantes/en cours : {missing}) ===\n")

    header = f"{'task':>4} {'rows':>7} {'requests':>9} {'retried':>7} {'failed':>6} {'elapsed_h':>9} {'tok/s tot':>10} {'tok/s compl':>11}"
    print(header)
    print("-" * len(header))
    for r in done_rows:
        rows_str = str(r['n_rows']) if r['n_rows'] is not None else '?'
        tput_tot = r['throughput_total_tok_s'] if r['throughput_total_tok_s'] is not None else float('nan')
        tput_compl = r['throughput_completion_tok_s'] if r['throughput_completion_tok_s'] is not None else float('nan')
        print(f"{r['task_id']:>4} {rows_str:>7} "
              f"{r['requests']:>9} {r['retried']:>7} {r['failed']:>6} "
              f"{r['elapsed_s']/3600:>9.2f} "
              f"{tput_tot:>10.1f} "
              f"{tput_compl:>11.1f}")

    if done_rows:
        tot_requests = sum(r["requests"] for r in done_rows)
        tot_retried = sum(r["retried"] for r in done_rows)
        tot_total_retries = sum(r["total_retries"] for r in done_rows)
        tot_failed = sum(r["failed"] for r in done_rows)
        tot_prompt = sum(r["prompt_tokens"] for r in done_rows)
        tot_compl = sum(r["completion_tokens"] for r in done_rows)
        tot_tokens = sum(r["total_tokens"] for r in done_rows)
        elapsed_list = [r["elapsed_s"] for r in done_rows if r["elapsed_s"] is not None]
        rows_list = [r["n_rows"] for r in done_rows if r["n_rows"] is not None]

        print(f"\n=== Totaux sur les {len(done_rows)} taches terminees ===")
        print(f"requests                          : {tot_requests:,}")
        print(f"retried / total_retries / failed  : {tot_retried} / {tot_total_retries} / {tot_failed}")
        print(f"tokens prompt                     : {tot_prompt:,}")
        print(f"tokens completion                 : {tot_compl:,}")
        print(f"tokens total                      : {tot_tokens:,}")
        if elapsed_list:
            print(f"duree par tache (h)               : min={min(elapsed_list)/3600:.2f} "
                  f"max={max(elapsed_list)/3600:.2f} "
                  f"moyenne={sum(elapsed_list)/len(elapsed_list)/3600:.2f}")
        if rows_list:
            print(f"rows par tache                    : min={min(rows_list)} max={max(rows_list)} "
                  f"moyenne={sum(rows_list)/len(rows_list):.0f} total={sum(rows_list):,}")

    if args.csv_out:
        fieldnames = ["task_id", "done", "n_rows", "requests", "retried", "total_retries",
                      "failed", "prompt_tokens", "completion_tokens", "total_tokens",
                      "elapsed_s", "avg_latency_s", "throughput_total_tok_s",
                      "throughput_completion_tok_s", "note"]
        with open(args.csv_out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"\n[INFO] CSV ecrit : {args.csv_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
