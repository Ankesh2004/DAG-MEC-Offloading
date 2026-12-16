"""
Parallel, resumable execution of independent jobs.

A job is a dict of plain values that also identifies it. Every finished job is appended to results/<name>.jsonl as one
line holding the job and its result, so an interrupted experiment continues where it stopped when it is started again.
Environment: WORKERS = number of processes (default: all CPUs but one), RESULTS_DIR = output folder.
"""
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

RESULTS = Path(os.environ.get("RESULTS_DIR", Path(__file__).resolve().parent.parent / "results"))


def _read(path):
    records = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    records.append(json.loads(line))
                except ValueError:                  # line cut off by an interruption: the job is repeated
                    pass
    return records


def load(name):
    """All records of an experiment."""
    path = RESULTS / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found: run the experiment first (see README.md)")
    return _read(path)


def _key(job):
    return json.dumps(job, sort_keys=True)


class _Work:
    """work(job) together with the job, usable in worker processes."""

    def __init__(self, work):
        self.work = work

    def __call__(self, job):
        return job, self.work(job)


def run(name, jobs, work):
    """Compute work(job) -> dict for all jobs that are not finished yet."""
    path = RESULTS / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    records = _read(path)
    tmp = path.with_suffix(".tmp")                  # rewrite the file without a cut-off line
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    os.replace(tmp, path)
    done = {_key(r["job"]) for r in records}
    todo = [j for j in jobs if _key(j) not in done]
    workers = int(os.environ.get("WORKERS", max(1, (os.cpu_count() or 2) - 1)))
    print(f"{name}: {len(todo)} jobs to do ({len(done)} done), {workers} workers", flush=True)
    if not todo:
        return
    start = time.time()
    with open(path, "a", encoding="utf-8") as f, mp.Pool(min(workers, len(todo))) as pool:
        for i, (job, result) in enumerate(pool.imap_unordered(_Work(work), todo), start=1):
            f.write(json.dumps(dict(job=job, **result)) + "\n")
            f.flush()
            print(f"  {i}/{len(todo)}  {time.time() - start:6.0f} s  {job}", flush=True)


def report(name, lines):
    """Print a text report and store it as results/<name>.txt."""
    text = "\n".join(lines)
    print(text)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
