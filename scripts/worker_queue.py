#!/usr/bin/env python3
"""Priority work-queue runner for CoMoR 2.0 Stage 1 across Slurm GPU workers.

Each claimed cell runs in a fresh Python subprocess to guarantee deterministic RNG,
clean CUDA memory state, and isolated per-run logs, then refreshes stage1_summary.{md,json}.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = Path(
    "/gpfs/work/cpt/jiachenhou23/CoMoR/02_llm_diagnostic_experiments/MSE-Router-Qwen2.5-7B/.venv/bin/python"
)


def prioritized_cells(mode: str = "lora") -> list[tuple[str, str, int, str]]:
    cells: list[tuple[str, str, int, str]] = []
    # Wave 1: Seed 1111 paired core (G and C first so reference utility pairs immediately) + C_post
    for variant in ("G", "C", "T", "P", "C_post"):
        for dataset in ("mosi", "sims"):
            cells.append((dataset, variant, 1111, mode))
    # Wave 2 & 3: Seeds 2222 and 3333 paired core
    for seed in (2222, 3333):
        for variant in ("G", "C", "T", "P"):
            for dataset in ("mosi", "sims"):
                cells.append((dataset, variant, seed, mode))
    return cells


def remaining_slurm_seconds() -> float | None:
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        return None
    try:
        out = subprocess.check_output(
            ["squeue", "-h", "-j", str(job_id), "-o", "%L"],
            text=True,
            timeout=10,
        ).strip()
    except Exception:
        return None
    if not out or out in ("UNLIMITED", "INVALID"):
        return None
    # Parse [D-]HH:MM:SS or MM:SS
    days = 0
    if "-" in out:
        d_part, out = out.split("-", 1)
        days = int(d_part)
    parts = [int(p) for p in out.split(":")]
    if len(parts) == 3:
        secs = parts[0] * 3600 + parts[1] * 60 + parts[2]
    elif len(parts) == 2:
        secs = parts[0] * 60 + parts[1]
    else:
        return None
    return float(days * 86400 + secs)


def refresh_summary(output_dir: Path, mode: str) -> None:
    lock_path = output_dir / ".summary_refresh.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        subprocess.run(
            [
                str(PYTHON_BIN),
                "-B",
                str(ROOT / "scripts" / "aggregate_stage1.py"),
                "--output-dir",
                str(output_dir),
                "--backbone-mode",
                mode,
            ],
            cwd=str(ROOT),
            check=False,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--backbone-mode", choices=("lora", "frozen"), default="lora")
    parser.add_argument("--min-remaining-minutes", type=float, default=150.0)
    parser.add_argument("--max-cells", type=int, default=26)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    claims_dir = output_dir / ".claims"
    logs_dir = output_dir / "logs"
    claims_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    job_tag = os.environ.get("SLURM_JOB_ID", f"pid{os.getpid()}")
    host = os.uname().nodename
    cells = prioritized_cells(args.backbone_mode)
    completed_by_worker = 0

    print(f"[worker {job_tag}@{host}] Starting queue loop over {len(cells)} Stage 1 cells", flush=True)

    for dataset, variant, seed, mode in cells:
        if completed_by_worker >= args.max_cells:
            print(f"[worker {job_tag}] Reached max_cells={args.max_cells}, exiting cleanly.", flush=True)
            break

        rem = remaining_slurm_seconds()
        if rem is not None and rem < args.min_remaining_minutes * 60:
            print(
                f"[worker {job_tag}] Remaining walltime {rem/60:.1f}m < {args.min_remaining_minutes}m; stopping cleanly.",
                flush=True,
            )
            break

        run_dir = output_dir / dataset / mode / variant / f"seed_{seed}"
        if (run_dir / "evaluation.json").is_file():
            continue

        claim_file = claims_dir / f"{dataset}_{mode}_{variant}_seed_{seed}.atomic_lock"
        try:
            fd = os.open(str(claim_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            continue

        try:
            if (run_dir / "evaluation.json").is_file():
                continue

            evaluate_only = (
                (run_dir / "training.json").is_file()
                and (run_dir / "best_valid_mae.pt").is_file()
                and not (run_dir / "evaluation.json").is_file()
            )
            if (run_dir / "manifest.json").is_file() and not evaluate_only:
                print(
                    f"[worker {job_tag}] Skipping partial run needing manual inspection: {run_dir}",
                    flush=True,
                )
                continue

            os.write(
                fd,
                f"job={job_tag} host={host} start={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n".encode("utf-8"),
            )
            os.fsync(fd)

            cell_log = logs_dir / f"cell_{dataset}_{mode}_{variant}_s{seed}_job{job_tag}.log"
            cmd = [
                str(PYTHON_BIN),
                "-B",
                str(ROOT / "scripts" / "run_stage1.py"),
                "--dataset",
                dataset,
                "--variant",
                variant,
                "--seed",
                str(seed),
                "--backbone-mode",
                mode,
                "--output-dir",
                str(output_dir),
            ]
            if evaluate_only:
                cmd.append("--evaluate-only")

            t0 = time.monotonic()
            print(
                f"[worker {job_tag}@{host}] Running {dataset}/{mode}/{variant}/seed_{seed} -> {cell_log.name}",
                flush=True,
            )
            env = os.environ.copy()
            env.update(
                {
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONUNBUFFERED": "1",
                    "OMP_NUM_THREADS": "2",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                }
            )
            with cell_log.open("a", encoding="utf-8") as log_stream:
                proc = subprocess.run(cmd, cwd=str(ROOT), stdout=log_stream, stderr=subprocess.STDOUT, env=env)
            elapsed = time.monotonic() - t0

            if proc.returncode == 0:
                completed_by_worker += 1
                print(
                    f"[worker {job_tag}@{host}] Completed {dataset}/{mode}/{variant}/seed_{seed} in {elapsed/60:.1f}m",
                    flush=True,
                )
                refresh_summary(output_dir, mode)
            else:
                print(
                    f"[worker {job_tag}@{host}] FAILED {dataset}/{mode}/{variant}/seed_{seed} (rc={proc.returncode}) after {elapsed/60:.1f}m; see {cell_log}",
                    flush=True,
                )
        finally:
            try:
                os.close(fd)
            except OSError:
                pass
            if not (run_dir / "evaluation.json").is_file() and not (run_dir / "manifest.json").is_file():
                claim_file.unlink(missing_ok=True)

    print(f"[worker {job_tag}@{host}] Finished queue pass (completed {completed_by_worker} cells).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
