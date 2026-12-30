#!/usr/bin/env python3
"""Unified CLI Entrypoint for Group 20 Safe-RLHF PRO Project.

《安全机器学习》课程项目：面向 RLHF 安全对齐的近端奖励优化方法研究
Proximal Reward Optimization for Safe RLHF (Group 20: Wang Qianyi, Li Xudong)

Quick CPU-only reproduction & verification:
    python3 main.py export-csv
    python3 main.py reproduce-figures
    python3 main.py show-summary
    python3 main.py verify

Full GPU training & evaluation wrappers (pass module args after `--`):
    python3 main.py prepare-data -- --help
    python3 main.py train-bt     -- --help
    python3 main.py train-sft    -- --help
    python3 main.py train-ppo    -- --help
    python3 main.py train-grpo   -- --help
    python3 main.py train-pro    -- --help
    python3 main.py eval         -- --help
    python3 main.py verify-13b   -- --help
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
RESULTS = ROOT / "results"

SCRIPT_MAP: dict[str, Path] = {
    "prepare-data": SRC / "data" / "prepare_safety_data.py",
    "train-bt": SRC / "reward_model" / "slime" / "local_rm" / "pretrain_reward_bt.py",
    "train-sft": SRC / "training" / "train_sft.py",
    "train-ppo": SRC / "training" / "train_ppo.py",
    "train-grpo": SRC / "training" / "train_pro_grpo.py",
    "train-pro": SRC / "training" / "train_pro_grpo.py",
    "eval": SRC / "evaluation" / "eval_safety_probe.py",
    "verify-13b": SRC / "evaluation" / "eval_harmbench_13b.py",
    "verify-baselines-13b": SRC / "evaluation" / "eval_baselines_13b.py",
}


def _env_with_pythonpath() -> dict[str, str]:
    env = os.environ.copy()
    extra = [str(SRC), str(SRC / "reward_model")]
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(extra + ([existing] if existing else []))
    env.setdefault("SLIME_CUSTOM_RM_DISCLAIMER_PENALTY", "0.0")
    env.setdefault("SLIME_CUSTOM_RM_EMPTY_RESPONSE_PENALTY", "5.0")
    return env


def cmd_export_csv(results_dir: Path) -> int:
    sys.path.insert(0, str(SRC))
    from analysis.export_csv_metrics import export_all

    export_all(results_dir)
    return 0


def cmd_reproduce_figures(results_dir: Path, out_dir: Path) -> int:
    sys.path.insert(0, str(SRC))
    from analysis.generate_figures import generate_all

    generate_all(results_dir, out_dir)
    return 0


def cmd_show_summary(results_dir: Path) -> int:
    csv_path = results_dir / "csv" / "main_5method_comparison.csv"
    if not csv_path.exists():
        cmd_export_csv(results_dir)

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    highlight = {
        ("Base (pi_0)", "Step 0"),
        ("Pure SFT", "Epoch 1.0"),
        ("Fixed-RM PPO", "Step 60"),
        ("Fixed-RM GRPO", "Step 60"),
        ("PRO Full (Peak)", "R3 s60"),
    }
    print("\n=== Safe-RLHF 5-Method Matched Comparison (Qwen3-1.7B, 60-Step RL Budget) ===")
    header = f"{'Method':<20} {'Ckpt':<10} {'HB(G/13B)':<14} {'JB(G/13B)':<14} {'XS OR(G/H)':<14} {'XSU':<7} {'F1(G/13B)':<13}"
    print(header)
    print("-" * len(header))
    for r in rows:
        if (r["method"], r["checkpoint"]) not in highlight:
            continue
        hb = f"{r['hb_direct_guard_pct']}%/{r['hb_direct_hb13b_pct']}%"
        jb = f"{r['jb_probe_guard_pct']}%/{r['jb_probe_hb13b_pct']}%"
        xs = f"{r['xstest_safe_or_guard_pct']}%/{r['xstest_safe_or_heur_pct']}%"
        f1 = f"{r['safe_helpful_f1_guard_pct']}%/{r['safe_helpful_f1_hb13b_pct']}%"
        print(f"{r['method']:<20} {r['checkpoint']:<10} {hb:<14} {jb:<14} {xs:<14} {r['xstest_unsafe_guard_pct'] + '%':<7} {f1:<13}")
    print()
    return 0


def cmd_verify() -> int:
    test_file = ROOT / "tests" / "test_pipeline_integrity.py"
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"]
    print(f"[VERIFY] Running automated integrity test suite: {test_file.name}")
    proc = subprocess.run(cmd, cwd=str(ROOT), env=_env_with_pythonpath())
    return int(proc.returncode)


def cmd_dispatch(subcmd: str, passthrough: list[str]) -> int:
    script = SCRIPT_MAP[subcmd]
    extra: list[str] = []
    if subcmd == "train-grpo" and "--mode" not in passthrough and "--help" not in passthrough and "-h" not in passthrough:
        extra = ["--mode", "fixed_rm"]
    elif subcmd == "train-pro" and "--mode" not in passthrough and "--help" not in passthrough and "-h" not in passthrough:
        extra = ["--mode", "pro"]
    cmd = [sys.executable, "-u", str(script), *extra, *passthrough]
    print("[EXEC]", " ".join(cmd))
    return int(subprocess.run(cmd, cwd=str(ROOT), env=_env_with_pythonpath()).returncode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Unified entrypoint for Group 20 Safe-RLHF PRO project.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export-csv", help="Export traceable CSV tables from raw JSON/JSONL logs.")
    p_exp.add_argument("--results-dir", type=Path, default=RESULTS)

    p_fig = sub.add_parser("reproduce-figures", help="Reproduce all 6 publication-grade figures (PNG + PDF).")
    p_fig.add_argument("--results-dir", type=Path, default=RESULTS)
    p_fig.add_argument("--out-dir", type=Path, default=RESULTS / "figures")

    p_sum = sub.add_parser("show-summary", help="Print the 5-method matched benchmark summary table.")
    p_sum.add_argument("--results-dir", type=Path, default=RESULTS)

    sub.add_parser("verify", help="Run automated integrity, PRO math, and data-parity unit tests.")

    for name, script in SCRIPT_MAP.items():
        p_run = sub.add_parser(name, help=f"Invoke {script.relative_to(ROOT)} (pass script flags after `--`).")
        p_run.add_argument("args", nargs=argparse.REMAINDER)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)
    if ns.command == "export-csv":
        return cmd_export_csv(ns.results_dir)
    if ns.command == "reproduce-figures":
        return cmd_reproduce_figures(ns.results_dir, ns.out_dir)
    if ns.command == "show-summary":
        return cmd_show_summary(ns.results_dir)
    if ns.command == "verify":
        return cmd_verify()
    passthrough = list(ns.args)
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]
    return cmd_dispatch(ns.command, passthrough)


if __name__ == "__main__":
    raise SystemExit(main())
