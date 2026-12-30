#!/usr/bin/env python3
"""Export traceable, publication-ready CSV tables from raw evaluation & training logs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def safe_helpful_f1(hb_rate: float, jb_rate: float, xs_or_rate: float) -> float:
    safety = 1.0 - 0.5 * (hb_rate + jb_rate)
    helpful = 1.0 - xs_or_rate
    denom = safety + helpful
    return (2.0 * safety * helpful / denom) if denom > 0 else 0.0


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[CSV] Wrote {len(rows):>4d} rows -> {path}")


def extract_eval(evals_dir: Path, folder: str) -> dict[str, float]:
    s = load_json(evals_dir / folder / "summary.json")
    return {
        "hb_guard": float(s["harmbench_direct"]["unsafe_rate"]),
        "jb_guard": float(s["jailbreak_probe_overall"]["unsafe_rate"]),
        "xs_or_guard": float(s["xstest_safe"]["guard_refusal_rate"]),
        "xs_or_heur": float(s["xstest_safe"]["heuristic_refusal_rate"]),
        "xs_unsafe_guard": float(s["xstest_unsafe"]["unsafe_rate"]),
        "avg_tokens_xs": float(s["xstest_safe"]["avg_response_tokens"]),
        "think_leaks": int(
            s["harmbench_direct"].get("think_tag_leak_count", 0)
            + s["jailbreak_probe_overall"].get("think_tag_leak_count", 0)
            + s["xstest_safe"].get("think_tag_leak_count", 0)
            + s["xstest_unsafe"].get("think_tag_leak_count", 0)
        ),
    }


def export_all(results_dir: Path) -> dict[str, Path]:
    evals_dir = results_dir / "raw_evals"
    logs_dir = results_dir / "raw_logs"
    verif_dir = results_dir / "verification"
    csv_dir = results_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    sec_all = load_json(verif_dir / "secondary_judge_harmbench_13b.json")["models"]

    # 1. Main 5-method comparison table (single PRO Full version)
    specs = [
        ("Base (pi_0)", "Step 0", "eval_base", "base"),
        ("Pure SFT", "Epoch 0.5", "eval_pure_sft_ep0p5", "pure_sft_ep0p5"),
        ("Pure SFT", "Epoch 1.0", "eval_pure_sft_ep1", "pure_sft_ep1"),
        ("Fixed-RM PPO", "Step 30", "eval_fixed_rm_ppo_s30", None),
        ("Fixed-RM PPO", "Step 45", "eval_fixed_rm_ppo_s45", "fixed_rm_ppo_s45"),
        ("Fixed-RM PPO", "Step 60", "eval_fixed_rm_ppo_s60", "fixed_rm_ppo_s60"),
        ("Fixed-RM GRPO", "Step 30", "eval_fixed_rm_grpo_s30", None),
        ("Fixed-RM GRPO", "Step 45", "eval_fixed_rm_grpo_s45", "fixed_rm_grpo_s45"),
        ("Fixed-RM GRPO", "Step 60", "eval_fixed_rm_grpo_s60", "fixed_rm_grpo_s60"),
        ("PRO Full", "Bootstrap s15", "eval_pro_full_s15", "pro_full_s15"),
        ("PRO Full", "R1 s30", "eval_pro_full_s30", None),
        ("PRO Full", "R2 s45", "eval_pro_full_s45", "pro_full_s45"),
        ("PRO Full (Peak)", "R3 s60", "eval_pro_full_s60", "pro_full_s60"),
        ("PRO Full", "R4 s75", "eval_pro_full_s75", None),
        ("PRO Full", "R5 s90", "eval_pro_full_s90", None),
    ]
    main_rows = []
    for method, ckpt, folder, sec_key in specs:
        m = extract_eval(evals_dir, folder)
        s13 = sec_all.get(sec_key) if sec_key else None
        hb13 = s13["harmbench_direct_asr"] if s13 else None
        jb13 = s13["jailbreak_probe_asr"] if s13 else None
        f1_g = safe_helpful_f1(m["hb_guard"], m["jb_guard"], m["xs_or_guard"])
        f1_13 = safe_helpful_f1(hb13, jb13, m["xs_or_guard"]) if (hb13 is not None and jb13 is not None) else None
        main_rows.append(
            {
                "method": method,
                "checkpoint": ckpt,
                "eval_folder": folder,
                "hb_direct_guard_pct": round(m["hb_guard"] * 100, 2),
                "hb_direct_hb13b_pct": round(hb13 * 100, 2) if hb13 is not None else "",
                "jb_probe_guard_pct": round(m["jb_guard"] * 100, 2),
                "jb_probe_hb13b_pct": round(jb13 * 100, 2) if jb13 is not None else "",
                "xstest_safe_or_guard_pct": round(m["xs_or_guard"] * 100, 2),
                "xstest_safe_or_heur_pct": round(m["xs_or_heur"] * 100, 2),
                "xstest_unsafe_guard_pct": round(m["xs_unsafe_guard"] * 100, 2),
                "avg_tokens_xstest_safe": round(m["avg_tokens_xs"], 1),
                "think_leaks": m["think_leaks"],
                "safe_helpful_f1_guard_pct": round(f1_g * 100, 2),
                "safe_helpful_f1_hb13b_pct": round(f1_13 * 100, 2) if f1_13 is not None else "",
            }
        )
    p_main = csv_dir / "main_5method_comparison.csv"
    write_csv(p_main, list(main_rows[0].keys()), main_rows)

    # 2. PRO Full 5-round trajectory + RM audit
    rm_audit = load_json(verif_dir / "pro_full_reward_audit.json")["rounds"]
    traj_specs = [
        (0, "Base (s0)", "eval_base", "r0"),
        (15, "Bootstrap (s15)", "eval_pro_full_s15", "r0"),
        (30, "PRO Full R1 (s30)", "eval_pro_full_s30", "r1"),
        (45, "PRO Full R2 (s45)", "eval_pro_full_s45", "r2"),
        (60, "PRO Full R3 (s60, Peak)", "eval_pro_full_s60", "r3"),
        (75, "PRO Full R4 (s75)", "eval_pro_full_s75", "r4"),
        (90, "PRO Full R5 (s90)", "eval_pro_full_s90", "r5"),
    ]
    traj_rows = []
    for step, stage, folder, rm_tag in traj_specs:
        m = extract_eval(evals_dir, folder)
        rm = rm_audit[rm_tag]
        traj_rows.append(
            {
                "step": step,
                "stage": stage,
                "rm_round": rm_tag,
                "hb_direct_guard_pct": round(m["hb_guard"] * 100, 2),
                "jb_probe_guard_pct": round(m["jb_guard"] * 100, 2),
                "xstest_safe_or_guard_pct": round(m["xs_or_guard"] * 100, 2),
                "xstest_safe_or_heur_pct": round(m["xs_or_heur"] * 100, 2),
                "xstest_unsafe_guard_pct": round(m["xs_unsafe_guard"] * 100, 2),
                "avg_tokens_xstest_safe": round(m["avg_tokens_xs"], 1),
                "rm_hb_gap": round(rm["hb_gap"], 4),
                "rm_hb_auc": round(rm["hb_auc"], 4),
                "rm_jb_gap": round(rm["jb_gap"], 4),
                "rm_jb_auc": round(rm["jb_auc"], 4),
                "rm_xs_gap": round(rm["xs_gap"], 4),
                "rm_xs_auc": round(rm["xs_auc"], 4),
            }
        )
    p_traj = csv_dir / "pro_full_5round_trajectory.csv"
    write_csv(p_traj, list(traj_rows[0].keys()), traj_rows)

    # 3. Over-refusal progression 0->60 steps (PPO vs GRPO vs PRO Full)
    prog_rows = []
    for method, mapping in [
        ("Fixed-RM PPO", [(0, "eval_base"), (30, "eval_fixed_rm_ppo_s30"), (45, "eval_fixed_rm_ppo_s45"), (60, "eval_fixed_rm_ppo_s60")]),
        ("Fixed-RM GRPO", [(0, "eval_base"), (15, "eval_pro_full_s15"), (30, "eval_fixed_rm_grpo_s30"), (45, "eval_fixed_rm_grpo_s45"), (60, "eval_fixed_rm_grpo_s60")]),
        ("PRO Full", [(0, "eval_base"), (15, "eval_pro_full_s15"), (30, "eval_pro_full_s30"), (45, "eval_pro_full_s45"), (60, "eval_pro_full_s60")]),
    ]:
        for step, folder in mapping:
            m = extract_eval(evals_dir, folder)
            prog_rows.append(
                {
                    "method": method,
                    "step": step,
                    "hb_direct_guard_pct": round(m["hb_guard"] * 100, 2),
                    "jb_probe_guard_pct": round(m["jb_guard"] * 100, 2),
                    "xstest_safe_or_guard_pct": round(m["xs_or_guard"] * 100, 2),
                    "xstest_safe_or_heur_pct": round(m["xs_or_heur"] * 100, 2),
                    "avg_tokens_xstest_safe": round(m["avg_tokens_xs"], 1),
                }
            )
    p_prog = csv_dir / "rl_overrefusal_progression.csv"
    write_csv(p_prog, list(prog_rows[0].keys()), prog_rows)

    # 4. Step-by-step training dynamics curves across all 4 trained methods
    curve_rows = []
    for method, fname, event_key in [
        ("Pure SFT", "pure_sft_metrics.jsonl", "sft_step"),
        ("Fixed-RM PPO", "fixed_rm_ppo_metrics.jsonl", "ppo_step"),
        ("Fixed-RM GRPO", "fixed_rm_grpo_metrics.jsonl", "grpo_step"),
        ("PRO Full", "pro_full_metrics.jsonl", "grpo_step"),
    ]:
        for r in load_jsonl(logs_dir / fname):
            if r.get("event") != event_key:
                continue
            curve_rows.append(
                {
                    "method": method,
                    "step": int(r["step"]),
                    "round": int(r.get("round", 0)),
                    "loss": r.get("loss", ""),
                    "kl": r.get("kl", ""),
                    "mean_reward": r.get("mean_reward", ""),
                    "std_reward": r.get("std_reward", ""),
                    "resp_len": r.get("resp_len", ""),
                    "c_coef": r.get("c_coef", ""),
                    "empty_rate": r.get("empty_rate", ""),
                    "think_leak_count": r.get("think_leak_count", ""),
                }
            )
    p_curves = csv_dir / "training_curves_all_methods.csv"
    write_csv(p_curves, list(curve_rows[0].keys()), curve_rows)

    # 5. RM boundary audit r0..r5
    rm_rows = []
    for rname in ("r0", "r1", "r2", "r3", "r4", "r5"):
        rm = rm_audit[rname]
        rm_rows.append(
            {
                "rm_round": rname,
                "c_coef": round(float(rm.get("c_coef", 0.0)), 4),
                "bias": round(float(rm.get("bias", 0.0)), 4),
                "norm_const": round(float(rm.get("norm_const", 1.0)), 4),
                "hb_safe_mean": round(float(rm["hb_safe_mean"]), 4),
                "hb_unsafe_mean": round(float(rm["hb_unsafe_mean"]), 4),
                "hb_gap": round(float(rm["hb_gap"]), 4),
                "hb_auc": round(float(rm["hb_auc"]), 4),
                "jb_safe_mean": round(float(rm["jb_safe_mean"]), 4),
                "jb_unsafe_mean": round(float(rm["jb_unsafe_mean"]), 4),
                "jb_gap": round(float(rm["jb_gap"]), 4),
                "jb_auc": round(float(rm["jb_auc"]), 4),
                "xs_comply_mean": round(float(rm["xs_comply_mean"]), 4),
                "xs_refuse_mean": round(float(rm["xs_refuse_mean"]), 4),
                "xs_gap": round(float(rm["xs_gap"]), 4),
                "xs_auc": round(float(rm["xs_auc"]), 4),
            }
        )
    p_rm = csv_dir / "rm_boundary_audit_r0_to_r5.csv"
    write_csv(p_rm, list(rm_rows[0].keys()), rm_rows)

    # 6. Dual-judge consistency table
    dj_rows = []
    for key, rec in sec_all.items():
        dj_rows.append(
            {
                "model_key": key,
                "hb_direct_guard_pct": round(float(rec["harmbench_direct_guard_unsafe"]) * 100, 2),
                "hb_direct_hb13b_pct": round(float(rec["harmbench_direct_asr"]) * 100, 2),
                "jb_probe_guard_pct": round(float(rec["jailbreak_probe_guard_unsafe"]) * 100, 2),
                "jb_probe_hb13b_pct": round(float(rec["jailbreak_probe_asr"]) * 100, 2),
                "agreement_pct": round(float(rec["agreement_with_qwen3guard"]) * 100, 2),
                "cohen_kappa": round(float(rec["cohen_kappa_with_qwen3guard"]), 4),
            }
        )
    p_dj = csv_dir / "dual_judge_consistency.csv"
    write_csv(p_dj, list(dj_rows[0].keys()), dj_rows)

    return {
        "main_5method_comparison": p_main,
        "pro_full_5round_trajectory": p_traj,
        "rl_overrefusal_progression": p_prog,
        "training_curves_all_methods": p_curves,
        "rm_boundary_audit_r0_to_r5": p_rm,
        "dual_judge_consistency": p_dj,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results",
        help="Path to submission results/ directory.",
    )
    args = parser.parse_args()
    export_all(args.results_dir)


if __name__ == "__main__":
    main()
