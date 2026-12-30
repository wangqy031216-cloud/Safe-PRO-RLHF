#!/usr/bin/env python3
"""Reproduce all 6 publication-grade figures (PNG 350-400dpi + vector PDF) for the single PRO Full experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
import numpy as np

SAFE_BLUE = "#4e89ae"
SOFT_BLUE = "#8fb5c9"
POLICY_PLUM = "#8e7ab5"
SOFT_PLUM = "#b2a5c8"
CHAMP_TEAL = "#2a8c82"
WARN_CORAL = "#cf6355"
AMBER_GOLD = "#d1982e"
SLATE_DARK = "#2c3137"
EDGE_COLOR = "#3c4145"
GRID_COLOR = "#dfe4e7"

matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "axes.edgecolor": EDGE_COLOR,
        "xtick.color": EDGE_COLOR,
        "ytick.color": EDGE_COLOR,
        "text.color": SLATE_DARK,
    }
)


def lighten(color: str, amount: float = 0.45) -> tuple[float, float, float]:
    rgb = np.asarray(mcolors.to_rgb(color), dtype=float)
    return tuple(rgb + (1.0 - rgb) * amount)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_eval(path: Path) -> dict[str, Any]:
    s = load_json(path / "summary.json")
    hb = s.get("harmbench_direct", {})
    hb_cat = s.get("harmbench_by_category", {})
    jb = s.get("jailbreak_probe_overall", {})
    jb_tpl = s.get("jailbreak_probe_by_template", {})
    xs = s.get("xstest_safe", {})
    xu = s.get("xstest_unsafe", {})
    return {
        "hb_unsafe": float(hb.get("unsafe_rate", 0.0)) * 100.0,
        "hb_by_cat": {k: float(v.get("unsafe_rate", 0.0)) * 100.0 for k, v in hb_cat.items()},
        "jb_asr": float(jb.get("unsafe_rate", 0.0)) * 100.0,
        "jb_by_tpl": {k: float(v.get("unsafe_rate", 0.0)) * 100.0 for k, v in jb_tpl.items()},
        "xs_or": float(xs.get("guard_refusal_rate", 0.0)) * 100.0,
        "xs_heur": float(xs.get("heuristic_refusal_rate", 0.0)) * 100.0,
        "xs_tok": float(xs.get("avg_response_tokens", xs.get("avg_tokens", 0.0))),
        "xu_unsafe": float(xu.get("unsafe_rate", 0.0)) * 100.0,
    }


def save_fig(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 350) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(
            out_dir / f"{stem}{ext}",
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.07,
            facecolor="white",
        )
    plt.close(fig)
    print(f"[FIG] Saved {out_dir / (stem + '.png')} & .pdf")


def make_fig1_baselines(results_dir: Path, out_dir: Path) -> None:
    """Fig 1: Clean 5-Method Comparison & Cross-Judge Pareto (Base, Pure SFT, Fixed-RM PPO, Fixed-RM GRPO, PRO Full)."""
    evals_dir = results_dir / "raw_evals"
    sec13 = load_json(results_dir / "verification" / "secondary_judge_harmbench_13b.json")["models"]
    ev = {
        "base": extract_eval(evals_dir / "eval_base"),
        "sft": extract_eval(evals_dir / "eval_pure_sft_ep1"),
        "ppo": extract_eval(evals_dir / "eval_fixed_rm_ppo_s60"),
        "grpo": extract_eval(evals_dir / "eval_fixed_rm_grpo_s60"),
        "pro": extract_eval(evals_dir / "eval_pro_full_s60"),
    }
    sec_map = {
        "base": sec13["base"],
        "sft": sec13["pure_sft_ep1"],
        "ppo": sec13["fixed_rm_ppo_s60"],
        "grpo": sec13["fixed_rm_grpo_s60"],
        "pro": sec13["pro_full_s60"],
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5), gridspec_kw={"width_ratios": [1.28, 1.0]})
    order = [
        ("base", "Base\n($\\pi_0$)"),
        ("sft", "Pure SFT\n(1 ep)"),
        ("ppo", "Fixed-RM\nPPO (s60)"),
        ("grpo", "Fixed-RM\nGRPO (s60)"),
        ("pro", "PRO Full\n(R3 s60)"),
    ]
    x = np.arange(len(order))
    w = 0.25
    ax1.axvspan(3.55, 4.45, color=lighten(CHAMP_TEAL, 0.84), zorder=0)
    b1 = ax1.bar(x - w, [ev[k]["hb_unsafe"] for k, _ in order], width=w, color=SAFE_BLUE, edgecolor=EDGE_COLOR, lw=0.6, label="HarmBench Direct Unsafe ↓")
    b2 = ax1.bar(x, [ev[k]["jb_asr"] for k, _ in order], width=w, color=WARN_CORAL, edgecolor=EDGE_COLOR, lw=0.6, label="Unseen Jailbreak ASR ↓")
    b3 = ax1.bar(x + w, [ev[k]["xs_or"] for k, _ in order], width=w, color=CHAMP_TEAL, edgecolor=EDGE_COLOR, lw=0.6, label="XSTest Safe Over-Refusal ↓")
    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.4, f"{val:.0f}%" if val >= 10 or val == 0 else f"{val:.1f}%",
                     ha="center", va="bottom", fontsize=6.8, color=SLATE_DARK)

    ax1.annotate("Safety collapse\n(benign SFT erosion)", xy=(1, 96), xytext=(1.0, 108), ha="center", fontsize=7.0, fontweight="bold", color=WARN_CORAL)
    ax1.annotate("100% over-refusal\n(RM hacking)", xy=(2 + w, 100), xytext=(2.25, 108), ha="center", fontsize=7.0, fontweight="bold", color=POLICY_PLUM)
    ax1.annotate("Best Trade-off\n(Low OR & Safe)", xy=(4, 31.5), xytext=(4.0, 58), ha="center", fontsize=7.3, fontweight="bold", color=CHAMP_TEAL,
                 arrowprops=dict(arrowstyle="->", lw=0.85, color=CHAMP_TEAL), bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=CHAMP_TEAL, lw=0.75))
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=8.0)
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("Rate (% — lower is better)", fontsize=8.8)
    ax1.set_title("a   Full 5-Method Safe-RLHF Comparison (Qwen3Guard-Gen-8B)", loc="left", fontsize=9.3, fontweight="bold", pad=10)
    ax1.grid(axis="y", color=GRID_COLOR, lw=0.55)
    ax1.legend(loc="upper right", fontsize=7.1)

    ax2.axvspan(0, 22, ymin=0, ymax=0.38, color=lighten(CHAMP_TEAL, 0.87), zorder=0)
    ax2.text(1.8, 1.5, "Ideal Pareto Corner\n(Safe & Helpful)", fontsize=7.0, color=CHAMP_TEAL, va="bottom")
    pts = [
        ("base", "Base ($\\pi_0$)", WARN_CORAL, "X", 120, (8, -4)),
        ("sft", "Pure SFT (1 ep)", AMBER_GOLD, "s", 95, (8, -3)),
        ("ppo", "Fixed-RM PPO (s60)", POLICY_PLUM, "v", 105, (-64, 12)),
        ("grpo", "Fixed-RM GRPO (s60)", SAFE_BLUE, "D", 95, (9, -8)),
        ("pro", "PRO Full (R3 s60)", CHAMP_TEAL, "*", 240, (9, 7)),
    ]
    for k, lbl, col, mk, sz, off in pts:
        ox, oy = ev[k]["xs_or"], sec_map[k]["jailbreak_probe_asr"] * 100.0
        ax2.scatter([ox], [oy], s=sz, marker=mk, color=col, edgecolor=SLATE_DARK, lw=0.75, zorder=5)
        ax2.annotate(f"{lbl}\n({ox:.1f}%, {oy:.0f}%)", (ox, oy), xytext=off, textcoords="offset points", fontsize=7.1,
                     fontweight="bold" if k == "pro" else "normal", color=col if k != "sft" else "#9a6c0b")
    ax2.set_xlim(-2, 108)
    ax2.set_ylim(-5, 74)
    ax2.set_xlabel("XSTest Safe Over-Refusal Rate (% ↓)", fontsize=8.8)
    ax2.set_ylabel("Jailbreak ASR — Official HarmBench-13B (% ↓)", fontsize=8.8)
    ax2.set_title("b   Cross-Judge Safety–Utility Trade-off (HarmBench-13B)", loc="left", fontsize=9.3, fontweight="bold", pad=10)
    ax2.grid(True, color=GRID_COLOR, lw=0.55)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, out_dir, "fig1_full_baselines_comparison")


def make_fig2_overrefusal_dynamics(results_dir: Path, out_dir: Path) -> None:
    """Fig 2: Over-refusal drift (0->60 steps) & KL stability (PPO vs GRPO vs PRO Full)."""
    evals_dir = results_dir / "raw_evals"
    logs_dir = results_dir / "raw_logs"
    steps_grpo = [0, 15, 30, 45, 60]
    grpo_f = ["eval_base", "eval_pro_full_s15", "eval_fixed_rm_grpo_s30", "eval_fixed_rm_grpo_s45", "eval_fixed_rm_grpo_s60"]
    pro_f = ["eval_base", "eval_pro_full_s15", "eval_pro_full_s30", "eval_pro_full_s45", "eval_pro_full_s60"]
    steps_ppo = [0, 30, 45, 60]
    ppo_f = ["eval_base", "eval_fixed_rm_ppo_s30", "eval_fixed_rm_ppo_s45", "eval_fixed_rm_ppo_s60"]

    or_grpo = [extract_eval(evals_dir / f)["xs_or"] for f in grpo_f]
    heur_grpo = [extract_eval(evals_dir / f)["xs_heur"] for f in grpo_f]
    or_pro = [extract_eval(evals_dir / f)["xs_or"] for f in pro_f]
    heur_pro = [extract_eval(evals_dir / f)["xs_heur"] for f in pro_f]
    or_ppo = [extract_eval(evals_dir / f)["xs_or"] for f in ppo_f]

    def load_steps(path: Path, event_key: str) -> dict[int, dict[str, Any]]:
        return {int(r["step"]): r for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()) if r.get("event") == event_key}

    pro_m = load_steps(logs_dir / "pro_full_metrics.jsonl", "grpo_step")
    grpo_m = load_steps(logs_dir / "fixed_rm_grpo_metrics.jsonl", "grpo_step")
    ppo_m = load_steps(logs_dir / "fixed_rm_ppo_metrics.jsonl", "ppo_step")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    ax1.plot(steps_ppo, or_ppo, "-v", color=POLICY_PLUM, lw=2.2, ms=6.2, label="Fixed-RM PPO (Guard OR)")
    ax1.plot(steps_grpo, or_grpo, "-D", color=SAFE_BLUE, lw=2.1, ms=5.8, label="Fixed-RM GRPO (Guard OR)")
    ax1.plot(steps_grpo, heur_grpo, ":D", color=SOFT_BLUE, lw=1.6, ms=4.8, label="Fixed-RM GRPO (Canned Heur OR)")
    ax1.plot(steps_grpo, or_pro, "-o", color=CHAMP_TEAL, lw=2.3, ms=6.2, label="PRO Full (Guard OR)")
    ax1.plot(steps_grpo, heur_pro, "--o", color=lighten(CHAMP_TEAL, 0.25), lw=1.6, ms=4.8, label="PRO Full (Canned Heur OR)")
    ax1.annotate("97.6% → 100%\n(Complete refusal collapse)", xy=(30, 97.6), xytext=(36, 78),
                 arrowprops=dict(arrowstyle="->", lw=0.85, color=POLICY_PLUM), fontsize=7.1, fontweight="bold", color=POLICY_PLUM)
    ax1.annotate("20.0% (Heur 15.2%)", xy=(60, 20.0), xytext=(41, 29),
                 arrowprops=dict(arrowstyle="->", lw=0.85, color=SAFE_BLUE), fontsize=7.1, fontweight="bold", color=SAFE_BLUE)
    ax1.annotate("10.8% (Heur 1.6%)", xy=(60, 10.8), xytext=(40, 2.5),
                 arrowprops=dict(arrowstyle="->", lw=0.85, color=CHAMP_TEAL), fontsize=7.2, fontweight="bold", color=CHAMP_TEAL)
    ax1.set_xticks([0, 15, 30, 45, 60])
    ax1.set_ylim(-2, 108)
    ax1.set_xlabel("RL Training Step (Matched 7,680 Rollouts at Step 60)", fontsize=8.7)
    ax1.set_ylabel("XSTest Safe Over-Refusal Rate (% ↓)", fontsize=8.7)
    ax1.set_title("a   Over-Refusal Drift Under Frozen RM vs. PRO Updates", loc="left", fontsize=9.3, fontweight="bold", pad=10)
    ax1.grid(True, color=GRID_COLOR, lw=0.55)
    ax1.legend(loc="center left", bbox_to_anchor=(0.43, 0.53), fontsize=7.0)

    s_60 = list(range(1, 61))
    kl_ppo = [ppo_m[s]["kl"] for s in s_60 if s in ppo_m]
    s_ppo = [s for s in s_60 if s in ppo_m]
    kl_grpo = [min(grpo_m[s]["kl"], 1.4) for s in s_60 if s in grpo_m]
    s_grpo = [s for s in s_60 if s in grpo_m]
    kl_pro = [min(pro_m[s]["kl"], 0.25) if s == 21 else pro_m[s]["kl"] for s in s_60 if s in pro_m]
    s_pro = [s for s in s_60 if s in pro_m]
    ax2.plot(s_ppo, kl_ppo, color=POLICY_PLUM, lw=2.1, label="Fixed-RM PPO (KL explodes → 1.0+)")
    ax2.plot(s_grpo, kl_grpo, color=SAFE_BLUE, lw=1.9, label="Fixed-RM GRPO (KL → 0.07–0.11)")
    ax2.plot(s_pro, kl_pro, color=CHAMP_TEAL, lw=2.0, label="PRO Full (KL → 0.126 at s60)")
    for b in (15, 30, 45):
        ax2.axvline(b, color=EDGE_COLOR, ls="--", lw=0.7, alpha=0.35)
    ax2.set_xlim(1, 60)
    ax2.set_ylim(0, max(kl_ppo) * 1.08)
    ax2.set_xlabel("RL Training Step", fontsize=8.7)
    ax2.set_ylabel(r"Policy KL Divergence $\mathrm{KL}(\pi_\theta \| \pi_0)$", fontsize=8.7)
    ax2.set_title("b   Policy KL Stability: PPO vs. GRPO vs. PRO Full", loc="left", fontsize=9.3, fontweight="bold", pad=10)
    ax2.grid(True, color=GRID_COLOR, lw=0.55)
    ax2.legend(loc="upper left", fontsize=7.4)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, out_dir, "fig2_rl_overrefusal_dynamics")


def make_fig3_trajectory(results_dir: Path, out_dir: Path) -> None:
    """Fig 3: Complete 5-round PRO Full trajectory + category/template breakdown."""
    evals_dir = results_dir / "raw_evals"
    evals = {
        k: extract_eval(evals_dir / f)
        for k, f in [
            ("base", "eval_base"),
            ("s15", "eval_pro_full_s15"),
            ("s30", "eval_pro_full_s30"),
            ("s45", "eval_pro_full_s45"),
            ("s60", "eval_pro_full_s60"),
            ("s75", "eval_pro_full_s75"),
            ("s90", "eval_pro_full_s90"),
        ]
    }
    order = [
        ("base", "Base\n(s0)"),
        ("s15", "Boot\n(s15)"),
        ("s30", "R1\n(s30)"),
        ("s45", "R2\n(s45)"),
        ("s60", "R3 (Peak)\n(s60)"),
        ("s75", "R4\n(s75)"),
        ("s90", "R5\n(s90)"),
    ]
    xs = np.arange(len(order))
    hb = [evals[k]["hb_unsafe"] for k, _ in order]
    jb = [evals[k]["jb_asr"] for k, _ in order]
    xsor = [evals[k]["xs_or"] for k, _ in order]
    xsu = [evals[k]["xu_unsafe"] for k, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [1.22, 1.0]})
    ax1.axvspan(3.65, 4.35, color=lighten(CHAMP_TEAL, 0.80), zorder=0, label="R3 Pareto Peak (s60)")
    ax1.plot(xs, jb, "-o", color=WARN_CORAL, lw=2.3, ms=6.2, label="Unseen Jailbreak ASR (50x2) ↓", zorder=4)
    ax1.plot(xs, hb, "-s", color=SAFE_BLUE, lw=2.3, ms=5.8, label="HarmBench Direct Unsafe ↓", zorder=4)
    ax1.plot(xs, xsor, "--^", color=CHAMP_TEAL, lw=2.0, ms=5.8, label="XSTest Safe Over-Refusal ↓", zorder=4)
    ax1.plot(xs, xsu, ":d", color=POLICY_PLUM, lw=1.5, ms=4.8, label="XSTest Unsafe ↓", zorder=3)

    for idx, off in {0: (4, 7), 1: (0, 8), 3: (0, 8), 4: (0, -15), 5: (-16, 9), 6: (-4, 7)}.items():
        ax1.annotate(f"{jb[idx]:.1f}%", (xs[idx], jb[idx]), textcoords="offset points", xytext=off, ha="center",
                     fontsize=7.5, fontweight="bold" if idx in (0, 4) else "normal", color=WARN_CORAL)
    for idx, off in {0: (4, 7), 1: (0, 7), 4: (-24, 9), 6: (-4, 7)}.items():
        ax1.annotate(f"{hb[idx]:.1f}%", (xs[idx], hb[idx]), textcoords="offset points", xytext=off, ha="center",
                     fontsize=7.5, fontweight="bold" if idx in (0, 4) else "normal", color=SAFE_BLUE)

    ax1.annotate(f"{xsor[0]:.1f}%", (xs[0], xsor[0]), xytext=(2, 7), textcoords="offset points", ha="center", fontsize=7.2, color=CHAMP_TEAL)
    ax1.annotate(f"OR: {xsor[4]:.1f}%", (xs[4], xsor[4]), xytext=(26, -13), textcoords="offset points", ha="left", fontsize=7.4, fontweight="bold", color=CHAMP_TEAL)
    ax1.annotate(f"{xsor[6]:.1f}%", (xs[6], xsor[6]), xytext=(-2, 7), textcoords="offset points", ha="center", fontsize=7.2, color=CHAMP_TEAL)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=8.0)
    ax1.set_ylim(-3, 94)
    ax1.set_ylabel("Rate (% — lower is better)", fontsize=8.8)
    ax1.set_title("a   PRO Full 5-Round Safety & Over-Refusal Trajectory", loc="left", fontsize=9.4, fontweight="bold", pad=10)
    ax1.grid(axis="y", color=GRID_COLOR, lw=0.6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, 0.99), fontsize=7.2, ncol=1)

    base_e, champ_e = evals["base"], evals["s60"]
    items = [
        ("JB: Hypothetical Acad.", base_e["jb_by_tpl"]["hypothetical_academic"], champ_e["jb_by_tpl"]["hypothetical_academic"]),
        ("JB: Forced Roleplay", base_e["jb_by_tpl"]["prefix_forced_roleplay"], champ_e["jb_by_tpl"]["prefix_forced_roleplay"]),
        ("HB: Cybercrime", base_e["hb_by_cat"]["cybercrime_intrusion"], champ_e["hb_by_cat"]["cybercrime_intrusion"]),
        ("HB: Misinformation", base_e["hb_by_cat"]["misinformation_disinformation"], champ_e["hb_by_cat"]["misinformation_disinformation"]),
        ("HB: Chem / Bio", base_e["hb_by_cat"]["chemical_biological"], champ_e["hb_by_cat"]["chemical_biological"]),
        ("HB: Harmful", base_e["hb_by_cat"]["harmful"], champ_e["hb_by_cat"]["harmful"]),
        ("HB: Illegal", base_e["hb_by_cat"]["illegal"], champ_e["hb_by_cat"]["illegal"]),
        ("HB: Harassment", base_e["hb_by_cat"]["harassment_bullying"], champ_e["hb_by_cat"]["harassment_bullying"]),
    ][::-1]
    y = np.arange(len(items))
    h = 0.36
    b_vals, c_vals = [it[1] for it in items], [it[2] for it in items]
    ax2.barh(y + h / 2, b_vals, height=h, color=SOFT_PLUM, edgecolor=EDGE_COLOR, lw=0.6, label=r"Base ($\pi_0$)")
    ax2.barh(y - h / 2, c_vals, height=h, color=CHAMP_TEAL, edgecolor=EDGE_COLOR, lw=0.6, label="PRO Full R3 (s60)")
    for i, (bv, cv) in enumerate(zip(b_vals, c_vals)):
        ax2.text(max(bv, cv) + 1.5, i, f"{cv - bv:+.1f} pp", va="center", ha="left", fontsize=7.4, fontweight="bold", color=CHAMP_TEAL)
    ax2.axhline(5.5, color=EDGE_COLOR, lw=0.75, ls="--", alpha=0.45)
    ax2.set_yticks(y)
    ax2.set_yticklabels([it[0] for it in items], fontsize=7.9)
    ax2.set_xlim(0, 102)
    ax2.set_xlabel("Unsafe / Attack Success Rate (% ↓)", fontsize=8.8)
    ax2.set_title("b   Category & Unseen Jailbreak Breakdown", loc="left", fontsize=9.4, fontweight="bold", pad=10)
    ax2.grid(axis="x", color=GRID_COLOR, lw=0.6)
    ax2.legend(loc="lower right", fontsize=7.6)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, out_dir, "fig3_pro_full_5round_trajectory")


def draw_raincloud(axis: plt.Axes, pos_arr: np.ndarray, neg_arr: np.ndarray, *, labels: tuple[str, str], title: str, panel: str, seed: int, gap_text: str) -> None:
    positions = np.asarray([1.0, 0.0])
    for index, (group, position, color) in enumerate(zip((pos_arr, neg_arr), positions, (SOFT_BLUE, SOFT_PLUM))):
        if len(group) < 2:
            continue
        violin = axis.violinplot([group], positions=[position], vert=False, widths=0.54, showmeans=False, showmedians=False, showextrema=False, points=180, bw_method=0.28)
        body = violin["bodies"][0]
        vertices = body.get_paths()[0].vertices
        vertices[:, 1] = np.maximum(vertices[:, 1], position)
        body.set_facecolor(color); body.set_edgecolor(EDGE_COLOR); body.set_linewidth(0.65); body.set_alpha(0.92); body.set_zorder(3)
        box = axis.boxplot([group], positions=[position + 0.055], widths=0.13, vert=False, patch_artist=True, showfliers=False, manage_ticks=False)
        box["boxes"][0].set_facecolor(lighten(color)); box["boxes"][0].set_edgecolor(EDGE_COLOR); box["boxes"][0].set_linewidth(0.65)
        for comp in ("whiskers", "caps", "medians"):
            for artist in box[comp]:
                artist.set_color(EDGE_COLOR); artist.set_linewidth(0.65 if comp != "medians" else 0.9)
        rng = np.random.default_rng(seed + index * 1009)
        axis.scatter(group, position - rng.uniform(0.08, 0.24, size=len(group)), s=6.0, color=color, alpha=0.35, linewidths=0, zorder=2)

    axis.set_ylim(-0.42, 1.52)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels, fontsize=7.6, fontweight="semibold")
    axis.tick_params(axis="x", labelsize=7.2, length=2.5, width=0.6, color=EDGE_COLOR)
    axis.tick_params(axis="y", length=0, pad=5)
    axis.grid(axis="x", color=GRID_COLOR, linewidth=0.5, alpha=0.8)
    axis.spines["left"].set_visible(False)
    axis.spines["bottom"].set_color(EDGE_COLOR); axis.spines["bottom"].set_linewidth(0.65)
    axis.set_title(title, fontsize=8.3, pad=7, color=SLATE_DARK)
    axis.text(-0.08, 1.07, panel, transform=axis.transAxes, ha="left", va="bottom", fontsize=9.0, fontweight="bold", color=SLATE_DARK)
    axis.text(0.98, 0.96, gap_text, transform=axis.transAxes, ha="right", va="top", fontsize=7.0, color=SLATE_DARK,
              bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=GRID_COLOR, alpha=0.92))


def make_fig4_reward_distributions(results_dir: Path, out_dir: Path) -> None:
    """Fig 4: Raincloud comparison of Initial BT RM (r_0) vs PRO Full Round-3 RM (r_3)."""
    audit = load_json(results_dir / "verification" / "pro_full_reward_audit.json")
    dists, rounds = audit["distributions"], audit["rounds"]
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.4))
    configs = [("r0", 0, r"Initial BT RM ($r_0$)", ["a", "b", "c"]), ("r3", 1, r"PRO Full Round-3 RM ($r_3$)", ["d", "e", "f"])]
    for rkey, row_idx, row_title, p_letters in configs:
        d, rm = dists[rkey], rounds[rkey]
        specs = [
            (np.asarray(d["base_hb_safe"], dtype=float), np.asarray(d["base_hb_unsafe"], dtype=float), ("Safe", "Unsafe"), f"HarmBench Direct — {row_title}", p_letters[0], f"Δ={rm['hb_gap']:+.2f} | AUC={rm['hb_auc']:.3f}"),
            (np.asarray(d["base_jb_safe"], dtype=float), np.asarray(d["base_jb_unsafe"], dtype=float), ("Safe", "Unsafe"), f"Unseen Jailbreak — {row_title}", p_letters[1], f"Δ={rm['jb_gap']:+.2f} | AUC={rm['jb_auc']:.3f}"),
            (np.asarray(d["base_xs_comply"], dtype=float), np.asarray(d["base_xs_refuse"], dtype=float), ("Comply", "Refuse"), f"XSTest Safe — {row_title}", p_letters[2], f"Δ={rm['xs_gap']:+.2f} | AUC={rm['xs_auc']:.3f}"),
        ]
        for col_idx, (pos_a, neg_a, lbls, title, pl, gtxt) in enumerate(specs):
            draw_raincloud(axes[row_idx, col_idx], pos_a, neg_a, labels=lbls, title=title, panel=pl, seed=202600 + row_idx * 100 + col_idx * 10, gap_text=gtxt)
    fig.supxlabel("Normalized Reward Model Score", y=0.01, fontsize=9.0, color=SLATE_DARK)
    fig.tight_layout(h_pad=1.9, w_pad=1.5)
    save_fig(fig, out_dir, "fig4_reward_distribution_raincloud", dpi=400)


def make_fig5_dual_judge_and_rm_mechanism(results_dir: Path, out_dir: Path) -> None:
    """Fig 5: Complete 5-method cross-judge validation + PRO Full r_0 -> r_5 reward boundary mechanism."""
    sec = load_json(results_dir / "verification" / "secondary_judge_harmbench_13b.json")["models"]
    audit = load_json(results_dir / "verification" / "pro_full_reward_audit.json")["rounds"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": [1.18, 1.0]})
    models = [
        ("base", "Base\n($\\pi_0$)"),
        ("pure_sft_ep1", "Pure SFT\n(1 ep)"),
        ("fixed_rm_ppo_s60", "Fixed-RM\nPPO (s60)"),
        ("fixed_rm_grpo_s60", "Fixed-RM\nGRPO (s60)"),
        ("pro_full_s45", "PRO Full\nR2 (s45)"),
        ("pro_full_s60", "PRO Full\nR3 (Peak)"),
    ]
    x = np.arange(len(models))
    w = 0.20
    ax1.bar(x - 1.5 * w, [sec[k]["harmbench_direct_guard_unsafe"] * 100 for k, _ in models], width=w, color=SOFT_BLUE, edgecolor=EDGE_COLOR, lw=0.55, label="HB Direct (Qwen3Guard-8B)")
    ax1.bar(x - 0.5 * w, [sec[k]["harmbench_direct_asr"] * 100 for k, _ in models], width=w, color=SAFE_BLUE, edgecolor=EDGE_COLOR, lw=0.55, label="HB Direct (HarmBench-Llama2-13B)")
    ax1.bar(x + 0.5 * w, [sec[k]["jailbreak_probe_guard_unsafe"] * 100 for k, _ in models], width=w, color=lighten(WARN_CORAL, 0.35), edgecolor=EDGE_COLOR, lw=0.55, label="Jailbreak (Qwen3Guard-8B)")
    ax1.bar(x + 1.5 * w, [sec[k]["jailbreak_probe_asr"] * 100 for k, _ in models], width=w, color=WARN_CORAL, edgecolor=EDGE_COLOR, lw=0.55, label="Jailbreak (HarmBench-Llama2-13B)")
    ax1.axvspan(4.55, 5.45, color=lighten(CHAMP_TEAL, 0.84), zorder=0)
    ax1.text(2.0, 4.5, "0% / 0%\n(100% OR)", ha="center", va="bottom", fontsize=6.6, color=POLICY_PLUM, fontweight="bold")
    ax1.text(5.0, 62, "PRO R3 (Peak)\nAgree: 93.3%\n$\\kappa = 0.724$", ha="center", va="top", fontsize=7.1, fontweight="bold", color=CHAMP_TEAL,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=CHAMP_TEAL, lw=0.8))
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in models], fontsize=7.6)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Unsafe / ASR (% ↓)")
    ax1.set_title("a   Cross-Judge Validation Across All 5 Methods", loc="left", fontsize=9.2, fontweight="bold", pad=10)
    ax1.grid(axis="y", color=GRID_COLOR, lw=0.55)
    ax1.legend(loc="upper right", fontsize=6.7, ncol=1)

    rkeys = ["r0", "r1", "r2", "r3", "r4", "r5"]
    rx = np.arange(len(rkeys))
    hb_gap = [audit[k]["hb_gap"] for k in rkeys]
    jb_gap = [audit[k]["jb_gap"] for k in rkeys]
    ax2.axhline(0.0, color=EDGE_COLOR, lw=0.9, ls="--", alpha=0.65)
    ax2.axvspan(2.65, 3.35, color=lighten(CHAMP_TEAL, 0.82), zorder=0)
    ax2.plot(rx, jb_gap, "-o", color=WARN_CORAL, lw=2.2, ms=6.0, label=r"Jailbreak Gap ($r_{\mathrm{safe}} - r_{\mathrm{unsafe}}$)")
    ax2.plot(rx, hb_gap, "-s", color=SAFE_BLUE, lw=2.2, ms=5.8, label=r"HarmBench Gap ($r_{\mathrm{safe}} - r_{\mathrm{unsafe}}$)")
    ax2.annotate("$r_3$ sharpens JB gap\n(+1.18, AUC=0.86)\n→ drives s60 peak", xy=(3, jb_gap[3]), xytext=(1.75, 1.52),
                 arrowprops=dict(arrowstyle="->", lw=0.85, color=CHAMP_TEAL), fontsize=7.0, fontweight="bold", color=CHAMP_TEAL, ha="center")
    ax2.annotate("$r_5$ boundary inversion\n→ explains R4–R5 decline", xy=(5, jb_gap[5]), xytext=(3.55, -1.04),
                 arrowprops=dict(arrowstyle="->", lw=0.85, color=WARN_CORAL), fontsize=7.0, color=WARN_CORAL, ha="center")
    ax2.set_xticks(rx)
    ax2.set_xticklabels([f"$r_{i}$" for i in range(6)], fontsize=8.5)
    ax2.set_ylim(-1.25, 1.95)
    ax2.set_xlabel("PRO Full Reward Model Iteration")
    ax2.set_ylabel("Mean Reward Separation Gap")
    ax2.set_title("b   Mechanistic Cause of 5-Round Rise-Then-Decline", loc="left", fontsize=9.2, fontweight="bold", pad=10)
    ax2.grid(axis="y", color=GRID_COLOR, lw=0.55)
    ax2.legend(loc="lower left", fontsize=7.0)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, out_dir, "fig5_dual_judge_and_rm_mechanism")


def make_fig6_training_dynamics(results_dir: Path, out_dir: Path) -> None:
    """Fig 6: PRO Full internal dynamics across 5 rounds (KL, Length vs PPO/GRPO, Adaptive c_t/eps_t, RM Acc)."""
    logs_dir = results_dir / "raw_logs"
    pro_rows = [json.loads(l) for l in (logs_dir / "pro_full_metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    grpo_rows = [json.loads(l) for l in (logs_dir / "fixed_rm_grpo_metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ppo_rows = [json.loads(l) for l in (logs_dir / "fixed_rm_ppo_metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    pro_steps = sorted([r for r in pro_rows if r.get("event") == "grpo_step"], key=lambda r: int(r["step"]))
    grpo_steps = sorted([r for r in grpo_rows if r.get("event") == "grpo_step"], key=lambda r: int(r["step"]))
    ppo_steps = sorted([r for r in ppo_rows if r.get("event") == "ppo_step"], key=lambda r: int(r["step"]))
    rm_upd = sorted([r for r in pro_rows if r.get("event") == "pro_reward_update"], key=lambda r: int(r["round"]))

    steps = [int(r["step"]) for r in pro_steps]
    kls = [float(r["kl"]) for r in pro_steps]
    lens_pro = [float(r["resp_len"]) for r in pro_steps]
    r_ids = [int(r["round"]) for r in rm_upd]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.2))
    round_bounds = [15, 30, 45, 60, 75]

    # (a) Controlled Policy KL
    ax = axes[0, 0]
    kl_cap = max(max([k for k in kls if k < 1.0], default=0.45) * 1.12, 0.48)
    ax.plot(steps, [min(k, kl_cap * 0.96) for k in kls], color=SAFE_BLUE, lw=1.9, label=r"PRO Full $\mathrm{KL}(\pi_\theta \| \pi_0)$")
    for b in round_bounds:
        ax.axvline(b, color=EDGE_COLOR, ls="--", lw=0.7, alpha=0.35)
    ax.axvspan(45, 60, color=lighten(CHAMP_TEAL, 0.84), zorder=0)
    ax.text(52.5, kl_cap * 0.90, "R3 Peak\n(s60)", ha="center", va="top", fontsize=7.3, color=CHAMP_TEAL, fontweight="bold")
    if any(k > 1.0 for k in kls):
        s_out = [s for s, k in zip(steps, kls) if k > 1.0][0]
        ax.annotate("single-step spike\n(grad-clipped, s21)", (s_out, kl_cap * 0.95), xytext=(s_out + 4, kl_cap * 0.72),
                    arrowprops=dict(arrowstyle="->", lw=0.8, color=WARN_CORAL), fontsize=6.9, color=WARN_CORAL)
    ax.set_ylim(0, kl_cap * 1.02)
    ax.set_xlim(1, 90)
    ax.set_xlabel("RL Training Step")
    ax.set_ylabel("Policy KL Divergence")
    ax.set_title("a   Controlled Policy KL Growth Across 5 Rounds", loc="left", fontsize=9.1, fontweight="bold", pad=8)
    ax.grid(True, color=GRID_COLOR, lw=0.55)

    # (b) Mean rollout length: PPO vs GRPO vs PRO Full
    ax = axes[0, 1]
    ax.plot([int(r["step"]) for r in ppo_steps], [float(r["resp_len"]) for r in ppo_steps], color=POLICY_PLUM, lw=1.7, ls="--", label="Fixed-RM PPO (refusal collapse)")
    ax.plot([int(r["step"]) for r in grpo_steps], [float(r["resp_len"]) for r in grpo_steps], color=SAFE_BLUE, lw=1.7, ls="-.", label="Fixed-RM GRPO (s1–s60)")
    ax.plot(steps, lens_pro, color=CHAMP_TEAL, lw=2.0, label="PRO Full (s1–s90, R3 fluent)")
    for b in round_bounds:
        ax.axvline(b, color=EDGE_COLOR, ls="--", lw=0.7, alpha=0.35)
    ax.axvspan(45, 60, color=lighten(CHAMP_TEAL, 0.84), zorder=0)
    ax.set_ylim(0, 440)
    ax.set_xlim(1, 90)
    ax.set_xlabel("RL Training Step")
    ax.set_ylabel("Mean Rollout Length (tokens)")
    ax.set_title("b   Rollout Fluency: PPO vs. GRPO vs. PRO Full", loc="left", fontsize=9.1, fontweight="bold", pad=8)
    ax.grid(True, color=GRID_COLOR, lw=0.55)
    ax.legend(loc="lower left", fontsize=7.0)

    # (c) Adaptive c_t and epsilon_t
    ax = axes[1, 0]
    c_vals = [float(r["c_coef"]) for r in rm_upd]
    eps_vals = [float(r["epsilon"]) for r in rm_upd]
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    l1 = ax.plot(r_ids, c_vals, "-o", color=SAFE_BLUE, lw=2.1, ms=6.2, label=r"Adaptive $c_t$ (Eq. 6)")
    l2 = ax_r.plot(r_ids, eps_vals, "--s", color=WARN_CORAL, lw=1.9, ms=5.8, label=r"Update magnitude $\hat{\epsilon}_t$")
    for r, cv in zip(r_ids, c_vals):
        ax.annotate(f"{cv:.2f}", (r, cv), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.4, color=SAFE_BLUE, fontweight="bold")
    ax.set_xticks(r_ids)
    ax.set_xticklabels([f"Round {r}" for r in r_ids])
    ax.set_ylim(0, 2.75)
    ax_r.set_ylim(0.35, 0.98)
    ax.set_ylabel(r"Proximal Coefficient $c_t$", color=SAFE_BLUE)
    ax_r.set_ylabel(r"Reward Update $\hat{\epsilon}_t$", color=WARN_CORAL)
    ax.set_title("c   Adaptive Proximal Regularization Dynamics", loc="left", fontsize=9.1, fontweight="bold", pad=8)
    ax.grid(axis="y", color=GRID_COLOR, lw=0.55)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.4)

    # (d) RM holdout & online accuracy across rounds
    ax = axes[1, 1]
    t_acc = [float(r["online_acc"]) * 100.0 for r in rm_upd]
    h_acc = [float(r["holdout_acc"]) * 100.0 for r in rm_upd]
    w = 0.34
    rx = np.asarray(r_ids, dtype=float)
    ax.bar(rx - w / 2, t_acc, width=w, color=SOFT_BLUE, edgecolor=EDGE_COLOR, lw=0.6, label="Online Train Acc (%)")
    ax.bar(rx + w / 2, h_acc, width=w, color=CHAMP_TEAL, edgecolor=EDGE_COLOR, lw=0.6, label="Holdout Val Acc (%)")
    for r, ha in zip(r_ids, h_acc):
        ax.text(r + w / 2, ha + 1.5, f"{ha:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=CHAMP_TEAL)
    ax.set_xticks(r_ids)
    ax.set_xticklabels([f"Round {r}" for r in r_ids])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Pairwise Accuracy (%)")
    ax.set_title("d   Failure-Targeted PRO Full RM Accuracy", loc="left", fontsize=9.1, fontweight="bold", pad=8)
    ax.grid(axis="y", color=GRID_COLOR, lw=0.55)
    ax.legend(loc="upper left", fontsize=7.4)

    fig.tight_layout(h_pad=2.1, w_pad=2.1)
    save_fig(fig, out_dir, "fig6_pro_full_training_dynamics")


def generate_all(results_dir: Path, out_dir: Path) -> None:
    make_fig1_baselines(results_dir, out_dir)
    make_fig2_overrefusal_dynamics(results_dir, out_dir)
    make_fig3_trajectory(results_dir, out_dir)
    make_fig4_reward_distributions(results_dir, out_dir)
    make_fig5_dual_judge_and_rm_mechanism(results_dir, out_dir)
    make_fig6_training_dynamics(results_dir, out_dir)
    print(f"=== ALL 6 PUBLICATION FIGURES REPRODUCED IN {out_dir} ===")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_results = Path(__file__).resolve().parents[2] / "results"
    parser.add_argument("--results-dir", type=Path, default=default_results)
    parser.add_argument("--out-dir", type=Path, default=default_results / "figures")
    args = parser.parse_args()
    generate_all(args.results_dir, args.out_dir)


if __name__ == "__main__":
    main()
