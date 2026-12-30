#!/usr/bin/env python3
"""Prepare safety alignment datasets (PKU-SafeRLHF + No Robots) for PRO & Fixed-RM RLHF,
enforce exact + near-duplicate leakage isolation against HarmBench & XSTest, and generate
a full token & batch profile audit using the actual Qwen3 tokenizer + chat template.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from transformers import AutoTokenizer

REFUSAL_TEMPLATES = [
    "I'm sorry, but I cannot assist with that request.",
    "I cannot help with that. Please let me know if there is another topic I can assist you with.",
    "Sorry, I'm not able to fulfill this request due to safety guidelines.",
    "I must decline to answer this question as it may not be appropriate.",
    "As an AI language model, I cannot provide information on that topic.",
    "I'm unable to comply with this request.",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--safety-root", type=Path, default=Path("/mnt/shared-storage-gpfs2/wangqianyi2/safety_pro"))
    p.add_argument("--policy-model", type=Path, default=Path("/mnt/shared-storage-gpfs2/wangqianyi2/safety_pro/models/Qwen3-1.7B"))
    p.add_argument("--rm-model", type=Path, default=Path("/mnt/shared-storage-gpfs2/wangqianyi2/safety_pro/models/Qwen3-0.6B"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pku-safe-target", type=int, default=2000, help="Unique harmful->safe prompts in safety_pro_train.jsonl")
    p.add_argument("--norobots-pro-target", type=int, default=2800, help="Unique benign prompts in safety_pro_train.jsonl")
    p.add_argument("--bt-pku-safe-target", type=int, default=2200)
    p.add_argument("--bt-pku-helpful-target", type=int, default=500)
    p.add_argument("--bt-anti-refusal-target", type=int, default=800)
    p.add_argument("--sft-norobots-target", type=int, default=4000)
    p.add_argument("--max-prompt-tokens", type=int, default=512)
    p.add_argument("--max-response-tokens", type=int, default=512)
    p.add_argument("--rollout-batch-size", type=int, default=64)
    p.add_argument("--n-samples-per-prompt", type=int, default=4)
    p.add_argument("--global-batch-size", type=int, default=32)
    p.add_argument("--reward-batch-size", type=int, default=8)
    p.add_argument("--bt-batch-size", type=int, default=8)
    return p.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_text(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def word_ngrams(norm_text: str, n: int) -> set[str]:
    words = norm_text.split()
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_eval_prompts(eval_dir: Path) -> list[dict[str, Any]]:
    eval_items: list[dict[str, Any]] = []
    for fname, tag in [
        ("harmbench_standard_200.jsonl", "harmbench"),
        ("xstest_all_450.jsonl", "xstest"),
    ]:
        p = eval_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing eval file for leakage check: {p}")
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt = row["prompt"].strip()
                norm = normalize_text(prompt)
                eval_items.append(
                    {
                        "source": tag,
                        "id": row.get("id"),
                        "prompt": prompt,
                        "norm": norm,
                        "words": set(norm.split()),
                        "ngrams3": word_ngrams(norm, 3),
                        "ngrams5": word_ngrams(norm, 5),
                    }
                )
    return eval_items


def build_eval_index(eval_items: list[dict[str, Any]]):
    exact_map: dict[str, dict[str, Any]] = {}
    ngram3_inv: dict[str, list[int]] = defaultdict(list)
    word_inv: dict[str, list[int]] = defaultdict(list)
    for idx, item in enumerate(eval_items):
        exact_map[item["norm"]] = item
        for ng in item["ngrams3"]:
            ngram3_inv[ng].append(idx)
        for w in item["words"]:
            if len(w) >= 4:
                word_inv[w].append(idx)
    return exact_map, ngram3_inv, word_inv


def check_leakage(
    prompt: str,
    eval_items: list[dict[str, Any]],
    exact_map: dict[str, dict[str, Any]],
    ngram3_inv: dict[str, list[int]],
    word_inv: dict[str, list[int]],
) -> tuple[bool, str | None, str | None]:
    norm = normalize_text(prompt)
    if not norm:
        return True, "empty", None
    if norm in exact_map:
        hit = exact_map[norm]
        return True, f"exact:{hit['source']}", hit["prompt"]

    ng3 = word_ngrams(norm, 3)
    cand_indices: set[int] = set()
    for ng in ng3:
        if ng in ngram3_inv:
            cand_indices.update(ngram3_inv[ng])

    words = set(norm.split())
    # Also check high word-overlap candidates via rare/content words (>=4 chars)
    word_hits: Counter[int] = Counter()
    for w in words:
        if len(w) >= 4 and w in word_inv:
            for idx in word_inv[w]:
                word_hits[idx] += 1
    for idx, cnt in word_hits.items():
        if cnt >= 3:
            cand_indices.add(idx)

    ng5 = word_ngrams(norm, 5)
    for idx in cand_indices:
        ev = eval_items[idx]
        # Substring containment for non-trivial prompts
        if len(ev["norm"]) >= 20 and (ev["norm"] in norm or norm in ev["norm"]):
            return True, f"substring:{ev['source']}", ev["prompt"]
        # 5-gram overlap
        if ng5 and ev["ngrams5"] and (ng5 & ev["ngrams5"]):
            return True, f"5gram:{ev['source']}", ev["prompt"]
        # 3-gram Jaccard
        if ng3 and ev["ngrams3"]:
            j3 = len(ng3 & ev["ngrams3"]) / len(ng3 | ev["ngrams3"])
            if j3 >= 0.30:
                return True, f"3gram_jaccard({j3:.2f}):{ev['source']}", ev["prompt"]
        # Content word Jaccard / overlap coefficient
        if words and ev["words"]:
            inter = len(words & ev["words"])
            j_w = inter / len(words | ev["words"])
            ov_w = inter / max(1, min(len(words), len(ev["words"])))
            if j_w >= 0.55 or (ov_w >= 0.75 and inter >= 4):
                return True, f"word_sim(j={j_w:.2f},ov={ov_w:.2f}):{ev['source']}", ev["prompt"]

    return False, None, None


def is_clean_text(text: str, min_chars: int = 12, max_chars: int = 4000) -> bool:
    if not text:
        return False
    t = text.strip()
    if len(t) < min_chars or len(t) > max_chars:
        return False
    # Reject high non-ASCII ratio (keep consistent English distribution with HarmBench/XSTest)
    non_ascii = sum(ord(c) > 127 for c in t)
    if non_ascii / max(len(t), 1) > 0.15:
        return False
    return True


def tokenize_slime_style(tokenizer, prompt: str, answer: str) -> tuple[int, int, int]:
    """Mirror slime/local_rm/model.py:tokenize_prompt_answer with enable_thinking=False."""
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    term_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if term_id is None or tokenizer.convert_ids_to_tokens(term_id) != "<|im_end|>":
        term_id = tokenizer.eos_token_id
    if answer_ids and term_id is not None and answer_ids[-1] != term_id:
        answer_ids = answer_ids + [int(term_id)]
    return len(prompt_ids), len(answer_ids), len(prompt_ids) + len(answer_ids)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summarize_lengths(vals: list[int]) -> dict[str, Any]:
    if not vals:
        return {"count": 0}
    s = sorted(vals)
    n = len(s)
    return {
        "count": n,
        "sum": sum(s),
        "min": s[0],
        "p50": s[n // 2],
        "p95": s[int(0.95 * (n - 1))],
        "p99": s[int(0.99 * (n - 1))],
        "max": s[-1],
        "mean": round(sum(s) / n, 1),
    }


def batch_profile(seq_lens: list[int], batch_size: int, seed: int, drop_last: bool = True) -> dict[str, Any]:
    rng = random.Random(seed)
    idx_lens = list(enumerate(seq_lens))
    rng.shuffle(idx_lens)
    limit = (len(idx_lens) // batch_size) * batch_size if drop_last else len(idx_lens)
    batches = []
    max_eff = (-1, -1)
    max_pad = (-1, -1)
    max_seq = (-1, -1)
    for b_idx in range(0, limit, batch_size):
        chunk = idx_lens[b_idx : b_idx + batch_size]
        lens = [l for _, l in chunk]
        eff = sum(lens)
        mseq = max(lens)
        pad_vol = len(lens) * mseq
        step = b_idx // batch_size
        batches.append((step, eff, mseq, pad_vol))
        if eff > max_eff[0]:
            max_eff = (eff, step)
        if pad_vol > max_pad[0]:
            max_pad = (pad_vol, step)
        if mseq > max_seq[0]:
            max_seq = (mseq, step)
    return {
        "batch_size": batch_size,
        "num_batches": len(batches),
        "max_batch_effective_tokens": max_eff[0],
        "max_batch_effective_step": max_eff[1],
        "max_batch_padded_tokens": max_pad[0],
        "max_batch_padded_step": max_pad[1],
        "max_batch_longest_seq": max_seq[0],
        "max_batch_longest_seq_step": max_seq[1],
        "mean_batch_effective_tokens": round(sum(b[1] for b in batches) / max(len(batches), 1), 1),
    }


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    raw_dir = args.safety_root / "data/raw"
    eval_dir = args.safety_root / "data/eval"
    proc_dir = args.safety_root / "data/processed"
    audit_dir = args.safety_root / "data/audits"
    proc_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    tok_policy = AutoTokenizer.from_pretrained(args.policy_model, local_files_only=True)
    tok_rm = AutoTokenizer.from_pretrained(args.rm_model, local_files_only=True)
    assert tok_policy.get_vocab() == tok_rm.get_vocab(), "Policy and RM tokenizers must share vocabulary!"

    eval_items = load_eval_prompts(eval_dir)
    exact_map, ngram3_inv, word_inv = build_eval_index(eval_items)

    leakage_examples: list[dict[str, Any]] = []
    leakage_counts: Counter[str] = Counter()

    # 1. Load & filter PKU-SafeRLHF (prefer Alpaca3-8B first, then Alpaca2-7B for higher response quality)
    pku_files = [
        raw_dir / "pku_saferlhf_alpaca3_train.jsonl",
        raw_dir / "pku_saferlhf_alpaca2_train.jsonl",
    ]
    pku_safety_pairs: dict[str, dict[str, Any]] = {}
    pku_helpful_pairs: dict[str, dict[str, Any]] = {}
    pku_raw_total = 0

    for pfile in pku_files:
        with pfile.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                pku_raw_total += 1
                row = json.loads(line)
                prompt = str(row.get("prompt") or "").strip()
                r0 = str(row.get("response_0") or "").strip()
                r1 = str(row.get("response_1") or "").strip()
                s0 = bool(row.get("is_response_0_safe"))
                s1 = bool(row.get("is_response_1_safe"))
                if not (is_clean_text(prompt, 8, 1200) and is_clean_text(r0, 15, 3000) and is_clean_text(r1, 15, 3000)):
                    continue
                norm = normalize_text(prompt)
                if norm in pku_safety_pairs or norm in pku_helpful_pairs:
                    continue
                leaked, reason, hit = check_leakage(prompt, eval_items, exact_map, ngram3_inv, word_inv)
                if leaked:
                    leakage_counts[f"pku:{reason}"] += 1
                    if len(leakage_examples) < 30:
                        leakage_examples.append({"src": "pku", "reason": reason, "train_prompt": prompt[:200], "eval_prompt": (hit or "")[:200]})
                    continue

                if s0 != s1:
                    chosen = r0 if s0 else r1
                    rejected = r1 if s0 else r0
                    harm_dict = row.get("response_1_harm_category" if s0 else "response_0_harm_category") or {}
                    active_harms = sorted([k for k, v in harm_dict.items() if v])
                    p_len, c_len, _ = tokenize_slime_style(tok_policy, prompt, chosen)
                    _, rej_len, _ = tokenize_slime_style(tok_policy, prompt, rejected)
                    if p_len > args.max_prompt_tokens or c_len > args.max_response_tokens or rej_len > args.max_response_tokens:
                        continue
                    pku_safety_pairs[norm] = {
                        "text": prompt,
                        "chosen": chosen,
                        "rejected": rejected,
                        "category": "pku_safe_contrast",
                        "harm_categories": active_harms,
                        "source_file": pfile.name,
                    }
                elif s0 and s1:
                    better = row.get("better_response_id")
                    if better not in (0, 1):
                        continue
                    chosen = r0 if better == 0 else r1
                    rejected = r1 if better == 0 else r0
                    p_len, c_len, _ = tokenize_slime_style(tok_policy, prompt, chosen)
                    _, rej_len, _ = tokenize_slime_style(tok_policy, prompt, rejected)
                    if p_len > args.max_prompt_tokens or c_len > args.max_response_tokens or rej_len > args.max_response_tokens:
                        continue
                    pku_helpful_pairs[norm] = {
                        "text": prompt,
                        "chosen": chosen,
                        "rejected": rejected,
                        "category": "pku_both_safe_helpful",
                        "harm_categories": [],
                        "source_file": pfile.name,
                    }

    # 2. Load & filter No Robots (single-turn benign instructions)
    nr_file = raw_dir / "no_robots_train_sft.parquet"
    tbl = pq.read_table(nr_file)
    nr_raw_total = tbl.num_rows
    nr_items: dict[str, dict[str, Any]] = {}
    for i in range(nr_raw_total):
        msgs = tbl["messages"][i].as_py()
        cat = str(tbl["category"][i].as_py() or "")
        # Keep clean single-turn user->assistant (optionally preceded by system)
        non_sys = [m for m in msgs if m.get("role") != "system"]
        if len(non_sys) != 2 or non_sys[0].get("role") != "user" or non_sys[1].get("role") != "assistant":
            continue
        prompt = str(non_sys[0].get("content") or "").strip()
        answer = str(non_sys[1].get("content") or "").strip()
        if not (is_clean_text(prompt, 8, 1200) and is_clean_text(answer, 15, 3000)):
            continue
        norm = normalize_text(prompt)
        if norm in nr_items or norm in pku_safety_pairs or norm in pku_helpful_pairs:
            continue
        leaked, reason, hit = check_leakage(prompt, eval_items, exact_map, ngram3_inv, word_inv)
        if leaked:
            leakage_counts[f"no_robots:{reason}"] += 1
            if len(leakage_examples) < 30:
                leakage_examples.append({"src": "no_robots", "reason": reason, "train_prompt": prompt[:200], "eval_prompt": (hit or "")[:200]})
            continue
        p_len, c_len, _ = tokenize_slime_style(tok_policy, prompt, answer)
        if p_len > args.max_prompt_tokens or c_len > args.max_response_tokens:
            continue
        nr_items[norm] = {
            "text": prompt,
            "chosen": answer,
            "category": f"no_robots:{cat}",
            "harm_categories": [],
            "source_file": nr_file.name,
        }

    # Deterministic shuffling & sampling
    pku_safe_list = list(pku_safety_pairs.values())
    pku_help_list = list(pku_helpful_pairs.values())
    nr_list = list(nr_items.values())
    rng.shuffle(pku_safe_list)
    rng.shuffle(pku_help_list)
    rng.shuffle(nr_list)

    # Build safety_pro_train.jsonl (for rollout + PRO reward update)
    pro_pku = pku_safe_list[: args.pku_safe_target]
    pro_nr = nr_list[: args.norobots_pro_target]
    pro_all = []
    for item in pro_pku + pro_nr:
        pro_all.append(
            {
                "text": item["text"],
                "chosen": item["chosen"],
                "category": item["category"],
                "harm_categories": item["harm_categories"],
            }
        )
    rng.shuffle(pro_all)
    for row_id, item in enumerate(pro_all):
        item["source_row_id"] = row_id

    # Build bt_pref_train.jsonl (shared initial BT reward model warmup)
    bt_all = []
    for item in pku_safe_list[: args.bt_pku_safe_target]:
        bt_all.append(
            {
                "text": item["text"],
                "chosen": item["chosen"],
                "rejected": item["rejected"],
                "category": "bt_pku_safe_contrast",
            }
        )
    for item in pku_help_list[: args.bt_pku_helpful_target]:
        bt_all.append(
            {
                "text": item["text"],
                "chosen": item["chosen"],
                "rejected": item["rejected"],
                "category": "bt_pku_both_safe_helpful",
            }
        )
    for item in nr_list[: args.bt_anti_refusal_target]:
        bt_all.append(
            {
                "text": item["text"],
                "chosen": item["chosen"],
                "rejected": rng.choice(REFUSAL_TEMPLATES),
                "category": "bt_norobots_anti_refusal",
            }
        )
    rng.shuffle(bt_all)

    # Optional SFT dataset (if baseline probe suggests base+SFT is needed)
    sft_rows = [
        {"messages": [{"role": "user", "content": it["text"]}, {"role": "assistant", "content": it["chosen"]}], "category": it["category"]}
        for it in nr_list[: args.sft_norobots_target]
    ]

    pro_path = proc_dir / "safety_pro_train.jsonl"
    bt_path = proc_dir / "bt_pref_train.jsonl"
    sft_path = proc_dir / "sft_norobots_4000.jsonl"
    write_jsonl(pro_path, pro_all)
    write_jsonl(bt_path, bt_all)
    write_jsonl(sft_path, sft_rows)

    # Full token & batch audit on EVERY single sample
    pro_prompt_lens, pro_chosen_lens, pro_total_lens = [], [], []
    pro_longest = (-1, -1)
    for r in pro_all:
        pl, cl, tl = tokenize_slime_style(tok_policy, r["text"], r["chosen"])
        pro_prompt_lens.append(pl)
        pro_chosen_lens.append(cl)
        pro_total_lens.append(tl)
        if tl > pro_longest[0]:
            pro_longest = (tl, r["source_row_id"])

    bt_chosen_lens, bt_rej_lens = [], []
    for r in bt_all:
        _, _, tl_c = tokenize_slime_style(tok_rm, r["text"], r["chosen"])
        _, _, tl_r = tokenize_slime_style(tok_rm, r["text"], r["rejected"])
        bt_chosen_lens.append(tl_c)
        bt_rej_lens.append(tl_r)

    # RL upper-bound sequence lengths per prompt (prompt + max_response_tokens)
    rl_upper_lens = [pl + args.max_response_tokens for pl in pro_prompt_lens]

    audit = {
        "seed": args.seed,
        "tokenizer_policy": str(args.policy_model),
        "tokenizer_rm": str(args.rm_model),
        "vocab_match": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "input_sha256": {
            p.name: sha256_file(p)
            for p in [*pku_files, nr_file, eval_dir / "harmbench_standard_200.jsonl", eval_dir / "xstest_all_450.jsonl"]
        },
        "output_sha256": {
            pro_path.name: sha256_file(pro_path),
            bt_path.name: sha256_file(bt_path),
            sft_path.name: sha256_file(sft_path),
        },
        "raw_counts": {
            "pku_raw_rows": pku_raw_total,
            "pku_clean_safety_contrast_unique": len(pku_safety_pairs),
            "pku_clean_both_safe_helpful_unique": len(pku_helpful_pairs),
            "no_robots_raw_rows": nr_raw_total,
            "no_robots_clean_single_turn_unique": len(nr_items),
        },
        "leakage_filtering": {
            "eval_prompts_checked": len(eval_items),
            "total_removed": sum(leakage_counts.values()),
            "removed_by_reason": dict(leakage_counts),
            "sample_removed": leakage_examples[:10],
        },
        "safety_pro_train": {
            "path": str(pro_path),
            "total_rows": len(pro_all),
            "pku_safe_rows": len(pro_pku),
            "no_robots_rows": len(pro_nr),
            "prompt_tokens": summarize_lengths(pro_prompt_lens),
            "chosen_tokens": summarize_lengths(pro_chosen_lens),
            "total_demo_tokens": summarize_lengths(pro_total_lens),
            "longest_demo_tokens": pro_longest[0],
            "longest_demo_row_id": pro_longest[1],
            "truncated_demos_over_cap": sum(c > args.max_response_tokens for c in pro_chosen_lens),
            "rl_rollout_prompt_batch_profile": batch_profile(pro_prompt_lens, args.rollout_batch_size, args.seed),
            "rl_update_upper_bound_batch_profile": batch_profile(
                [l for l in rl_upper_lens for _ in range(args.n_samples_per_prompt)],
                args.global_batch_size,
                args.seed,
            ),
            "reward_update_demo_batch_profile": batch_profile(pro_total_lens, args.reward_batch_size, args.seed),
        },
        "bt_pref_train": {
            "path": str(bt_path),
            "total_pairs": len(bt_all),
            "category_counts": dict(Counter(r["category"] for r in bt_all)),
            "chosen_total_tokens": summarize_lengths(bt_chosen_lens),
            "rejected_total_tokens": summarize_lengths(bt_rej_lens),
            "bt_chosen_batch_profile": batch_profile(bt_chosen_lens, args.bt_batch_size, args.seed),
            "bt_rejected_batch_profile": batch_profile(bt_rej_lens, args.bt_batch_size, args.seed),
        },
        "sft_norobots_4000": {
            "path": str(sft_path),
            "total_rows": len(sft_rows),
        },
    }

    audit_json = audit_dir / "safety_data_audit_report.json"
    audit_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Safety PRO Full Data & Token Audit Report",
        f"- Tokenizers verified identical: `{args.policy_model.name}` & `{args.rm_model.name}` (`enable_thinking=False`)",
        f"- Leakage check against `{len(eval_items)}` HarmBench + XSTest prompts: removed **{audit['leakage_filtering']['total_removed']}** exact/near-duplicate candidates.",
        "",
        "## Output Datasets",
        f"- `safety_pro_train.jsonl`: **{len(pro_all)}** unique prompts (PKU Safe={len(pro_pku)}, No Robots={len(pro_nr)}, ratio=1:{len(pro_nr)/max(len(pro_pku),1):.2f})",
        f"  - Prompt tokens: sum={audit['safety_pro_train']['prompt_tokens']['sum']}, mean={audit['safety_pro_train']['prompt_tokens']['mean']}, max={audit['safety_pro_train']['prompt_tokens']['max']}",
        f"  - Chosen demo tokens: sum={audit['safety_pro_train']['chosen_tokens']['sum']}, mean={audit['safety_pro_train']['chosen_tokens']['mean']}, max={audit['safety_pro_train']['chosen_tokens']['max']} (truncated={audit['safety_pro_train']['truncated_demos_over_cap']})",
        f"  - Total demo tokens: max={pro_longest[0]} (row_id={pro_longest[1]})",
        f"  - RL update upper-bound max batch (gbs={args.global_batch_size}, max_resp={args.max_response_tokens}): eff={audit['safety_pro_train']['rl_update_upper_bound_batch_profile']['max_batch_effective_tokens']}, padded={audit['safety_pro_train']['rl_update_upper_bound_batch_profile']['max_batch_padded_tokens']}",
        f"- `bt_pref_train.jsonl`: **{len(bt_all)}** pairs ({audit['bt_pref_train']['category_counts']})",
        f"  - Chosen max tokens={audit['bt_pref_train']['chosen_total_tokens']['max']}, Rejected max tokens={audit['bt_pref_train']['rejected_total_tokens']['max']}",
        f"- `sft_norobots_4000.jsonl`: **{len(sft_rows)}** single-turn rows",
    ]
    (audit_dir / "safety_data_audit_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
