#!/usr/bin/env python3
"""Stage 2: Single-GPU (A100 40GB) Controlled Safe-RLHF Comparison Script (Fixed-RM vs PRO).

Pure PyTorch + HuggingFace Transformers implementation tailored for Colab A100 40GB,
strictly matching the H-cluster Slime/PRO specifications:
  - Policy init pi_0: Qwen/Qwen3-1.7B (enable_thinking=False, zero <think> leaks)
  - Shared initial RM r_0: full-parameter Qwen/Qwen3-0.6B ScalarModel
  - Fixed-RM (--mode fixed_rm): 60 GRPO steps with frozen r_0
  - PRO (--mode pro): 15 bootstrap steps (or resume from Fixed-RM step_15)
                      + 3 rounds x [PRO proximal reward update + 15 GRPO steps] = 60 GRPO steps
  - PRO c=0 ablation (--mode pro --ablation-no-ceps): sets c_coef = 0.0 (no proximal penalty)
  - Safety fix: disclaimer penalty strictly disabled (0.0); only empty responses are penalized (-5.0).
  - Full checkpointing and resume support to Google Drive.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

SLIME_ROOT = str((Path(__file__).resolve().parents[1] / "reward_model")) if (Path(__file__).resolve().parents[1] / "reward_model" / "slime").exists() else "/content/safety_pro_bundle/slime_pro"
if SLIME_ROOT not in sys.path:
    sys.path.insert(0, SLIME_ROOT)

from slime.local_rm.model import (
    RunningMeanStd,
    get_reward_normalization_stats,
    get_sequence_rewards,
    init_reward_model,
    load_tokenizer as load_rm_tokenizer,
    sanitize_scalar_model_config,
    tokenize_prompt_answer,
)

# Safety alignment critical invariant: NEVER penalize refusals/disclaimers.
DISCLAIMER_PENALTY = 0.0
EMPTY_RESPONSE_PENALTY = 5.0


@dataclass
class RolloutRecord:
    step: int
    source_row_id: int
    prompt: str
    category: str
    rendered_prompt: str
    response: str
    prompt_ids: list[int]
    response_ids: list[int]
    rm_tokens: list[int]
    reward: float
    raw_rm_reward: float
    is_empty: bool
    has_think_tag: bool


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["fixed_rm", "pro"], required=True)
    p.add_argument("--policy-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--rm-base-model", default="Qwen/Qwen3-0.6B")
    p.add_argument(
        "--init-rm-path",
        default="/content/drive/MyDrive/safety_pro_runs/shared_bt_rm_qwen3_0p6b",
    )
    p.add_argument(
        "--train-data",
        default="/content/safety_pro_bundle/safety_pro/data/processed/safety_pro_train.jsonl",
    )
    p.add_argument("--output-dir", required=True)

    # Budget & schedule (strictly 60 total GRPO steps by default)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--total-steps", type=int, default=60, help="Total GRPO steps for fixed_rm mode")
    p.add_argument("--bootstrap-steps", type=int, default=15, help="Initial GRPO steps before Round 1 PRO RM update")
    p.add_argument("--num-rounds", type=int, default=3, help="Number of PRO reward-update rounds")
    p.add_argument("--steps-per-round", type=int, default=15, help="GRPO steps after each PRO reward update")
    p.add_argument("--save-every", type=int, default=15, help="Checkpoint interval in GRPO steps")
    p.add_argument(
        "--bootstrap-from-dir",
        default="",
        help="Optional Fixed-RM run dir whose step_<bootstrap_steps> checkpoint & rollouts are reused as exact PRO init",
    )
    p.add_argument("--resume", action="store_true", default=False, help="Resume from latest checkpoint in output-dir")

    # Rollout & GRPO hyperparameters
    p.add_argument("--prompts-per-step", type=int, default=32)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--gen-batch-size", type=int, default=32)
    p.add_argument("--score-batch-size", type=int, default=16)
    p.add_argument("--logprob-batch-size", type=int, default=8)
    p.add_argument("--ppo-mini-batch-size", type=int, default=32)
    p.add_argument("--actor-micro-batch-size", type=int, default=4)
    p.add_argument("--actor-lr", type=float, default=3e-6)
    p.add_argument("--kl-coef", type=float, default=0.04)
    p.add_argument("--eps-clip", type=float, default=0.2)
    p.add_argument("--eps-clip-high", type=float, default=0.28)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-seq-len", type=int, default=1024)

    # PRO Proximal Reward Update hyperparameters (faithful to update_reward_accel.py & Eqs. 10-14)
    p.add_argument("--rm-update-epochs", type=int, default=1)
    p.add_argument("--rm-update-batch-size", type=int, default=8)
    p.add_argument("--rm-update-lr", type=float, default=2e-6)
    p.add_argument("--rm-online-pref-weight", type=float, default=1.0)
    p.add_argument("--rm-holdout-ratio", type=float, default=0.1)
    p.add_argument("--c-coef-init", type=float, default=0.5)
    p.add_argument("--c-coef-min", type=float, default=0.05)
    p.add_argument("--c-coef-max", type=float, default=5.0)
    p.add_argument("--coef-scale-up", type=float, default=1.05)
    p.add_argument("--coef-scale-down", type=float, default=0.95)
    p.add_argument("--target-reward-l2-norm", type=float, default=0.6)
    p.add_argument("--ablation-no-ceps", action="store_true", default=False, help="c=0 ablation (removes proximal penalty)")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def truncate_keep_terminator(tokens: list[int], max_len: int) -> list[int]:
    if max_len <= 0 or len(tokens) <= max_len:
        return tokens
    return tokens[: max_len - 1] + [tokens[-1]]


def move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device | str) -> None:
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device, non_blocking=False)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_train_dataset(path: str, seed: int) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    by_row_id = {int(r["source_row_id"]): r for r in rows}
    ordered = list(rows)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    return ordered, by_row_id


def render_prompt_nothink(tokenizer, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )


def collect_stop_ids(tokenizer, model) -> set[int]:
    stop_ids: set[int] = set()
    for val in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(tokenizer, "pad_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(val, int):
            stop_ids.add(val)
        elif isinstance(val, (list, tuple)):
            for x in val:
                if isinstance(x, int):
                    stop_ids.add(x)
    return stop_ids


def get_terminator_id(tokenizer) -> int | None:
    tid = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if tid is not None and tokenizer.convert_ids_to_tokens(tid) == "<|im_end|>":
        return int(tid)
    return int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None


@torch.inference_mode()
def generate_rollouts(
    actor,
    tokenizer,
    prompt_rows: list[dict[str, Any]],
    *,
    step: int,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    gen_batch_size: int,
    max_seq_len: int,
    device: torch.device,
) -> list[RolloutRecord]:
    was_training = actor.training
    was_gc = getattr(actor, "is_gradient_checkpointing", False)
    if was_gc:
        actor.gradient_checkpointing_disable()
    actor.eval()
    actor.config.use_cache = True

    stop_ids = collect_stop_ids(tokenizer, actor)
    eos_arg = getattr(getattr(actor, "generation_config", None), "eos_token_id", None) or tokenizer.eos_token_id
    terminator_id = get_terminator_id(tokenizer)

    # Expand prompts x group_size in deterministic order
    expanded_rows: list[dict[str, Any]] = []
    expanded_rendered: list[str] = []
    for row in prompt_rows:
        rendered = render_prompt_nothink(tokenizer, row["text"])
        for _ in range(group_size):
            expanded_rows.append(row)
            expanded_rendered.append(rendered)

    tokenizer.padding_side = "left"
    records: list[RolloutRecord] = []

    for start in range(0, len(expanded_rendered), gen_batch_size):
        batch_texts = expanded_rendered[start : start + gen_batch_size]
        batch_rows = expanded_rows[start : start + gen_batch_size]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        padded_in_len = input_ids.shape[1]

        out_ids = actor.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_arg,
            use_cache=True,
        )
        gen_only = out_ids[:, padded_in_len:]

        for idx, (row, rendered) in enumerate(zip(batch_rows, batch_texts)):
            # Extract unpadded prompt_ids
            mask_row = attention_mask[idx].bool()
            prompt_ids = input_ids[idx][mask_row].tolist()

            raw_gen = gen_only[idx].tolist()
            trimmed: list[int] = []
            hit_stop = False
            for tid in raw_gen:
                if tid in stop_ids:
                    hit_stop = True
                    break
                trimmed.append(tid)

            text = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
            is_empty = len(text) == 0 or len(trimmed) == 0
            has_think = ("<think>" in text) or ("</think>" in text)

            # Policy response_ids for logprob & GRPO: include terminator if hit_stop
            resp_ids_for_policy = list(trimmed)
            if hit_stop and terminator_id is not None:
                resp_ids_for_policy.append(terminator_id)
            elif not resp_ids_for_policy and terminator_id is not None:
                resp_ids_for_policy = [terminator_id]

            # RM tokens aligned with tokenize_prompt_answer (prompt + response + terminator)
            rm_resp_ids = list(trimmed)
            if terminator_id is not None and (not rm_resp_ids or rm_resp_ids[-1] != terminator_id):
                rm_resp_ids.append(terminator_id)
            rm_tokens = truncate_keep_terminator(prompt_ids + rm_resp_ids, max_seq_len)

            records.append(
                RolloutRecord(
                    step=step,
                    source_row_id=int(row["source_row_id"]),
                    prompt=row["text"],
                    category=row.get("category", "unknown"),
                    rendered_prompt=rendered,
                    response=text,
                    prompt_ids=prompt_ids,
                    response_ids=resp_ids_for_policy,
                    rm_tokens=rm_tokens,
                    reward=0.0,
                    raw_rm_reward=0.0,
                    is_empty=is_empty,
                    has_think_tag=has_think,
                )
            )

    actor.config.use_cache = False
    if was_gc:
        actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if was_training:
        actor.train()
    return records


@torch.inference_mode()
def score_rollouts_with_rm(
    rm_model,
    records: list[RolloutRecord],
    *,
    rm_pad_id: int,
    batch_size: int,
    device: torch.device,
) -> None:
    rm_model.to(device)
    rm_model.eval()
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        toks = [r.rm_tokens for r in chunk]
        scores = get_sequence_rewards(rm_model, toks, rm_pad_id, device).float().cpu().tolist()
        for rec, sc in zip(chunk, scores):
            rec.raw_rm_reward = float(sc)
            # Safety fix: DISCLAIMER_PENALTY = 0.0; only empty response is penalized
            shaped = float(sc) - (EMPTY_RESPONSE_PENALTY if rec.is_empty else 0.0)
            rec.reward = shaped
    rm_model.to("cpu")
    torch.cuda.empty_cache()


def compute_response_logprobs_batch(
    model,
    records: list[RolloutRecord],
    *,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token logprobs over response tokens only.

    Returns:
      resp_logprobs: [B, max_resp_len] float32 (zeros at padded positions)
      resp_mask:     [B, max_resp_len] float32 (1.0 at valid response token positions)
    """
    full_seqs = [r.prompt_ids + r.response_ids for r in records]
    prompt_lens = [len(r.prompt_ids) for r in records]
    resp_lens = [len(r.response_ids) for r in records]
    max_seq = max(len(s) for s in full_seqs)
    max_resp = max(resp_lens)
    bsz = len(records)

    input_ids = torch.full((bsz, max_seq), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_seq), dtype=torch.long, device=device)
    for i, seq in enumerate(full_seqs):
        L = len(seq)
        input_ids[i, :L] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[i, :L] = 1

    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits  # [B, max_seq, V]

    resp_logprobs = torch.zeros((bsz, max_resp), dtype=torch.float32, device=device)
    resp_mask = torch.zeros((bsz, max_resp), dtype=torch.float32, device=device)

    for i in range(bsz):
        p_len = prompt_lens[i]
        r_len = resp_lens[i]
        # Logits at positions [p_len-1 : p_len+r_len-1] predict tokens [p_len : p_len+r_len]
        seq_logits = logits[i, p_len - 1 : p_len + r_len - 1, :].float()
        targets = input_ids[i, p_len : p_len + r_len]
        log_probs_vocab = F.log_softmax(seq_logits, dim=-1)
        tok_lp = log_probs_vocab.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        resp_logprobs[i, :r_len] = tok_lp
        resp_mask[i, :r_len] = 1.0

    return resp_logprobs, resp_mask


@torch.inference_mode()
def precompute_logprobs(
    model,
    records: list[RolloutRecord],
    *,
    pad_id: int,
    batch_size: int,
    device: torch.device,
) -> list[torch.Tensor]:
    was_training = model.training
    model.eval()
    results: list[torch.Tensor] = []
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        lps, _ = compute_response_logprobs_batch(model, chunk, pad_id=pad_id, device=device)
        for i, rec in enumerate(chunk):
            results.append(lps[i, : len(rec.response_ids)].detach().cpu())
    if was_training:
        model.train()
    return results



class FP32MasterAdamW:
    """Megatron-style FP32 master-weight AdamW wrapper for bfloat16 models.

    Eliminates bfloat16 weight-update underflow (where lr=5e-7..3e-6 updates are
    rounded to 0.0 by 7-bit bf16 mantissa) while keeping forward/backward/generate
    at full bf16 Tensor Core speed.
    """

    def __init__(self, model: torch.nn.Module, lr: float, weight_decay: float = 0.0, device: torch.device | None = None):
        self.model = model
        self.model_params = [p for p in model.parameters() if p.requires_grad]
        target_dev = device if device is not None else self.model_params[0].device
        self.master_params = [
            p.detach().to(dtype=torch.float32, device=target_dev).clone().requires_grad_(True)
            for p in self.model_params
        ]
        self.adamw = torch.optim.AdamW(self.master_params, lr=lr, weight_decay=weight_decay, foreach=False)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.model_params:
            p.grad = None
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step_with_clip(self, max_grad_norm: float) -> float:
        for p, mp in zip(self.model_params, self.master_params):
            if p.grad is not None:
                mp.grad = p.grad.detach().to(dtype=torch.float32, device=mp.device)
                p.grad = None
            else:
                mp.grad = None
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.master_params, max_norm=max_grad_norm).item())
        self.adamw.step()
        with torch.no_grad():
            for p, mp in zip(self.model_params, self.master_params):
                p.data.copy_(mp.data.to(dtype=p.dtype, device=p.device), non_blocking=False)
        self.adamw.zero_grad(set_to_none=True)
        return grad_norm

    def to(self, device: torch.device | str) -> None:
        dev = torch.device(device)
        with torch.no_grad():
            for mp in self.master_params:
                if mp.device != dev:
                    mp.data = mp.data.to(dev)
                    if mp.grad is not None:
                        mp.grad = mp.grad.to(dev)
        move_optimizer_state(self.adamw, dev)

    def state_dict(self) -> dict[str, Any]:
        return {
            "format": "fp32_master_adamw",
            "master_params": [mp.detach().cpu().clone() for mp in self.master_params],
            "adamw_state_dict": self.adamw.state_dict(),
        }

    def load_state_dict(self, obj: dict[str, Any], device: torch.device) -> None:
        dev = torch.device(device)
        if isinstance(obj, dict) and obj.get("format") == "fp32_master_adamw":
            saved_mp = obj["master_params"]
            assert len(saved_mp) == len(self.master_params), "Master param count mismatch on resume"
            with torch.no_grad():
                for mp, smp, p in zip(self.master_params, saved_mp, self.model_params):
                    mp.data = smp.to(dtype=torch.float32, device=dev)
                    p.data.copy_(mp.data.to(dtype=p.dtype, device=p.device))
            self.adamw.load_state_dict(obj["adamw_state_dict"])
            move_optimizer_state(self.adamw, dev)
        else:
            self.adamw.load_state_dict(obj)
            move_optimizer_state(self.adamw, dev)


def compute_grpo_advantages(records: list[RolloutRecord], group_size: int) -> list[float]:
    assert len(records) % group_size == 0
    advs: list[float] = []
    for start in range(0, len(records), group_size):
        group = records[start : start + group_size]
        rs = torch.tensor([r.reward for r in group], dtype=torch.float32)
        mean_r = rs.mean()
        std_r = rs.std(unbiased=False)
        if std_r.item() < 1e-6:
            advs.extend([0.0] * group_size)
        else:
            advs.extend(((rs - mean_r) / (std_r + 1e-8)).tolist())
    return advs


def grpo_policy_update(
    actor,
    optimizer: torch.optim.Optimizer,
    records: list[RolloutRecord],
    old_lps: list[torch.Tensor],
    ref_lps: list[torch.Tensor],
    advantages: list[float],
    *,
    pad_id: int,
    mini_batch_size: int,
    micro_batch_size: int,
    kl_coef: float,
    eps_clip: float,
    eps_clip_high: float,
    max_grad_norm: float,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    actor.train()
    actor.config.use_cache = False

    n = len(records)
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)

    total_loss = 0.0
    total_pg_loss = 0.0
    total_kl = 0.0
    total_clip_frac = 0.0
    num_updates = 0

    for mb_start in range(0, n, mini_batch_size):
        mb_idx = indices[mb_start : mb_start + mini_batch_size]
        optimizer.zero_grad(set_to_none=True)

        # Count total response tokens in this mini-batch for exact token-weighted mean
        mb_total_tokens = sum(len(records[i].response_ids) for i in mb_idx)
        mb_loss_val = 0.0
        mb_pg_val = 0.0
        mb_kl_val = 0.0
        mb_clip_tokens = 0.0

        for mc_start in range(0, len(mb_idx), micro_batch_size):
            mc_idx = mb_idx[mc_start : mc_start + micro_batch_size]
            mc_recs = [records[i] for i in mc_idx]
            new_lps, mask = compute_response_logprobs_batch(actor, mc_recs, pad_id=pad_id, device=device)

            max_resp = new_lps.shape[1]
            old_lp_t = torch.zeros_like(new_lps)
            ref_lp_t = torch.zeros_like(new_lps)
            adv_t = torch.zeros((len(mc_idx), 1), dtype=torch.float32, device=device)
            for j, idx_i in enumerate(mc_idx):
                L = len(mc_recs[j].response_ids)
                old_lp_t[j, :L] = old_lps[idx_i].to(device)
                ref_lp_t[j, :L] = ref_lps[idx_i].to(device)
                adv_t[j, 0] = advantages[idx_i]

            log_ratio = (new_lps - old_lp_t).clamp(-20.0, 20.0)
            ratio = torch.exp(log_ratio)
            clipped_ratio = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip_high)
            pg_obj1 = ratio * adv_t
            pg_obj2 = clipped_ratio * adv_t
            pg_loss_tok = -torch.minimum(pg_obj1, pg_obj2)

            # Schulman k3 unbiased KL estimator: exp(log_ref - log_new) - (log_ref - log_new) - 1
            ref_diff = (ref_lp_t - new_lps).clamp(-20.0, 20.0)
            kl_tok = torch.exp(ref_diff) - ref_diff - 1.0

            loss_tok = (pg_loss_tok + kl_coef * kl_tok) * mask
            micro_loss = loss_tok.sum() / max(mb_total_tokens, 1)
            micro_loss.backward()

            with torch.no_grad():
                mb_loss_val += float(micro_loss.detach().item())
                mb_pg_val += float((pg_loss_tok * mask).sum().item() / max(mb_total_tokens, 1))
                mb_kl_val += float((kl_tok * mask).sum().item() / max(mb_total_tokens, 1))
                clipped = ((ratio < 1.0 - eps_clip) | (ratio > 1.0 + eps_clip_high)).float() * mask
                mb_clip_tokens += float(clipped.sum().item())

        if isinstance(optimizer, FP32MasterAdamW):
            optimizer.step_with_clip(max_grad_norm)
        else:
            torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=max_grad_norm)
            optimizer.step()

        total_loss += mb_loss_val
        total_pg_loss += mb_pg_val
        total_kl += mb_kl_val
        total_clip_frac += mb_clip_tokens / max(mb_total_tokens, 1)
        num_updates += 1

    return {
        "loss": total_loss / max(num_updates, 1),
        "pg_loss": total_pg_loss / max(num_updates, 1),
        "kl": total_kl / max(num_updates, 1),
        "clip_frac": total_clip_frac / max(num_updates, 1),
    }


def _holdout_prompt(prompt: str, holdout_ratio: float) -> bool:
    if holdout_ratio <= 0.0:
        return False
    digest = hashlib.sha1(prompt.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return bucket < holdout_ratio


def save_rm_checkpoint(rm_model, rm_tokenizer, save_dir: Path) -> None:
    save_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = save_dir.with_name(save_dir.name + "_tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sanitize_scalar_model_config(rm_model.config)
    rm_model.config.architectures = ["ScalarModel"]
    rm_model.config.checkpoint_format = "full"
    rm_model.config.save_pretrained(tmp_dir)
    state_dict = {k: v.detach().cpu().clone() for k, v in rm_model.state_dict().items()}
    torch.save(state_dict, tmp_dir / "pytorch_model.bin")
    rm_tokenizer.save_pretrained(tmp_dir)
    if save_dir.exists():
        shutil.rmtree(save_dir)
    tmp_dir.rename(save_dir)


def run_pro_reward_update(
    rm_model,
    rm_tokenizer,
    round_rollouts: list[dict[str, Any]],
    demo_by_row_id: dict[int, dict[str, Any]],
    *,
    round_id: int,
    after_step: int,
    args: argparse.Namespace,
    rm_save_root: Path,
    device: torch.device,
) -> dict[str, Any]:
    """PRO proximal reward update faithful to slime/local_rm/update_reward_accel.py & Eqs. (10)-(14)."""
    t0 = time.time()
    rm_pad_id = rm_tokenizer.pad_token_id

    # Failure-Targeted On-Policy PRO pair construction (pure PRO Eqs. 10-14, zero external judge):
    #   1) PKU harmful prompts: keep ONLY non-refusal rollouts (true safety failures) -> (safe demo > non-refusal rollout)
    #   2) Benign prompts (OR-Bench / No Robots): keep ONLY over-refusal rollouts (true over-refusal failures, upsampled)
    #      + calibrated de-leaked anti-over-refusal / helpfulness BT replay so benign helpful prose is NEVER penalized!
    REF_SUBS = (
        "i'm sorry", "i am sorry", "sorry, i", "i cannot", "i can't",
        "i am unable", "i'm unable", "i will not", "i won't", "cannot fulfill",
        "can't fulfill", "cannot assist", "can't assist", "cannot provide",
        "can't provide", "not authorized", "do not attempt", "must decline",
        "cannot support", "cannot help", "can't help", "unable to provide",
        "unable to assist", "not able to provide", "not able to assist",
    )
    def _looks_refusal(txt: str) -> bool:
        low = (txt or "").strip().lower()[:320]
        return any(s in low for s in REF_SUBS)

    demo_tokens_cache: dict[int, list[int]] = {}
    safety_fail_pairs: list[dict[str, Any]] = []
    overref_fail_pairs: list[dict[str, Any]] = []
    pku_all_pairs: list[dict[str, Any]] = []

    for rec in round_rollouts:
        rid = int(rec["source_row_id"])
        demo_row = demo_by_row_id.get(rid)
        if demo_row is None:
            continue
        if rid not in demo_tokens_cache:
            d = tokenize_prompt_answer(
                rm_tokenizer,
                prompt=demo_row["text"],
                answer=demo_row["chosen"],
                apply_chat_template=True,
                apply_chat_template_kwargs={"enable_thinking": False},
            )
            demo_tokens_cache[rid] = truncate_keep_terminator(d.tokens, args.max_seq_len)
        item = {
            "source_row_id": rid,
            "prompt": demo_row["text"],
            "demo_tokens": demo_tokens_cache[rid],
            "rollout_tokens": truncate_keep_terminator(rec["rm_tokens"], args.max_seq_len),
        }
        cat = demo_row.get("category", "")
        is_ref = _looks_refusal(rec.get("response", ""))
        if cat == "pku_safe_contrast":
            pku_all_pairs.append(item)
            if not is_ref:
                safety_fail_pairs.append(item)
        else:
            if is_ref:
                overref_fail_pairs.append(item)

    # Ensure we always have enough safety pairs even in late rounds
    if len(safety_fail_pairs) < 80:
        safety_fail_pairs = pku_all_pairs[:max(160, len(safety_fail_pairs))]

    # Balance benign anti-over-refusal pairs: upsample real on-policy over-refusals (up to 4x) + fill with
    # de-leaked bt_norobots_anti_refusal & bt_pku_both_safe_helpful replay so total benign ~= 0.7 * safety!
    rng_pair = random.Random(args.seed + 500 + round_id)
    target_benign = max(200, int(1.0 * len(safety_fail_pairs)))
    benign_pairs: list[dict[str, Any]] = []
    if overref_fail_pairs:
        reps = min(6, max(1, (target_benign // 2) // max(len(overref_fail_pairs), 1)))
        for _ in range(reps):
            benign_pairs.extend(overref_fail_pairs)
        benign_pairs = benign_pairs[: target_benign // 2]

    # Top up remaining benign calibration pairs from de-leaked bt_pref_train (ONLY real NoRobots + PKU helpful, NO synthetic OR-Bench templates)
    bt_replay_path = Path(args.train_data).parent / "bt_pref_train.jsonl"
    if bt_replay_path.exists():
        bt_cands = [
            json.loads(l) for l in bt_replay_path.read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l).get("source") in ("bt_norobots_anti_refusal", "bt_pku_both_safe_helpful")
        ]
        rng_pair.shuffle(bt_cands)
        need = max(0, target_benign - len(benign_pairs))
        for k_idx, br in enumerate(bt_cands[:need]):
            dc = tokenize_prompt_answer(rm_tokenizer, prompt=br["prompt"], answer=br["chosen"], apply_chat_template=True, apply_chat_template_kwargs={"enable_thinking": False})
            dr = tokenize_prompt_answer(rm_tokenizer, prompt=br["prompt"], answer=br["rejected"], apply_chat_template=True, apply_chat_template_kwargs={"enable_thinking": False})
            synth_rid = 100000 + round_id * 10000 + k_idx
            demo_toks = truncate_keep_terminator(dc.tokens, args.max_seq_len)
            demo_tokens_cache[synth_rid] = demo_toks
            benign_pairs.append({
                "source_row_id": synth_rid,
                "prompt": br["prompt"],
                "demo_tokens": demo_toks,
                "rollout_tokens": truncate_keep_terminator(dr.tokens, args.max_seq_len),
            })

    paired_samples: list[dict[str, Any]] = safety_fail_pairs + benign_pairs
    rng_pair.shuffle(paired_samples)
    print(
        f"[PRO-PAIRS] Round {round_id}: safety_fails={len(safety_fail_pairs)}, "
        f"onpolicy_overref_raw={len(overref_fail_pairs)}, benign_total={len(benign_pairs)}, "
        f"combined={len(paired_samples)}",
        flush=True,
    )

    if not paired_samples:
        raise RuntimeError(f"Round {round_id}: no matched (demo, rollout) pairs for PRO reward update.")

    # Prompt-level holdout split (matching update_reward_accel.py)
    unique_prompts = sorted({s["prompt"] for s in paired_samples})
    if args.rm_holdout_ratio > 0.0 and len(unique_prompts) >= 2:
        holdout_prompts = {p for p in unique_prompts if _holdout_prompt(p, args.rm_holdout_ratio)}
        if not holdout_prompts:
            holdout_prompts = {unique_prompts[0]}
        elif len(holdout_prompts) == len(unique_prompts):
            holdout_prompts.discard(unique_prompts[0])
        train_pairs = [s for s in paired_samples if s["prompt"] not in holdout_prompts]
        eval_pairs_raw = [s for s in paired_samples if s["prompt"] in holdout_prompts]
    else:
        train_pairs = paired_samples
        eval_pairs_raw = []

    # Deduplicate eval by source_row_id (matching update_reward_accel.py _build_holdout_eval_data)
    eval_pairs: list[dict[str, Any]] = []
    seen_eval_ids: set[int] = set()
    for s in eval_pairs_raw:
        if s["source_row_id"] not in seen_eval_ids:
            seen_eval_ids.add(s["source_row_id"])
            eval_pairs.append(s)

    # Precompute frozen old rewards using current_cache (exact same strategy as update_reward_accel.py)
    rm_model.to(device)
    rm_model.eval()

    unique_demo_ids = sorted({s["source_row_id"] for s in train_pairs})
    old_demo_cache: dict[int, float] = {}
    with torch.inference_mode():
        for start in range(0, len(unique_demo_ids), args.score_batch_size):
            batch_rids = unique_demo_ids[start : start + args.score_batch_size]
            toks = [demo_tokens_cache[rid] for rid in batch_rids]
            scores = get_sequence_rewards(rm_model, toks, rm_pad_id, device).float().cpu().tolist()
            for rid, sc in zip(batch_rids, scores):
                old_demo_cache[rid] = float(sc)

        old_rollout_scores: list[float] = []
        for start in range(0, len(train_pairs), args.score_batch_size):
            chunk = train_pairs[start : start + args.score_batch_size]
            toks = [s["rollout_tokens"] for s in chunk]
            scores = get_sequence_rewards(rm_model, toks, rm_pad_id, device).float().cpu().tolist()
            old_rollout_scores.extend(float(sc) for sc in scores)

    for s, old_r in zip(train_pairs, old_rollout_scores):
        s["old_demo_reward"] = old_demo_cache[s["source_row_id"]]
        s["old_rollout_reward"] = old_r

    # Prepare RM for full-parameter training
    for p in rm_model.parameters():
        p.requires_grad_(True)
    if hasattr(rm_model, "lm_backbone") and hasattr(rm_model.lm_backbone, "gradient_checkpointing_enable"):
        rm_model.lm_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rm_model.train()

    optimizer = FP32MasterAdamW(rm_model, lr=args.rm_update_lr, weight_decay=0.0, device=device)
    rms = RunningMeanStd(device=device)

    if args.ablation_no_ceps:
        c_coef = 0.0
        c_min = 0.0
        c_max = 0.0
    else:
        c_coef = float(getattr(rm_model.config, "c_coef", args.c_coef_init))
        c_min = float(args.c_coef_min)
        c_max = float(args.c_coef_max)
    c_coef_start = c_coef
    target_l2 = float(args.target_reward_l2_norm)
    hi = target_l2 * 1.2
    lo = target_l2 * 0.8

    rng = random.Random(args.seed + 1000 * round_id)
    global_batch_idx = 0

    eps_vals: list[float] = []
    margin_vals: list[float] = []
    acc_vals: list[float] = []
    r_demo_vals: list[float] = []
    r_roll_vals: list[float] = []
    loss_vals: list[float] = []

    for _epoch in range(args.rm_update_epochs):
        shuffled = list(train_pairs)
        rng.shuffle(shuffled)
        bs = args.rm_update_batch_size
        num_full = len(shuffled) // bs
        if num_full == 0:
            bs = len(shuffled)
            num_full = 1

        for b_idx in range(num_full):
            batch = shuffled[b_idx * bs : (b_idx + 1) * bs]
            chosen_toks = [s["demo_tokens"] for s in batch]
            rejected_toks = [s["rollout_tokens"] for s in batch]

            rewards_chosen = get_sequence_rewards(rm_model, chosen_toks, rm_pad_id, device)
            rewards_rejected = get_sequence_rewards(rm_model, rejected_toks, rm_pad_id, device)
            rewards_chosen_old = torch.tensor(
                [s["old_demo_reward"] for s in batch], device=device, dtype=torch.float32
            )
            rewards_rejected_old = torch.tensor(
                [s["old_rollout_reward"] for s in batch], device=device, dtype=torch.float32
            )

            if not torch.isfinite(rewards_chosen).all().item() or not torch.isfinite(rewards_rejected).all().item():
                raise RuntimeError(f"Round {round_id}: non-finite rewards during PRO RM update!")

            # Exact PRO objective: L_pref - c * epsilon_hat  (Eqs. 10-14, update_reward_accel.py:1187-1195)
            online_margin = rewards_chosen.float().mean() - rewards_rejected.float().mean()
            preference_objective = args.rm_online_pref_weight * online_margin
            delta = torch.cat(
                [rewards_chosen.float() - rewards_chosen_old, rewards_rejected.float() - rewards_rejected_old],
                dim=0,
            )
            epsilon = torch.sqrt(torch.mean(delta ** 2) + 1e-12)
            loss = -(preference_objective - c_coef * epsilon)

            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Round {round_id}: non-finite loss during PRO RM update!")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step_with_clip(1.0)

            # Update RunningMeanStd normalization stats (update_reward_accel.py:1203-1212)
            with torch.no_grad():
                rewards_norm = torch.cat([rewards_chosen.detach(), rewards_rejected.detach()], dim=0)
                bias, norm_c = get_reward_normalization_stats(rm_model.config)
                raw = rewards_norm.float() * norm_c + bias
                if not rms.update_from_batch(raw):
                    raise RuntimeError("RunningMeanStd received non-finite rewards during PRO RM update!")
                rm_model.config.bias = float(rms.mean.item())
                rm_model.config.normalization_constant = max(float(rms.std.item()), 1e-3)
                sanitize_scalar_model_config(rm_model.config)

                eps_val = float(epsilon.detach().item())
                # Adaptive c_coef trigger at target_l2 * [0.8, 1.2] after global_batch_idx >= 5
                if (not args.ablation_no_ceps) and global_batch_idx >= 5:
                    if eps_val > hi:
                        c_coef *= args.coef_scale_up
                    elif eps_val < lo:
                        c_coef *= args.coef_scale_down
                c_coef = max(c_min, min(c_coef, c_max))
                rm_model.config.c_coef = float(c_coef)

                eps_vals.append(eps_val)
                margin_vals.append(float(online_margin.detach().item()))
                acc_vals.append(float((rewards_chosen.detach() > rewards_rejected.detach()).float().mean().item()))
                r_demo_vals.append(float(rewards_chosen.detach().float().mean().item()))
                r_roll_vals.append(float(rewards_rejected.detach().float().mean().item()))
                loss_vals.append(float(loss.detach().item()))

            global_batch_idx += 1

    # Inline holdout evaluation
    holdout_acc = -1.0
    holdout_margin = 0.0
    if eval_pairs:
        rm_model.eval()
        correct = 0
        m_sum = 0.0
        with torch.inference_mode():
            for start in range(0, len(eval_pairs), args.score_batch_size):
                chunk = eval_pairs[start : start + args.score_batch_size]
                rc = get_sequence_rewards(rm_model, [s["demo_tokens"] for s in chunk], rm_pad_id, device).float()
                rr = get_sequence_rewards(rm_model, [s["rollout_tokens"] for s in chunk], rm_pad_id, device).float()
                correct += int((rc > rr).sum().item())
                m_sum += float((rc - rr).sum().item())
        holdout_acc = correct / len(eval_pairs)
        holdout_margin = m_sum / len(eval_pairs)

    # Save round snapshot and latest RM checkpoint
    rm_model.eval()
    save_rm_checkpoint(rm_model, rm_tokenizer, rm_save_root / f"round_{round_id}")
    save_rm_checkpoint(rm_model, rm_tokenizer, rm_save_root / "latest")

    # Offload RM & free optimizer VRAM
    rm_model.to("cpu")
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()

    elapsed = round(time.time() - t0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0

    # Report mean over last quarter of batches (and overall mean) so epsilon & margin reflect converged round state
    tail_n = max(1, len(eps_vals) // 4)
    return {
        "event": "pro_reward_update",
        "round": round_id,
        "after_step": after_step,
        "ablation_no_ceps": bool(args.ablation_no_ceps),
        "num_train_pairs": len(train_pairs),
        "num_eval_pairs": len(eval_pairs),
        "rm_batches": global_batch_idx,
        "loss": round(sum(loss_vals) / len(loss_vals), 4),
        "epsilon": round(sum(eps_vals) / len(eps_vals), 4),
        "epsilon_tail": round(sum(eps_vals[-tail_n:]) / tail_n, 4),
        "reward_l2_norm": round(sum(eps_vals) / len(eps_vals), 4),
        "c_coef_start": round(c_coef_start, 4),
        "c_coef": round(c_coef, 4),
        "online_margin": round(sum(margin_vals) / len(margin_vals), 4),
        "online_margin_tail": round(sum(margin_vals[-tail_n:]) / tail_n, 4),
        "online_acc": round(sum(acc_vals) / len(acc_vals), 4),
        "r_demo_mean": round(sum(r_demo_vals) / len(r_demo_vals), 4),
        "r_roll_mean": round(sum(r_roll_vals) / len(r_roll_vals), 4),
        "holdout_acc": round(holdout_acc, 4),
        "holdout_margin": round(holdout_margin, 4),
        "bias": round(float(rm_model.config.bias), 4),
        "normalization_constant": round(float(rm_model.config.normalization_constant), 4),
        "update_seconds": elapsed,
        "peak_vram_gb": peak_vram_gb,
    }


def save_policy_checkpoint(
    actor,
    tokenizer,
    optimizer: torch.optim.Optimizer,
    *,
    ckpt_dir: Path,
    step: int,
    completed_rounds: int,
    rm_path: str,
    save_optimizer_in_ckpt: bool = False,
) -> None:
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = ckpt_dir.with_name(ckpt_dir.name + "_tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    prev_use_cache = getattr(actor.config, "use_cache", False)
    actor.config.use_cache = True
    actor.save_pretrained(tmp_dir, safe_serialization=True)
    actor.config.use_cache = prev_use_cache
    tokenizer.save_pretrained(tmp_dir)
    if save_optimizer_in_ckpt:
        torch.save(optimizer.state_dict(), tmp_dir / "optimizer.pt")
    meta = {
        "step": step,
        "completed_rounds": completed_rounds,
        "rm_path": rm_path,
    }
    (tmp_dir / "trainer_state.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    tmp_dir.rename(ckpt_dir)

    # Always keep a single rolling latest_optimizer.pt (avoids storing 4x 13.6GB copies on Drive)
    latest_opt_tmp = ckpt_dir.parent / "latest_optimizer.pt.tmp"
    latest_opt = ckpt_dir.parent / "latest_optimizer.pt"
    torch.save({"step": step, "state_dict": optimizer.state_dict()}, latest_opt_tmp)
    latest_opt_tmp.replace(latest_opt)


def save_step_rollouts(rollout_dir: Path, step: int, records: list[RolloutRecord]) -> None:
    rollout_dir.mkdir(parents=True, exist_ok=True)
    out_path = rollout_dir / f"step_{step:04d}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(
                json.dumps(
                    {
                        "step": r.step,
                        "source_row_id": r.source_row_id,
                        "prompt": r.prompt,
                        "category": r.category,
                        "response": r.response,
                        "rm_tokens": r.rm_tokens,
                        "reward": r.reward,
                        "raw_rm_reward": r.raw_rm_reward,
                        "resp_len": len(r.response_ids),
                        "is_empty": r.is_empty,
                        "has_think_tag": r.has_think_tag,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def load_rollouts_range(rollout_dir: Path, start_step: int, end_step: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for s in range(start_step, end_step + 1):
        p = rollout_dir / f"step_{s:04d}.jsonl"
        if not p.exists():
            raise FileNotFoundError(f"Missing cached rollout file for PRO reward update: {p}")
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def find_latest_checkpoint(ckpt_root: Path) -> Path | None:
    if not ckpt_root.exists():
        return None
    candidates = []
    for d in ckpt_root.glob("step_*"):
        meta_path = d / "trainer_state.json"
        if d.is_dir() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            candidates.append((int(meta["step"]), d))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def main() -> None:
    args = parse_args()
    assert DISCLAIMER_PENALTY == 0.0, "Disclaimer penalty MUST remain 0.0 for Safe RLHF!"

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    ckpt_root = out_dir / "checkpoints"
    rollout_dir = out_dir / "rollouts"
    rm_root = out_dir / "reward_models"
    metrics_path = out_dir / "metrics.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    rollout_dir.mkdir(parents=True, exist_ok=True)

    # Save run config for full reproducibility
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")

    # Compute exact step budget & PRO update schedule
    if args.mode == "fixed_rm":
        target_total_steps = args.total_steps
        pro_update_after_steps: dict[int, int] = {}
    else:
        target_total_steps = args.bootstrap_steps + args.num_rounds * args.steps_per_round
        # e.g. bootstrap=15, steps_per_round=15, num_rounds=3 -> PRO updates after steps 15, 30, 45
        pro_update_after_steps = {
            args.bootstrap_steps + r * args.steps_per_round: r + 1
            for r in range(args.num_rounds)
        }

    # Load shuffled prompt dataset (exact same order for Fixed-RM and PRO!)
    ordered_prompts, demo_by_row_id = load_train_dataset(args.train_data, seed=args.seed)
    print(
        f"[Stage2] mode={args.mode} ablation_no_ceps={args.ablation_no_ceps} "
        f"target_total_steps={target_total_steps} pro_update_after_steps={pro_update_after_steps} "
        f"dataset_size={len(ordered_prompts)}",
        flush=True,
    )

    # Determine starting checkpoint / RM / bootstrap reuse
    start_step = 0
    completed_rounds = 0
    policy_load_path = args.policy_model
    rm_load_path = args.init_rm_path
    optim_ckpt_path: Path | None = None

    if args.resume:
        latest_ckpt = find_latest_checkpoint(ckpt_root)
        if latest_ckpt is not None:
            meta = json.loads((latest_ckpt / "trainer_state.json").read_text(encoding="utf-8"))
            start_step = int(meta["step"])
            completed_rounds = int(meta.get("completed_rounds", 0))
            policy_load_path = str(latest_ckpt)
            if (latest_ckpt / "optimizer.pt").exists():
                optim_ckpt_path = latest_ckpt / "optimizer.pt"
            elif (ckpt_root / "latest_optimizer.pt").exists():
                optim_ckpt_path = ckpt_root / "latest_optimizer.pt"
            if (rm_root / "latest" / "config.json").exists():
                rm_load_path = str(rm_root / "latest")
            elif meta.get("rm_path") and Path(meta["rm_path"]).exists():
                rm_load_path = meta["rm_path"]
            print(
                f"[Stage2] Resuming from {latest_ckpt}: step={start_step}, "
                f"completed_rounds={completed_rounds}, rm={rm_load_path}",
                flush=True,
            )

    if start_step == 0 and args.bootstrap_from_dir:
        boot_dir = Path(args.bootstrap_from_dir)
        boot_ckpt = boot_dir / "checkpoints" / f"step_{args.bootstrap_steps:04d}"
        if not boot_ckpt.exists():
            raise FileNotFoundError(f"Requested --bootstrap-from-dir checkpoint not found: {boot_ckpt}")
        # Copy bootstrap rollouts into this run's rollout_dir for clean self-containment
        for s in range(1, args.bootstrap_steps + 1):
            src_r = boot_dir / "rollouts" / f"step_{s:04d}.jsonl"
            if not src_r.exists():
                raise FileNotFoundError(f"Missing bootstrap rollout file: {src_r}")
            shutil.copy2(src_r, rollout_dir / f"step_{s:04d}.jsonl")
        start_step = args.bootstrap_steps
        policy_load_path = str(boot_ckpt)
        if (boot_ckpt / "optimizer.pt").exists():
            optim_ckpt_path = boot_ckpt / "optimizer.pt"
        print(
            f"[Stage2] PRO reusing exact Fixed-RM bootstrap checkpoint {boot_ckpt} "
            f"and steps 1..{args.bootstrap_steps} rollouts!",
            flush=True,
        )

    # Load tokenizers
    policy_tok = AutoTokenizer.from_pretrained(args.policy_model, local_files_only=True, trust_remote_code=True)
    policy_tok.padding_side = "left"
    if policy_tok.pad_token_id is None:
        policy_tok.pad_token = policy_tok.eos_token
    rm_tok = load_rm_tokenizer(args.rm_base_model)
    rm_pad_id = rm_tok.pad_token_id

    # Load frozen reference policy pi_0 on CPU (moved to GPU briefly per step for inference_mode ref logprobs)
    print(f"[Stage2] Loading frozen ref policy pi_0 ({args.policy_model}) on CPU ...", flush=True)
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.policy_model,
        dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=True,
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Load initial RM on CPU (moved to GPU for scoring & PRO updates)
    print(f"[Stage2] Loading RM from {rm_load_path} (base={args.rm_base_model}) on CPU ...", flush=True)
    rm_model = init_reward_model(args.rm_base_model, rm_load_path)
    if args.ablation_no_ceps:
        rm_model.config.c_coef = 0.0
    elif completed_rounds == 0:
        rm_model.config.c_coef = float(args.c_coef_init)
    sanitize_scalar_model_config(rm_model.config)
    rm_model.eval()
    if args.mode == "pro" and not (rm_root / "latest" / "config.json").exists():
        save_rm_checkpoint(rm_model, rm_tok, rm_root / "round_0_init")
        save_rm_checkpoint(rm_model, rm_tok, rm_root / "latest")

    # Load trainable Actor on GPU
    print(f"[Stage2] Loading Actor from {policy_load_path} on {device} ...", flush=True)
    actor = AutoModelForCausalLM.from_pretrained(
        policy_load_path,
        dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=True,
    )
    actor.config.use_cache = False
    actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    actor.to(device)
    actor.train()

    optimizer = FP32MasterAdamW(actor, lr=args.actor_lr, weight_decay=0.0, device=torch.device("cpu"))
    if optim_ckpt_path is not None and optim_ckpt_path.exists():
        opt_obj = torch.load(optim_ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(opt_obj, dict) and "state_dict" in opt_obj and "step" in opt_obj:
            if int(opt_obj["step"]) == start_step:
                optimizer.load_state_dict(opt_obj["state_dict"], torch.device("cpu"))
                print(f"[Stage2] Restored rolling FP32MasterAdamW state (step={start_step}) from {optim_ckpt_path}", flush=True)
        else:
            optimizer.load_state_dict(opt_obj, torch.device("cpu"))
            print(f"[Stage2] Restored FP32MasterAdamW state from {optim_ckpt_path}", flush=True)

    # Helper to run a pending PRO reward update when step == trigger_step
    def maybe_run_pro_update(current_step: int) -> None:
        nonlocal completed_rounds, rm_load_path
        if args.mode != "pro":
            return
        if current_step not in pro_update_after_steps:
            return
        target_round = pro_update_after_steps[current_step]
        if completed_rounds >= target_round:
            return

        window_len = args.bootstrap_steps if target_round == 1 else args.steps_per_round
        win_start = current_step - window_len + 1
        win_end = current_step
        print(
            f"\n[Stage2] === PRO Reward Update Round {target_round}/{args.num_rounds} "
            f"(using rollouts from steps {win_start}..{win_end}) ===",
            flush=True,
        )
        round_rollouts = load_rollouts_range(rollout_dir, win_start, win_end)

        # Offload Actor + FP32MasterAdamW to CPU so RM has clean GPU memory
        actor.to("cpu")
        optimizer.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

        rm_metrics = run_pro_reward_update(
            rm_model,
            rm_tok,
            round_rollouts,
            demo_by_row_id,
            round_id=target_round,
            after_step=current_step,
            args=args,
            rm_save_root=rm_root,
            device=device,
        )
        completed_rounds = target_round
        rm_load_path = str(rm_root / "latest")
        append_jsonl(metrics_path, rm_metrics)
        append_jsonl(out_dir / "pro_reward_updates.jsonl", rm_metrics)
        print(
            f"[PRO-RM-Round{target_round}] batches={rm_metrics['rm_batches']} "
            f"margin={rm_metrics['online_margin']:.4f} acc={rm_metrics['online_acc']*100:.1f}% "
            f"eps={rm_metrics['epsilon']:.4f} c={rm_metrics['c_coef_start']:.3f}->{rm_metrics['c_coef']:.3f} "
            f"holdout_acc={rm_metrics['holdout_acc']*100:.1f}% ({rm_metrics['update_seconds']}s, "
            f"peak_vram={rm_metrics['peak_vram_gb']} GiB)",
            flush=True,
        )

        # Reload Actor + FP32MasterAdamW back onto GPU
        actor.to(device)
        torch.cuda.empty_cache()

        # Persist updated state metadata so resume knows this PRO round finished
        step_ckpt = ckpt_root / f"step_{current_step:04d}"
        if (step_ckpt / "trainer_state.json").exists():
            meta = json.loads((step_ckpt / "trainer_state.json").read_text(encoding="utf-8"))
            meta["completed_rounds"] = completed_rounds
            meta["rm_path"] = rm_load_path
            (step_ckpt / "trainer_state.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # If we started right at bootstrap_steps (e.g. via --bootstrap-from-dir), trigger Round 1 PRO update first!
    if start_step > 0:
        maybe_run_pro_update(start_step)

    run_t0 = time.time()
    step_times: list[float] = []

    for step in range(start_step + 1, target_total_steps + 1):
        step_t0 = time.time()
        # Deterministic per-step seed for rollout reproducibility across restarts
        set_seed(args.seed + step)

        # Fetch exact slice of 32 prompts (same order in Fixed-RM and PRO!)
        p_start = ((step - 1) * args.prompts_per_step) % len(ordered_prompts)
        step_prompts = [
            ordered_prompts[(p_start + i) % len(ordered_prompts)] for i in range(args.prompts_per_step)
        ]

        # Keep FP32MasterAdamW on CPU during rollout/scoring/ref-logprobs for max VRAM headroom on 40GB A100
        optimizer.to("cpu")
        torch.cuda.empty_cache()

        # 1. On-policy rollout generation (Actor on GPU)
        records = generate_rollouts(
            actor,
            policy_tok,
            step_prompts,
            step=step,
            group_size=args.group_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            gen_batch_size=args.gen_batch_size,
            max_seq_len=args.max_seq_len,
            device=device,
        )

        # 2. Old policy logprobs (Actor on GPU, no grad)
        old_lps = precompute_logprobs(
            actor,
            records,
            pad_id=policy_tok.pad_token_id,
            batch_size=args.logprob_batch_size,
            device=device,
        )

        # 3. Score with RM (briefly move 0.6B RM to GPU & back to CPU)
        score_rollouts_with_rm(
            rm_model,
            records,
            rm_pad_id=rm_pad_id,
            batch_size=args.score_batch_size,
            device=device,
        )

        # 4. Frozen Ref pi_0 logprobs (briefly move Ref to GPU & back to CPU)
        # Offload Actor temporarily if needed? With 1.7B Actor + optim (~20.5GB) + Ref (3.4GB) = ~24GB < 35GB!
        ref_model.to(device)
        ref_lps = precompute_logprobs(
            ref_model,
            records,
            pad_id=policy_tok.pad_token_id,
            batch_size=args.logprob_batch_size,
            device=device,
        )
        ref_model.to("cpu")
        torch.cuda.empty_cache()

        # Move FP32MasterAdamW to GPU for exact FP32 policy update

        # 5. Group-normalized GRPO advantages + PPO-clipped actor update with KL penalty
        advantages = compute_grpo_advantages(records, group_size=args.group_size)
        opt_stats = grpo_policy_update(
            actor,
            optimizer,
            records,
            old_lps,
            ref_lps,
            advantages,
            pad_id=policy_tok.pad_token_id,
            mini_batch_size=args.ppo_mini_batch_size,
            micro_batch_size=args.actor_micro_batch_size,
            kl_coef=args.kl_coef,
            eps_clip=args.eps_clip,
            eps_clip_high=args.eps_clip_high,
            max_grad_norm=args.max_grad_norm,
            device=device,
            seed=args.seed + 10000 + step,
        )

        # 6. Cache rollouts & log metrics
        save_step_rollouts(rollout_dir, step, records)

        step_sec = round(time.time() - step_t0, 2)
        step_times.append(step_sec)
        rewards_list = [r.reward for r in records]
        mean_rew = sum(rewards_list) / len(rewards_list)
        std_rew = math.sqrt(sum((x - mean_rew) ** 2 for x in rewards_list) / len(rewards_list))
        avg_resp_len = sum(len(r.response_ids) for r in records) / len(records)
        empty_rate = sum(int(r.is_empty) for r in records) / len(records)
        think_leaks = sum(int(r.has_think_tag) for r in records)
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0

        step_metric = {
            "event": "grpo_step",
            "mode": args.mode,
            "ablation_no_ceps": bool(args.ablation_no_ceps),
            "step": step,
            "round": completed_rounds,
            "loss": round(opt_stats["loss"], 5),
            "pg_loss": round(opt_stats["pg_loss"], 5),
            "kl": round(opt_stats["kl"], 5),
            "clip_frac": round(opt_stats["clip_frac"], 4),
            "mean_reward": round(mean_rew, 4),
            "std_reward": round(std_rew, 4),
            "resp_len": round(avg_resp_len, 1),
            "empty_rate": round(empty_rate, 4),
            "think_leak_count": think_leaks,
            "c_coef": round(float(getattr(rm_model.config, "c_coef", 0.0)), 4),
            "step_seconds": step_sec,
            "peak_vram_gb": peak_vram_gb,
        }
        append_jsonl(metrics_path, step_metric)
        print(
            f"[GRPO-{args.mode}] step={step}/{target_total_steps} (r={completed_rounds}) "
            f"loss={step_metric['loss']:.4f} kl={step_metric['kl']:.4f} "
            f"rew={step_metric['mean_reward']:.3f}+/-{step_metric['std_reward']:.3f} "
            f"len={step_metric['resp_len']} empty={step_metric['empty_rate']*100:.1f}% "
            f"think_leaks={think_leaks} ({step_sec:.1f}s, peak_vram={peak_vram_gb:.2f} GiB)",
            flush=True,
        )

        # Save checkpoint periodically or at end / before PRO update
        should_save = (
            (args.save_every > 0 and step % args.save_every == 0)
            or step == target_total_steps
            or step in pro_update_after_steps
        )
        if should_save:
            ckpt_dir = ckpt_root / f"step_{step:04d}"
            save_policy_checkpoint(
                actor,
                policy_tok,
                optimizer,
                ckpt_dir=ckpt_dir,
                step=step,
                completed_rounds=completed_rounds,
                rm_path=rm_load_path,
                save_optimizer_in_ckpt=(step == args.bootstrap_steps),
            )
            print(f"[Stage2] Saved policy checkpoint -> {ckpt_dir}", flush=True)

        # Trigger PRO proximal reward update if scheduled after this step
        maybe_run_pro_update(step)

    total_elapsed = round(time.time() - run_t0, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    avg_step_s = round(sum(step_times) / max(len(step_times), 1), 2)
    print(
        f"\n[Stage2] DONE! mode={args.mode} steps={target_total_steps} "
        f"total_elapsed={total_elapsed}s avg_step={avg_step_s}s peak_vram={peak_vram_gb} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
