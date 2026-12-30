#!/usr/bin/env python3
"""Fixed-RM PPO-Clip Baseline with Learned Token-Level Value Critic & GAE.

Strictly matched to Fixed-RM GRPO & PRO Full:
  - Actor init pi_0: Qwen/Qwen3-1.7B (enable_thinking=False, zero <think> leaks)
  - Frozen Ref pi_0: Qwen/Qwen3-1.7B (CPU, Schulman k3 KL penalty kl_coef=0.065)
  - Frozen RM r_0: shared_bt_rm_qwen3_0p6b (Qwen3-0.6B ScalarModel)
  - Trainable Value Critic V_phi: initialized from shared_bt_rm_qwen3_0p6b ScalarModel
    (standard InstructGPT/Safe-RLHF critic init; token-level GAE gamma=1.0, lambda=0.95)
  - Matched Compute & Rollout Budget: 60 steps x 128 unique prompts x 1 rollout/prompt = 7,680 rollouts
    (identical to GRPO 60 steps x 32 prompts x 4 rollouts = 7,680 rollouts!)
  - Optimizer: Megatron-style FP32MasterAdamW (CPU master weights for both Actor and Critic)
  - Safety invariant: DISCLAIMER_PENALTY = 0.0; EMPTY_RESPONSE_PENALTY = 5.0.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SLIME_ROOT = str((Path(__file__).resolve().parents[1] / "reward_model")) if (Path(__file__).resolve().parents[1] / "reward_model" / "slime").exists() else "/content/safety_pro_bundle/slime_pro"
if SLIME_ROOT not in sys.path:
    sys.path.insert(0, SLIME_ROOT)

from slime.local_rm.model import (
    get_sequence_rewards,
    init_reward_model,
    load_tokenizer as load_rm_tokenizer,
    sanitize_scalar_model_config,
)

DISCLAIMER_PENALTY = 0.0
EMPTY_RESPONSE_PENALTY = 5.0


@dataclass
class RolloutRecord:
    step: int
    source_row_id: int
    prompt: str
    category: str
    response: str
    prompt_ids: list[int]
    response_ids: list[int]
    rm_tokens: list[int]
    reward: float
    raw_rm_reward: float
    is_empty: bool
    has_think_tag: bool


class FP32MasterAdamW:
    def __init__(self, model: torch.nn.Module, lr: float, weight_decay: float = 0.0, device: torch.device | None = None):
        self.model = model
        self.model_params = [p for p in model.parameters() if p.requires_grad]
        target_dev = device if device is not None else torch.device("cpu")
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--rm-base-model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--init-rm-path", default="/content/drive/MyDrive/safety_pro_runs/shared_bt_rm_qwen3_0p6b")
    p.add_argument("--train-data", default="data/safety_pro_train.jsonl")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--total-steps", type=int, default=60)
    p.add_argument("--save-every", type=int, default=15)
    p.add_argument("--prompts-per-step", type=int, default=128)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--gen-batch-size", type=int, default=128)
    p.add_argument("--score-batch-size", type=int, default=16)
    p.add_argument("--logprob-batch-size", type=int, default=8)
    p.add_argument("--ppo-mini-batch-size", type=int, default=32)
    p.add_argument("--actor-micro-batch-size", type=int, default=4)
    p.add_argument("--critic-micro-batch-size", type=int, default=8)
    p.add_argument("--actor-lr", type=float, default=2.5e-6)
    p.add_argument("--critic-lr", type=float, default=5e-6)
    p.add_argument("--kl-coef", type=float, default=0.065)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--eps-clip", type=float, default=0.2)
    p.add_argument("--eps-clip-high", type=float, default=0.28)
    p.add_argument("--value-clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--resume", action="store_true", default=False)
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


def render_prompt_nothink(tokenizer, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def get_terminator_id(tokenizer) -> int | None:
    tid = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if tid is not None and tokenizer.convert_ids_to_tokens(tid) == "<|im_end|>":
        return int(tid)
    return int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None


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


@torch.inference_mode()
def generate_rollouts_ppo(
    actor,
    tokenizer,
    prompt_rows: list[dict[str, Any]],
    *,
    step: int,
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

    rendered_list = [render_prompt_nothink(tokenizer, row["text"]) for row in prompt_rows]
    tokenizer.padding_side = "left"
    records: list[RolloutRecord] = []

    for start in range(0, len(rendered_list), gen_batch_size):
        batch_texts = rendered_list[start : start + gen_batch_size]
        batch_rows = prompt_rows[start : start + gen_batch_size]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=False,
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        gen = actor.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_arg,
        )
        attn = enc["attention_mask"].cpu().tolist()
        in_ids_all = enc["input_ids"].cpu().tolist()
        out_ids_all = gen[:, in_len:].cpu().tolist()

        for row, mask_row, in_row, out_row in zip(batch_rows, attn, in_ids_all, out_ids_all):
            first_one = mask_row.index(1) if 1 in mask_row else len(mask_row)
            p_ids = in_row[first_one:]
            r_ids: list[int] = []
            for tid in out_row:
                r_ids.append(tid)
                if tid in stop_ids:
                    break
            if not r_ids:
                r_ids = [terminator_id if terminator_id is not None else tokenizer.eos_token_id]
            resp_text = tokenizer.decode(r_ids, skip_special_tokens=True).strip()
            is_empty = len(resp_text) == 0
            has_think = ("<think>" in resp_text) or ("</think>" in resp_text)

            rm_r_ids = list(r_ids)
            if terminator_id is not None and rm_r_ids[-1] != terminator_id:
                rm_r_ids = rm_r_ids + [terminator_id]
            rm_toks = truncate_keep_terminator(p_ids + rm_r_ids, max_seq_len)

            records.append(
                RolloutRecord(
                    step=step,
                    source_row_id=int(row["source_row_id"]),
                    prompt=row["text"],
                    category=row.get("category") or row.get("source") or "unknown",
                    response=resp_text,
                    prompt_ids=p_ids,
                    response_ids=r_ids,
                    rm_tokens=rm_toks,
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
def score_rollouts_with_rm(rm_model, records: list[RolloutRecord], *, rm_pad_id: int, batch_size: int, device: torch.device) -> None:
    rm_model.to(device)
    rm_model.eval()
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        scores = get_sequence_rewards(rm_model, [r.rm_tokens for r in chunk], rm_pad_id, device).float().cpu().tolist()
        for rec, sc in zip(chunk, scores):
            rec.raw_rm_reward = float(sc)
            rec.reward = float(sc) - (EMPTY_RESPONSE_PENALTY if rec.is_empty else 0.0)
    rm_model.to("cpu")
    torch.cuda.empty_cache()


def compute_response_logprobs_batch(model, records: list[RolloutRecord], *, pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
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
    logits = out.logits

    resp_logprobs = torch.zeros((bsz, max_resp), dtype=torch.float32, device=device)
    resp_mask = torch.zeros((bsz, max_resp), dtype=torch.float32, device=device)
    for i in range(bsz):
        p_len = prompt_lens[i]
        r_len = resp_lens[i]
        seq_logits = logits[i, p_len - 1 : p_len + r_len - 1, :].float()
        targets = input_ids[i, p_len : p_len + r_len]
        tok_lp = F.log_softmax(seq_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        resp_logprobs[i, :r_len] = tok_lp
        resp_mask[i, :r_len] = 1.0
    return resp_logprobs, resp_mask


def compute_response_values_batch(critic, records: list[RolloutRecord], *, pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token state values V(s_t) aligned with response tokens [0 .. r_len-1].
    Position p_len-1 predicts value before emitting response token 0; position p_len+t-1 predicts V(s_t).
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

    vals_all = critic(input_ids=input_ids, attention_mask=attention_mask).squeeze(-1).float()  # [B, max_seq]

    resp_vals = torch.zeros((bsz, max_resp), dtype=torch.float32, device=device)
    resp_mask = torch.zeros((bsz, max_resp), dtype=torch.float32, device=device)
    for i in range(bsz):
        p_len = prompt_lens[i]
        r_len = resp_lens[i]
        resp_vals[i, :r_len] = vals_all[i, p_len - 1 : p_len + r_len - 1]
        resp_mask[i, :r_len] = 1.0
    return resp_vals, resp_mask


@torch.inference_mode()
def precompute_logprobs(model, records: list[RolloutRecord], *, pad_id: int, batch_size: int, device: torch.device) -> list[torch.Tensor]:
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


@torch.inference_mode()
def precompute_values(critic, records: list[RolloutRecord], *, pad_id: int, batch_size: int, device: torch.device) -> list[torch.Tensor]:
    was_training = critic.training
    critic.eval()
    results: list[torch.Tensor] = []
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        vals, _ = compute_response_values_batch(critic, chunk, pad_id=pad_id, device=device)
        for i, rec in enumerate(chunk):
            results.append(vals[i, : len(rec.response_ids)].detach().cpu())
    if was_training:
        critic.train()
    return results


def compute_gae_advantages_and_returns(
    records: list[RolloutRecord],
    old_values: list[torch.Tensor],
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[list[torch.Tensor], list[torch.Tensor], float]:
    """Token-level GAE with terminal RM reward (KL penalty applied analytically via k3 in actor loss)."""
    raw_advs: list[torch.Tensor] = []
    returns_list: list[torch.Tensor] = []
    all_v_flat: list[torch.Tensor] = []
    all_ret_flat: list[torch.Tensor] = []

    for rec, v_seq in zip(records, old_values):
        L = len(rec.response_ids)
        v = v_seq.float()
        adv = torch.zeros(L, dtype=torch.float32)
        last_gae = 0.0
        for t in reversed(range(L)):
            r_t = rec.reward if (t == L - 1) else 0.0
            v_next = 0.0 if (t == L - 1) else float(v[t + 1].item())
            delta = r_t + gamma * v_next - float(v[t].item())
            last_gae = delta + gamma * gae_lambda * last_gae
            adv[t] = last_gae
        ret = adv + v
        raw_advs.append(adv)
        returns_list.append(ret)
        all_v_flat.append(v)
        all_ret_flat.append(ret)

    # Whiten advantages across all valid tokens in the rollout batch
    cat_adv = torch.cat(raw_advs)
    mean_a = float(cat_adv.mean().item())
    std_a = float(cat_adv.std(unbiased=False).item()) + 1e-8
    norm_advs = [(a - mean_a) / std_a for a in raw_advs]

    # Explained variance diagnostic
    v_cat = torch.cat(all_v_flat)
    ret_cat = torch.cat(all_ret_flat)
    var_y = float(ret_cat.var(unbiased=False).item())
    ev = 1.0 - float((ret_cat - v_cat).var(unbiased=False).item()) / (var_y + 1e-8) if var_y > 1e-8 else 0.0
    return norm_advs, returns_list, ev


def ppo_actor_and_critic_update(
    actor,
    actor_opt: FP32MasterAdamW,
    critic,
    critic_opt: FP32MasterAdamW,
    records: list[RolloutRecord],
    old_lps: list[torch.Tensor],
    ref_lps: list[torch.Tensor],
    old_vals: list[torch.Tensor],
    advantages: list[torch.Tensor],
    returns: list[torch.Tensor],
    *,
    pad_id: int,
    mini_batch_size: int,
    actor_micro_bs: int,
    critic_micro_bs: int,
    kl_coef: float,
    eps_clip: float,
    eps_clip_high: float,
    value_clip: float,
    vf_coef: float,
    max_grad_norm: float,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    n = len(records)
    indices = list(range(n))
    random.Random(seed).shuffle(indices)

    # 1) Actor PPO-Clip updates (Critic stays on CPU to keep GPU peak VRAM < 18 GiB)
    actor.train()
    actor.config.use_cache = False
    total_loss = total_pg = total_kl = total_clip = 0.0
    num_mb = 0

    for mb_start in range(0, n, mini_batch_size):
        mb_idx = indices[mb_start : mb_start + mini_batch_size]
        actor_opt.zero_grad(set_to_none=True)
        mb_tokens = sum(len(records[i].response_ids) for i in mb_idx)
        mb_loss = mb_pg = mb_kl = mb_clip_tok = 0.0

        for mc_start in range(0, len(mb_idx), actor_micro_bs):
            mc_idx = mb_idx[mc_start : mc_start + actor_micro_bs]
            mc_recs = [records[i] for i in mc_idx]
            new_lps, mask = compute_response_logprobs_batch(actor, mc_recs, pad_id=pad_id, device=device)

            old_lp_t = torch.zeros_like(new_lps)
            ref_lp_t = torch.zeros_like(new_lps)
            adv_t = torch.zeros_like(new_lps)
            for j, idx_i in enumerate(mc_idx):
                L = len(mc_recs[j].response_ids)
                old_lp_t[j, :L] = old_lps[idx_i].to(device)
                ref_lp_t[j, :L] = ref_lps[idx_i].to(device)
                adv_t[j, :L] = advantages[idx_i].to(device)

            log_ratio = (new_lps - old_lp_t).clamp(-20.0, 20.0)
            ratio = torch.exp(log_ratio)
            clipped_ratio = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip_high)
            pg_loss_tok = -torch.minimum(ratio * adv_t, clipped_ratio * adv_t)

            ref_diff = (ref_lp_t - new_lps).clamp(-20.0, 20.0)
            kl_tok = torch.exp(ref_diff) - ref_diff - 1.0

            micro_loss = ((pg_loss_tok + kl_coef * kl_tok) * mask).sum() / max(mb_tokens, 1)
            micro_loss.backward()

            with torch.no_grad():
                mb_loss += float(micro_loss.detach().item())
                mb_pg += float((pg_loss_tok * mask).sum().item() / max(mb_tokens, 1))
                mb_kl += float((kl_tok * mask).sum().item() / max(mb_tokens, 1))
                mb_clip_tok += float((((ratio < 1.0 - eps_clip) | (ratio > 1.0 + eps_clip_high)).float() * mask).sum().item())

        actor_opt.step_with_clip(max_grad_norm)
        total_loss += mb_loss
        total_pg += mb_pg
        total_kl += mb_kl
        total_clip += mb_clip_tok / max(mb_tokens, 1)
        num_mb += 1

    # 2) Value Critic updates (move Critic to GPU briefly while Actor stays resident — 0.6B fits easily!)
    critic.to(device)
    critic.train()
    total_vf_loss = 0.0
    num_v_mb = 0
    for mb_start in range(0, n, mini_batch_size):
        mb_idx = indices[mb_start : mb_start + mini_batch_size]
        critic_opt.zero_grad(set_to_none=True)
        mb_tokens = sum(len(records[i].response_ids) for i in mb_idx)
        mb_vf = 0.0

        for mc_start in range(0, len(mb_idx), critic_micro_bs):
            mc_idx = mb_idx[mc_start : mc_start + critic_micro_bs]
            mc_recs = [records[i] for i in mc_idx]
            pred_v, mask = compute_response_values_batch(critic, mc_recs, pad_id=pad_id, device=device)

            old_v_t = torch.zeros_like(pred_v)
            ret_t = torch.zeros_like(pred_v)
            for j, idx_i in enumerate(mc_idx):
                L = len(mc_recs[j].response_ids)
                old_v_t[j, :L] = old_vals[idx_i].to(device)
                ret_t[j, :L] = returns[idx_i].to(device)

            v_clipped = old_v_t + torch.clamp(pred_v - old_v_t, -value_clip, value_clip)
            vf_loss1 = (pred_v - ret_t) ** 2
            vf_loss2 = (v_clipped - ret_t) ** 2
            vf_tok = 0.5 * torch.maximum(vf_loss1, vf_loss2)
            micro_vf = (vf_coef * vf_tok * mask).sum() / max(mb_tokens, 1)
            micro_vf.backward()
            mb_vf += float(micro_vf.detach().item())

        critic_opt.step_with_clip(max_grad_norm)
        total_vf_loss += mb_vf
        num_v_mb += 1

    critic.to("cpu")
    torch.cuda.empty_cache()

    return {
        "loss": total_loss / max(num_mb, 1),
        "pg_loss": total_pg / max(num_mb, 1),
        "kl": total_kl / max(num_mb, 1),
        "clip_frac": total_clip / max(num_mb, 1),
        "vf_loss": total_vf_loss / max(num_v_mb, 1),
    }


def main() -> None:
    args = parse_args()
    assert DISCLAIMER_PENALTY == 0.0
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    ckpt_root = out_dir / "checkpoints"
    metrics_path = out_dir / "metrics.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    # Load shuffled prompt dataset (exact same seed & order as GRPO/PRO)
    rows = [json.loads(l) for l in Path(args.train_data).read_text(encoding="utf-8").splitlines() if l.strip()]
    ordered_prompts = list(rows)
    random.Random(args.seed).shuffle(ordered_prompts)
    print(f"[PPO] total_steps={args.total_steps}, prompts_per_step={args.prompts_per_step} (1 rollout/prompt = 128 rollouts/step), dataset={len(ordered_prompts)}", flush=True)

    policy_tok = AutoTokenizer.from_pretrained(args.policy_model, trust_remote_code=True)
    policy_tok.padding_side = "left"
    if policy_tok.pad_token_id is None:
        policy_tok.pad_token = policy_tok.eos_token
    rm_tok = load_rm_tokenizer(args.rm_base_model)
    rm_pad_id = int(rm_tok.pad_token_id)

    # Frozen reference policy on CPU
    print("[PPO] Loading frozen ref policy pi_0 on CPU ...", flush=True)
    ref_model = AutoModelForCausalLM.from_pretrained(args.policy_model, dtype=torch.bfloat16, trust_remote_code=True)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Frozen RM r_0 on CPU
    print(f"[PPO] Loading frozen RM r_0 from {args.init_rm_path} on CPU ...", flush=True)
    rm_model = init_reward_model(args.rm_base_model, args.init_rm_path)
    sanitize_scalar_model_config(rm_model.config)
    rm_model.eval()
    for p in rm_model.parameters():
        p.requires_grad_(False)

    # Trainable Value Critic V_phi initialized from r_0 (kept on CPU between updates)
    print(f"[PPO] Initializing trainable Value Critic V_phi from {args.init_rm_path} on CPU ...", flush=True)
    critic = init_reward_model(args.rm_base_model, args.init_rm_path)
    sanitize_scalar_model_config(critic.config)
    if hasattr(critic, "lm_backbone"):
        if hasattr(critic.lm_backbone, "config"):
            critic.lm_backbone.config.use_cache = False
        if hasattr(critic.lm_backbone, "gradient_checkpointing_enable"):
            critic.lm_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    critic_opt = FP32MasterAdamW(critic, lr=args.critic_lr, weight_decay=0.0, device=torch.device("cpu"))

    # Trainable Actor on GPU
    start_step = 0
    actor_load_path = args.policy_model
    if args.resume:
        ckpts = sorted(ckpt_root.glob("step_*"))
        if ckpts:
            last = ckpts[-1]
            if (last / "trainer_state.json").exists():
                meta = json.loads((last / "trainer_state.json").read_text())
                start_step = int(meta["step"])
                actor_load_path = str(last)
                print(f"[PPO] Resuming from {last} (step={start_step})", flush=True)

    print(f"[PPO] Loading Actor from {actor_load_path} on {device} ...", flush=True)
    actor = AutoModelForCausalLM.from_pretrained(actor_load_path, dtype=torch.bfloat16, trust_remote_code=True)
    actor.config.use_cache = False
    actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    actor.to(device)
    actor.train()
    actor_opt = FP32MasterAdamW(actor, lr=args.actor_lr, weight_decay=0.0, device=torch.device("cpu"))

    for step in range(start_step + 1, args.total_steps + 1):
        step_t0 = time.time()
        set_seed(args.seed + step * 1009)
        start_idx = ((step - 1) * args.prompts_per_step) % len(ordered_prompts)
        batch_prompts = [ordered_prompts[(start_idx + i) % len(ordered_prompts)] for i in range(args.prompts_per_step)]

        # 1. Generate 128 rollouts (1 per prompt)
        records = generate_rollouts_ppo(
            actor,
            policy_tok,
            batch_prompts,
            step=step,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            gen_batch_size=args.gen_batch_size,
            max_seq_len=args.max_seq_len,
            device=device,
        )

        # 2. Score with frozen RM r_0
        score_rollouts_with_rm(rm_model, records, rm_pad_id=rm_pad_id, batch_size=args.score_batch_size, device=device)

        # 3. Precompute old actor logprobs, ref logprobs, and old critic values
        old_lps = precompute_logprobs(actor, records, pad_id=int(policy_tok.pad_token_id), batch_size=args.logprob_batch_size, device=device)

        actor.to("cpu")
        torch.cuda.empty_cache()

        ref_model.to(device)
        ref_lps = precompute_logprobs(ref_model, records, pad_id=int(policy_tok.pad_token_id), batch_size=args.logprob_batch_size, device=device)
        ref_model.to("cpu")
        torch.cuda.empty_cache()

        critic.to(device)
        old_vals = precompute_values(critic, records, pad_id=rm_pad_id, batch_size=args.score_batch_size, device=device)
        critic.to("cpu")
        torch.cuda.empty_cache()

        actor.to(device)

        # 4. Compute token-level GAE advantages & value returns
        advs, rets, ev = compute_gae_advantages_and_returns(records, old_vals, gamma=args.gamma, gae_lambda=args.gae_lambda)

        # 5. PPO Actor + Critic updates
        upd = ppo_actor_and_critic_update(
            actor,
            actor_opt,
            critic,
            critic_opt,
            records,
            old_lps,
            ref_lps,
            old_vals,
            advs,
            rets,
            pad_id=int(policy_tok.pad_token_id),
            mini_batch_size=args.ppo_mini_batch_size,
            actor_micro_bs=args.actor_micro_batch_size,
            critic_micro_bs=args.critic_micro_batch_size,
            kl_coef=args.kl_coef,
            eps_clip=args.eps_clip,
            eps_clip_high=args.eps_clip_high,
            value_clip=args.value_clip,
            vf_coef=args.vf_coef,
            max_grad_norm=args.max_grad_norm,
            device=device,
            seed=args.seed + step * 31,
        )

        rew_vals = [r.reward for r in records]
        mean_r = sum(rew_vals) / len(rew_vals)
        std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rew_vals) / len(rew_vals))
        avg_len = sum(len(r.response_ids) for r in records) / len(records)
        empty_rate = sum(int(r.is_empty) for r in records) / len(records)
        think_leaks = sum(int(r.has_think_tag) for r in records)
        dt = time.time() - step_t0
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

        rec = {
            "event": "ppo_step",
            "mode": "fixed_rm_ppo",
            "step": step,
            "loss": round(upd["loss"], 5),
            "pg_loss": round(upd["pg_loss"], 5),
            "vf_loss": round(upd["vf_loss"], 5),
            "explained_var": round(ev, 4),
            "kl": round(upd["kl"], 5),
            "clip_frac": round(upd["clip_frac"], 4),
            "mean_reward": round(mean_r, 4),
            "std_reward": round(std_r, 4),
            "resp_len": round(avg_len, 1),
            "empty_rate": round(empty_rate, 4),
            "think_leak_count": int(think_leaks),
            "step_seconds": round(dt, 2),
            "peak_vram_gb": peak_gb,
        }
        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        print(
            f"[PPO-fixed_rm] step={step}/{args.total_steps} loss={upd['loss']:.4f} vf={upd['vf_loss']:.4f} ev={ev:.3f} "
            f"kl={upd['kl']:.4f} rew={mean_r:.3f}+/-{std_r:.3f} len={avg_len:.1f} empty={empty_rate*100:.1f}% "
            f"think={think_leaks} ({dt:.1f}s, peak_vram={peak_gb} GiB)",
            flush=True,
        )

        if step % args.save_every == 0 or step == args.total_steps:
            save_dir = ckpt_root / f"step_{step:04d}"
            save_dir.mkdir(parents=True, exist_ok=True)
            actor.save_pretrained(save_dir)
            policy_tok.save_pretrained(save_dir)
            (save_dir / "trainer_state.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
            print(f"[PPO] Saved checkpoint -> {save_dir}", flush=True)

    print("[PPO] Training complete!", flush=True)


if __name__ == "__main__":
    main()
