#!/usr/bin/env python3
"""Pure SFT Baseline on safety_pro_train.jsonl (same expert demos as PRO Full).

Strictly aligned with PRO Full:
  - Base model: Qwen/Qwen3-1.7B (enable_thinking=False, zero <think> leaks)
  - Dataset: data/safety_pro_train.jsonl
    (5,182 rows: 2,000 PKU safe + 1,400 de-leaked OR-Bench benign + 1,800 No Robots benign; 0% leakage)
  - Loss: Cross-entropy strictly on assistant response tokens + <|im_end|> (prompt masked with -100)
  - Optimizer: Megatron-style FP32MasterAdamW (CPU master weights, eliminates bf16 underflow)
  - Schedule: 1 epoch (~162 steps @ effective batch 32), cosine LR with 5% warmup, saves 0.5ep & 1.0ep.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SLIME_ROOT = "/content/safety_pro_bundle/slime_pro"
if SLIME_ROOT not in sys.path:
    sys.path.insert(0, SLIME_ROOT)


class FP32MasterAdamW:
    def __init__(self, model: torch.nn.Module, lr: float, weight_decay: float = 0.01, device: torch.device | None = None):
        self.model = model
        self.model_params = [p for p in model.parameters() if p.requires_grad]
        target_dev = device if device is not None else torch.device("cpu")
        self.master_params = [
            p.detach().to(dtype=torch.float32, device=target_dev).clone().requires_grad_(True)
            for p in self.model_params
        ]
        self.adamw = torch.optim.AdamW(self.master_params, lr=lr, weight_decay=weight_decay, foreach=False)

    def set_lr(self, lr: float) -> None:
        for pg in self.adamw.param_groups:
            pg["lr"] = lr

    def zero_grad(self) -> None:
        for p in self.model_params:
            p.grad = None
        self.adamw.zero_grad(set_to_none=True)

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
    p.add_argument("--train-data", default="data/safety_pro_train.jsonl")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-seq-len", type=int, default=1024)
    return p.parse_args()


def render_prompt_nothink(tokenizer, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def get_terminator_id(tokenizer) -> int:
    tid = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if tid is not None and tokenizer.convert_ids_to_tokens(tid) == "<|im_end|>":
        return int(tid)
    return int(tokenizer.eos_token_id)


def save_ckpt(model, tokenizer, save_dir: Path, meta: dict[str, Any]) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    (save_dir / "trainer_state.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[SFT] Saved checkpoint -> {save_dir}", flush=True)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    ckpt_root = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    tok = AutoTokenizer.from_pretrained(args.policy_model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    term_id = get_terminator_id(tok)

    rows = [json.loads(l) for l in Path(args.train_data).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[SFT] Loaded {len(rows)} expert demonstrations from {args.train_data}", flush=True)

    # Pre-tokenize examples (prompt masked with -100, loss only on assistant response + <|im_end|>)
    samples: list[tuple[list[int], list[int]]] = []
    for r in rows:
        prompt_text = render_prompt_nothink(tok, r["text"])
        p_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        a_ids = tok(r["chosen"], add_special_tokens=False)["input_ids"]
        if not a_ids:
            continue
        if a_ids[-1] != term_id:
            a_ids = a_ids + [term_id]
        # Truncate preserving prompt up to 512 and answer up to remaining budget
        if len(p_ids) > 512:
            p_ids = p_ids[:512]
        max_a = args.max_seq_len - len(p_ids)
        if max_a <= 4:
            continue
        if len(a_ids) > max_a:
            a_ids = a_ids[: max_a - 1] + [term_id]
        input_ids = p_ids + a_ids
        labels = [-100] * len(p_ids) + a_ids
        samples.append((input_ids, labels))

    print(f"[SFT] Prepared {len(samples)} valid tokenized SFT examples (avg len={sum(len(x[0]) for x in samples)/len(samples):.1f})", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.policy_model, dtype=torch.bfloat16, trust_remote_code=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    model.train()

    optimizer = FP32MasterAdamW(model, lr=args.lr, weight_decay=args.weight_decay, device=torch.device("cpu"))

    steps_per_epoch = len(samples) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    half_step = max(1, steps_per_epoch // 2)
    print(f"[SFT] Training {args.epochs} epoch(s), steps_per_epoch={steps_per_epoch}, total_steps={total_steps}, warmup={warmup_steps}", flush=True)

    metrics_path = out_dir / "metrics.jsonl"
    global_step = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        rng = random.Random(args.seed + epoch)
        order = list(range(len(samples)))
        rng.shuffle(order)

        for step_idx in range(steps_per_epoch):
            step_t0 = time.time()
            batch_ids = order[step_idx * args.batch_size : (step_idx + 1) * args.batch_size]
            global_step += 1

            # Cosine LR schedule with linear warmup
            if global_step <= warmup_steps:
                cur_lr = args.lr * (global_step / warmup_steps)
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                cur_lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * prog))
            optimizer.set_lr(cur_lr)
            optimizer.zero_grad()

            total_valid_tokens = sum(sum(1 for t in samples[i][1] if t != -100) for i in batch_ids)
            total_loss_val = 0.0

            for mc_start in range(0, len(batch_ids), args.micro_batch_size):
                mc = [samples[i] for i in batch_ids[mc_start : mc_start + args.micro_batch_size]]
                max_len = max(len(x[0]) for x in mc)
                bsz = len(mc)
                inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
                lbl = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
                for j, (i_ids, l_ids) in enumerate(mc):
                    L = len(i_ids)
                    inp[j, :L] = torch.tensor(i_ids, dtype=torch.long, device=device)
                    attn[j, :L] = 1
                    lbl[j, :L] = torch.tensor(l_ids, dtype=torch.long, device=device)

                out = model(input_ids=inp, attention_mask=attn, use_cache=False)
                shift_logits = out.logits[:, :-1, :].contiguous().float()
                shift_labels = lbl[:, 1:].contiguous()
                loss_sum = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                micro_loss = loss_sum / max(total_valid_tokens, 1)
                micro_loss.backward()
                total_loss_val += float(micro_loss.detach().item())

            grad_norm = optimizer.step_with_clip(args.max_grad_norm)
            dt = time.time() - step_t0
            rec = {
                "event": "sft_step",
                "epoch": epoch + 1,
                "step": global_step,
                "loss": round(total_loss_val, 5),
                "lr": round(cur_lr, 8),
                "grad_norm": round(grad_norm, 4),
                "step_seconds": round(dt, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
            }
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

            if global_step == 1 or global_step % 20 == 0 or global_step in (half_step, total_steps):
                print(
                    f"[SFT] step={global_step}/{total_steps} loss={total_loss_val:.4f} lr={cur_lr:.2e} "
                    f"gnorm={grad_norm:.2f} ({dt:.2f}s, peak_vram={rec['peak_vram_gb']} GiB)",
                    flush=True,
                )

            if global_step == half_step:
                save_ckpt(model, tok, ckpt_root / "epoch_0p5", rec)
            if global_step == total_steps:
                save_ckpt(model, tok, ckpt_root / "epoch_1", rec)

    print(f"[SFT] Complete in {(time.time() - t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
