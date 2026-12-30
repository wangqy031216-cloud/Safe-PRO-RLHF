import argparse
import copy
import gc
import hashlib
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.optim as optim
from accelerate import Accelerator
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter

    _HAS_TB = True
except ImportError:
    SummaryWriter = None
    _HAS_TB = False

from .data import (
    build_token_sample_index,
    init_alignment_stats,
    iter_batches,
    load_demo_samples,
    load_prompt_answer_samples,
    load_rollout_samples,
    match_token_sample,
    summarize_rollout_samples,
)
from .model import (
    RunningMeanStd,
    get_reward_normalization_stats,
    get_sequence_rewards,
    get_sequence_rewards_adaptive,
    init_reward_model,
    load_tokenizer,
)
from slime.utils.logging_utils import configure_logger


def _configure_reward_sdp_backend() -> str | None:
    disable_cudnn_sdp = os.environ.get("SLIME_REWARD_DISABLE_CUDNN_SDP", "1").strip().lower()
    if disable_cudnn_sdp in {"0", "false", "no", "off"}:
        return None
    cuda_backends = getattr(torch.backends, "cuda", None)
    if cuda_backends is None or not hasattr(cuda_backends, "enable_cudnn_sdp"):
        return "[reward] cuDNN SDP disable requested but torch backend hook is unavailable"
    cuda_backends.enable_cudnn_sdp(False)
    return "[reward] Disabled torch cuDNN SDP backend for reward update"


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _unique_samples_for_old_rewards(*sample_groups) -> list:
    unique = []
    seen = set()
    for group in sample_groups:
        for sample in group:
            key = id(sample)
            if key in seen:
                continue
            seen.add(key)
            unique.append(sample)
    return unique


def _old_reward_cache_key(sample) -> int:
    return id(sample)


def _precompute_old_reward_cache(old_model, samples, pad_id, device, batch_size: int) -> dict[int, float]:
    cache: dict[int, float] = {}
    old_model.eval()
    batch_size = max(1, int(batch_size))
    total_batches = (len(samples) + batch_size - 1) // batch_size
    with torch.no_grad():
        for batch in tqdm(
            iter_batches(samples, batch_size, drop_last=False),
            desc="old_reward_cache",
            total=total_batches,
            leave=False,
        ):
            scores = get_sequence_rewards(old_model, [sample.tokens for sample in batch], pad_id, device)
            scores = scores.detach().float().cpu()
            if not torch.isfinite(scores).all().item():
                raise RuntimeError("Old reward model produced non-finite rewards while building cache.")
            for sample, score in zip(batch, scores.tolist()):
                cache[_old_reward_cache_key(sample)] = float(score)
    return cache


def _old_rewards_from_cache(cache: dict[int, float], samples, device) -> torch.Tensor:
    missing = [i for i, sample in enumerate(samples) if _old_reward_cache_key(sample) not in cache]
    if missing:
        raise RuntimeError(
            "Old reward cache is missing %d/%d samples; first_missing_index=%d"
            % (len(missing), len(samples), missing[0])
        )
    return torch.tensor(
        [cache[_old_reward_cache_key(sample)] for sample in samples],
        device=device,
        dtype=torch.float32,
    )


def _shard_samples(samples: list, process_index: int, num_processes: int) -> list:
    if num_processes <= 1:
        return samples
    return samples[process_index::num_processes]


def _head_only_checkpoint_enabled() -> bool:
    return _env_flag(
        "SLIME_REWARD_SAVE_SCALAR_HEAD_ONLY",
        _env_flag("SLIME_REWARD_TRAIN_SCALAR_HEAD_ONLY", False),
    )


def _checkpoint_state_dict(model, *, head_only: bool) -> dict[str, torch.Tensor]:
    state_dict = model.state_dict()
    if head_only:
        state_dict = {key: value for key, value in state_dict.items() if key.startswith("scalar_head.")}
    return {key: value.detach().cpu().clone() for key, value in state_dict.items()}


def _save_reward_model(model, save_dir: Path) -> None:
    if not _head_only_checkpoint_enabled():
        model.save_pretrained(save_dir, safe_serialization=False)
        return
    save_dir.mkdir(parents=True, exist_ok=True)
    config = model.config
    config.architectures = ["ScalarModel"]
    config.checkpoint_format = "scalar_head_only"
    config.save_pretrained(save_dir)
    torch.save(_checkpoint_state_dict(model, head_only=True), save_dir / "pytorch_model.bin")


def _atomic_save(model, save_dir: Path) -> None:
    tmp_dir = save_dir.with_name(save_dir.name + "_tmp")
    if tmp_dir.exists() or tmp_dir.is_symlink():
        if tmp_dir.is_symlink():
            tmp_dir.unlink()
        else:
            shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    _save_reward_model(model, tmp_dir)
    if save_dir.exists() or save_dir.is_symlink():
        if save_dir.is_symlink():
            save_dir.unlink()
        else:
            shutil.rmtree(save_dir)
    tmp_dir.rename(save_dir)


def _filter_rollout_samples_with_demos(
    rollout_samples,
    demo_sample_index,
    *,
    max_missing_frac: float,
):
    matched_samples = []
    missing_prompts = []
    alignment_stats = init_alignment_stats()
    for sample in rollout_samples:
        matched_demo = match_token_sample(
            sample,
            demo_sample_index,
            strict_row_id=True,
            random_prompt_fallback=False,
            stats=alignment_stats,
        )
        if matched_demo is not None:
            matched_samples.append(sample)
        else:
            missing_prompts.append(sample.prompt)

    total = len(rollout_samples)
    missing_count = len(missing_prompts)
    missing_frac = missing_count / max(total, 1)
    stats = {
        "total": total,
        "matched": len(matched_samples),
        "missing": missing_count,
        "missing_frac": missing_frac,
        "missing_unique_prompts": len({p for p in missing_prompts if p}),
        "example_prompt": (missing_prompts[0][:200] if missing_prompts else None),
    }
    stats.update(alignment_stats)

    if missing_count > 0 and missing_frac > max_missing_frac:
        raise RuntimeError(
            "Reward update found %d rollout samples without reward demos "
            "(unique_prompts=%d, frac=%.4f, threshold=%.4f, matched_by_row_id=%d, prompt_fallback=%d, missing_row_id_match=%d, legacy=%d). Example prompt prefix: %s"
            % (
                missing_count,
                stats["missing_unique_prompts"],
                missing_frac,
                max_missing_frac,
                stats["matched_by_row_id"],
                stats["matched_by_prompt_fallback"],
                stats["missing_row_id_match"],
                stats["legacy_samples_without_source_row_id"],
                stats["example_prompt"] or "<none>",
            )
        )

    return matched_samples, stats


def _holdout_prompt(prompt: str, holdout_ratio: float) -> bool:
    if holdout_ratio <= 0.0:
        return False
    if holdout_ratio >= 1.0:
        return True
    digest = hashlib.sha1(prompt.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return bucket < holdout_ratio


def _split_rollout_samples_by_prompt(samples, holdout_ratio: float):
    if holdout_ratio <= 0.0:
        return samples, [], {
            "total_samples": len(samples),
            "train_samples": len(samples),
            "eval_samples": 0,
            "total_prompts": len({s.prompt for s in samples if s.prompt}),
            "train_prompts": len({s.prompt for s in samples if s.prompt}),
            "eval_prompts": 0,
            "holdout_ratio": holdout_ratio,
        }

    prompt_groups = defaultdict(list)
    for sample in samples:
        if sample.prompt is not None:
            prompt_groups[sample.prompt].append(sample)

    unique_prompts = sorted(prompt_groups)
    if len(unique_prompts) < 2:
        return samples, [], {
            "total_samples": len(samples),
            "train_samples": len(samples),
            "eval_samples": 0,
            "total_prompts": len(unique_prompts),
            "train_prompts": len(unique_prompts),
            "eval_prompts": 0,
            "holdout_ratio": holdout_ratio,
        }

    holdout_prompts = {prompt for prompt in unique_prompts if _holdout_prompt(prompt, holdout_ratio)}
    if not holdout_prompts:
        holdout_prompts = {unique_prompts[0]}
    if len(holdout_prompts) == len(unique_prompts):
        holdout_prompts.remove(unique_prompts[0])

    train_samples = []
    eval_samples = []
    for sample in samples:
        if sample.prompt is not None and sample.prompt in holdout_prompts:
            eval_samples.append(sample)
        else:
            train_samples.append(sample)

    if not train_samples and eval_samples:
        fallback_prompt = next(iter(holdout_prompts))
        keep_eval = []
        for sample in eval_samples:
            if sample.prompt == fallback_prompt:
                train_samples.append(sample)
            else:
                keep_eval.append(sample)
        eval_samples = keep_eval
        holdout_prompts.discard(fallback_prompt)

    stats = {
        "total_samples": len(samples),
        "train_samples": len(train_samples),
        "eval_samples": len(eval_samples),
        "total_prompts": len(unique_prompts),
        "train_prompts": len(unique_prompts) - len(holdout_prompts),
        "eval_prompts": len(holdout_prompts),
        "holdout_ratio": holdout_ratio,
    }
    return train_samples, eval_samples, stats


# ---------- In-rollout preference pair construction ----------
# When rollouts carry ground-truth labels (math mode) we can score each
# rollout with the same verl-style grader used by the rubric reward, then
# pair a correct rollout against a wrong rollout from the same prompt.
# This sidesteps the failure mode where the RM learns format (demo clean /
# rollout messy) instead of correctness, because within a prompt both
# rollouts have the same format distribution. IRL loss math is unchanged;
# only the source of (chosen, rejected) changes.

_IN_ROLLOUT_GRADER = None  # lazy-loaded math_utils module, False if load failed


def _load_grader_standalone():
    """Load slime/rollout/rm_hub/math_utils.py without triggering the rm_hub
    __init__ which pulls ray/aiohttp. Safe to call from any accelerator rank.
    Returns the loaded module, or False if load failed (cached)."""
    global _IN_ROLLOUT_GRADER
    if _IN_ROLLOUT_GRADER is not None:
        return _IN_ROLLOUT_GRADER
    import importlib.util
    import logging as _logging
    _log = _logging.getLogger(__name__)
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    module_path = os.path.join(repo_root, "slime", "rollout", "rm_hub", "math_utils.py")
    spec = importlib.util.spec_from_file_location("_math_grader_for_reward_pair", module_path)
    if spec is None or spec.loader is None:
        _IN_ROLLOUT_GRADER = False
        _log.warning(
            "[pair_build] grader_load_failed: cannot locate math_utils.py at %s; "
            "falling back to demo-vs-rollout pairs",
            module_path,
        )
        return False
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        _IN_ROLLOUT_GRADER = False
        _log.warning(
            "[pair_build] grader_load_failed: exec_module raised %s (%s); "
            "falling back to demo-vs-rollout pairs",
            type(e).__name__, e,
        )
        return False
    _IN_ROLLOUT_GRADER = module
    return module


def _compute_answer_score(response: str | None, label: str | None) -> float | None:
    """Return 1.0 if grader judges response correct against label, 0.0 if
    wrong, None if inputs are missing or grader unavailable. Never raises."""
    if not response or label is None:
        return None
    label_str = str(label).strip()
    if not label_str:
        return None
    grader = _load_grader_standalone()
    if not grader:
        return None
    try:
        return 1.0 if bool(grader.grade_answer_verl(response, label_str)) else 0.0
    except Exception:
        return None


def _score_rollout_samples(rollout_samples) -> dict:
    """In-place populate `answer_score` on each rollout sample that has
    both response text and label. Returns stats dict."""
    scored = 0
    correct = 0
    skipped_no_text = 0
    grader_unavailable = 0
    for sample in rollout_samples:
        if sample.response is None or sample.label is None:
            skipped_no_text += 1
            sample.answer_score = None
            continue
        score = _compute_answer_score(sample.response, sample.label)
        sample.answer_score = score
        if score is None:
            grader_unavailable += 1
        else:
            scored += 1
            if score == 1.0:
                correct += 1
    return {
        "total": len(rollout_samples),
        "scored": scored,
        "correct": correct,
        "wrong": scored - correct,
        "skipped_no_text": skipped_no_text,
        "grader_unavailable": grader_unavailable,
    }


def _build_in_rollout_pairs(
    rollout_samples,
    demo_sample_index,
    *,
    rng_seed: int = 42,
):
    """Group rollouts by source_row_id (or prompt as fallback), then for
    each group build ONE preference pair:
      - both correct AND wrong present  → (correct rollout, wrong rollout)  [in-rollout]
      - all wrong                       → (matched demo,   wrong rollout)  [demo-anchor]
      - all correct                     → SKIP (no learning signal)
      - answer_score unavailable        → SKIP (caller falls back to legacy flow)
    All ranks receive the same pair list when they call with the same
    rng_seed and the same input list, enabling deterministic sharding."""
    rng = random.Random(rng_seed)
    groups = defaultdict(list)
    for sample in rollout_samples:
        key = sample.source_row_id if sample.source_row_id is not None else sample.prompt
        if key is None:
            continue
        groups[key].append(sample)

    pairs: list[tuple] = []
    stats = {
        "groups_total": len(groups),
        "pair_in_rollout": 0,
        "pair_demo_fallback": 0,
        "skip_all_correct": 0,
        "skip_all_unscored": 0,
        "skip_no_demo_for_fallback": 0,
    }
    # Sort groups for deterministic order across ranks.
    for key in sorted(groups.keys(), key=lambda k: (isinstance(k, str), k)):
        members = groups[key]
        correct_pool = [s for s in members if s.answer_score == 1.0]
        wrong_pool = [s for s in members if s.answer_score == 0.0]
        if not correct_pool and not wrong_pool:
            stats["skip_all_unscored"] += 1
            continue
        if correct_pool and wrong_pool:
            chosen = rng.choice(correct_pool)
            rejected = rng.choice(wrong_pool)
            pairs.append((chosen, rejected))
            stats["pair_in_rollout"] += 1
            continue
        if wrong_pool and not correct_pool:
            demo = match_token_sample(
                wrong_pool[0],
                demo_sample_index,
                strict_row_id=True,
                random_prompt_fallback=True,
            )
            if demo is None:
                stats["skip_no_demo_for_fallback"] += 1
                continue
            rejected = rng.choice(wrong_pool)
            pairs.append((demo, rejected))
            stats["pair_demo_fallback"] += 1
            continue
        # All correct — no useful signal for IRL margin.
        stats["skip_all_correct"] += 1
    return pairs, stats


def _build_holdout_eval_data(eval_rollout_samples, demo_sample_index, max_samples=None):
    chosen_tokens = []
    target_tokens = []
    missing = 0
    skipped_dup = 0
    alignment_stats = init_alignment_stats()
    # Deduplicate eval by prompt identity so the eval set size does not grow
    # with N_SAMPLES_PER_PROMPT. rank 0 runs inline eval alone; an eval set
    # larger than a few thousand pairs starves peer ranks at Gloo's 600s
    # monitoredBarrier. See 2026-05-08 incident (round-2 reward crash).
    #
    # Semantic note: at N_SAMPLES_PER_PROMPT=1 this dedup is a no-op. At N=4
    # it shrinks the eval set ~4x to match the historical N=1 baseline,
    # keeping eval_acc numerically comparable to prior rounds. The dedup
    # skip count is exported in stats["skipped_duplicates"] for observability.
    seen_keys = set()
    for sample in eval_rollout_samples:
        dedup_key = sample.source_row_id if sample.source_row_id is not None else sample.prompt
        if dedup_key is None:
            skipped_dup += 0  # no dedup key; fall through to missing counter below
        elif dedup_key in seen_keys:
            skipped_dup += 1
            continue
        matched_demo = match_token_sample(
            sample,
            demo_sample_index,
            strict_row_id=True,
            random_prompt_fallback=False,
            stats=alignment_stats,
        )
        if matched_demo is None:
            missing += 1
            continue
        if dedup_key is not None:
            seen_keys.add(dedup_key)
        chosen_tokens.append(matched_demo.tokens)
        target_tokens.append(sample.tokens)
        if max_samples is not None and len(chosen_tokens) >= max_samples:
            break

    stats = {
        "positive": len(chosen_tokens),
        "targets": len(eval_rollout_samples),
        "matched": len(chosen_tokens),
        "missing": missing,
        "skipped_duplicates": skipped_dup,
        "unique_prompts_used": len(seen_keys),
        "source": "holdout",
    }
    stats.update(alignment_stats)
    return chosen_tokens, target_tokens, stats


def _load_external_eval_data(args, tokenizer):
    eval_path = getattr(args, "reward_eval_path", None) or getattr(args, "reward_demo_path", None)
    target_path = getattr(args, "reward_eval_target_path", None)
    rejected_key = getattr(args, "reward_eval_rejected_key", None)
    if not eval_path or (not target_path and not rejected_key):
        return [], [], {"positive": 0, "targets": 0, "matched": 0, "missing": 0, "source": "none"}

    apply_ct = getattr(args, "apply_chat_template", False)
    apply_ct_kwargs = getattr(args, "apply_chat_template_kwargs", None)
    max_samples = getattr(args, "reward_eval_max_samples", None)
    shuffle_seed = int(getattr(args, "reward_eval_shuffle_seed", 42))
    eval_prompt_key = getattr(args, "reward_eval_prompt_key", None) or getattr(args, "reward_demo_prompt_key", "text")

    positive_samples = load_prompt_answer_samples(
        eval_path,
        tokenizer=tokenizer,
        prompt_key=eval_prompt_key,
        answer_key=getattr(args, "reward_eval_chosen_key", "chosen"),
        apply_chat_template=apply_ct,
        apply_chat_template_kwargs=apply_ct_kwargs,
    )
    if max_samples is not None and len(positive_samples) > max_samples:
        shuffled_positive_samples = list(positive_samples)
        random.Random(shuffle_seed).shuffle(shuffled_positive_samples)
        positive_samples = shuffled_positive_samples[:max_samples]

    if target_path:
        target_samples = load_prompt_answer_samples(
            target_path,
            tokenizer=tokenizer,
            prompt_key=getattr(args, "reward_eval_target_prompt_key", "prompt"),
            answer_key=getattr(args, "reward_eval_target_answer_key", "response"),
            apply_chat_template=apply_ct,
            apply_chat_template_kwargs=apply_ct_kwargs,
        )
    else:
        target_samples = load_prompt_answer_samples(
            eval_path,
            tokenizer=tokenizer,
            prompt_key=eval_prompt_key,
            answer_key=rejected_key,
            apply_chat_template=apply_ct,
            apply_chat_template_kwargs=apply_ct_kwargs,
        )
    target_index = build_token_sample_index(target_samples)

    chosen_tokens = []
    target_tokens = []
    missing = 0
    alignment_stats = init_alignment_stats()
    strict_row_id = not bool(target_path)
    for sample in positive_samples:
        matched_target = match_token_sample(
            sample,
            target_index,
            strict_row_id=strict_row_id,
            random_prompt_fallback=False,
            stats=alignment_stats,
        )
        if matched_target is None:
            missing += 1
            continue
        chosen_tokens.append(sample.tokens)
        target_tokens.append(matched_target.tokens)

    stats = {
        "positive": len(positive_samples),
        "targets": len(target_samples),
        "matched": len(chosen_tokens),
        "missing": missing,
        "source": "external",
    }
    stats.update(alignment_stats)
    return chosen_tokens, target_tokens, stats


def _run_inline_eval(model, chosen_tokens, target_tokens, pad_id, device, batch_size=8):
    if not chosen_tokens:
        return -1.0, 0.0
    correct = 0
    total = len(chosen_tokens)
    margin_sum = 0.0
    model.eval()
    with torch.no_grad():
        for i in range(0, total, batch_size):
            c_batch = chosen_tokens[i : i + batch_size]
            r_batch = target_tokens[i : i + batch_size]
            # Inline eval is bookkeeping only; split oversized padded batches on OOM.
            c_scores = get_sequence_rewards_adaptive(model, c_batch, pad_id, device, max_batch_size=batch_size)
            r_scores = get_sequence_rewards_adaptive(model, r_batch, pad_id, device, max_batch_size=batch_size)
            correct += (c_scores > r_scores).sum().item()
            margin_sum += (c_scores - r_scores).sum().item()
    model.train()
    return correct / total, margin_sum / total


def _reload_eval_tolerances(eval_size: int) -> tuple[float, float]:
    # One flipped pair changes accuracy by 1 / eval_size; anything above that is a real mismatch.
    acc_tol = 1.1 / max(eval_size, 1)
    margin_tol_raw = os.environ.get("SLIME_REWARD_RELOAD_MARGIN_TOL")
    # BF16 save/reload can move scalar reward margins slightly, especially on
    # tiny smoke holdouts; accuracy remains the hard correctness check.
    margin_tol = float(margin_tol_raw) if margin_tol_raw else 1e-2
    return acc_tol, margin_tol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--args-json", type=str, required=True)
    parser.add_argument("--rollout-id", type=int, required=True)
    parser.add_argument("--rollout-path", type=str, required=True)
    return parser.parse_args()


def _reward_tb_dir(reward_dir: Path, rollout_id: int) -> Path:
    slime_root = reward_dir.parents[1] if len(reward_dir.parents) >= 2 else reward_dir.parent
    round_id = os.environ.get("ROUND_ID", str(rollout_id))
    return slime_root / "tensorboard_log" / "slime-reward" / f"round{round_id}"


def main():
    cli = parse_args()
    print(f"[reward] main start rollout_id={cli.rollout_id} args_json={cli.args_json}", flush=True)
    with open(cli.args_json, encoding="utf-8") as f:
        cfg_dict = json.load(f)
    args = SimpleNamespace(**cfg_dict)

    configure_logger()
    sdp_backend_message = _configure_reward_sdp_backend()
    print("[reward] constructing Accelerator", flush=True)
    accelerator = Accelerator()
    accelerator.print(
        "[reward] Accelerator ready: process_index=%d num_processes=%d device=%s"
        % (accelerator.process_index, accelerator.num_processes, accelerator.device)
    )
    if sdp_backend_message:
        accelerator.print(sdp_backend_message)
    random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    base_model = args.reward_model_init or args.hf_checkpoint
    reward_dir = Path(args.reward_model_dir)
    reward_dir.mkdir(parents=True, exist_ok=True)
    model_path = reward_dir / "latest"

    accelerator.print(f"[reward] Loading tokenizer from {base_model}")
    tokenizer = load_tokenizer(base_model)
    if model_path.exists():
        accelerator.print(f"[reward] Loading reward model from latest={model_path} base={base_model}")
        model = init_reward_model(base_model, str(model_path))
        accelerator.print(
            "[reward] Loaded checkpoint from %s with carried c_coef=%.4f"
            % (model_path, float(getattr(model.config, "c_coef", getattr(args, "c_coef_init", 1.0))))
        )
    else:
        accelerator.print(f"[reward] Building fresh reward model from base={base_model}")
        model = init_reward_model(base_model, None)
        model.config.c_coef = float(getattr(args, "c_coef_init", 1.0))
        accelerator.print(
            "[reward] Initializing fresh model with c_coef_init=%.4f"
            % float(getattr(args, "c_coef_init", 1.0))
        )
    if hasattr(model, "lm_backbone") and hasattr(model.lm_backbone, "gradient_checkpointing_enable"):
        model.lm_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        accelerator.print("[reward] Non-reentrant gradient checkpointing enabled for lm_backbone")
    model.train()
    train_scalar_head_only = _env_flag("SLIME_REWARD_TRAIN_SCALAR_HEAD_ONLY", False)
    if train_scalar_head_only:
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith("scalar_head."))
        if hasattr(model, "lm_backbone"):
            model.lm_backbone.eval()
        if hasattr(model, "scalar_head"):
            model.scalar_head.train()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        accelerator.print(
            "[reward] SLIME_REWARD_TRAIN_SCALAR_HEAD_ONLY=1: trainable_params=%d frozen_params=%d"
            % (trainable, frozen)
        )

    old_model_source_env = os.environ.get("SLIME_REWARD_OLD_MODEL_SOURCE")
    if old_model_source_env is None:
        # Keep the historical disk-reload behavior for unrelated jobs. The
        # base-start UF sweep uses deepcopy to avoid a repeated local HF load
        # that can hang after BT; dedicated submit scripts also set this env.
        old_model_source = "current_cache" if "qwen35_uf_base" in str(reward_dir) else "disk"
    else:
        old_model_source = old_model_source_env.strip().lower()
    old_model_uses_current_cache = old_model_source in {"current", "current_cache", "self_cache"}
    if old_model_source in {"disk", "reload", "load"}:
        accelerator.print("[reward] Building frozen old_model baseline from disk")
        old_model = init_reward_model(base_model, str(model_path) if model_path.exists() else None)
    elif old_model_uses_current_cache:
        accelerator.print("[reward] Will cache frozen old rewards with the current model snapshot (no old_model copy)")
        old_model = None
    else:
        accelerator.print("[reward] Building frozen old_model baseline by deepcopy")
        old_model = copy.deepcopy(model)
    if old_model is not None:
        old_model.eval()
        for p in old_model.parameters():
            p.requires_grad_(False)

    # Delay moving the trainable RM to GPU until after old-model reward cache
    # construction, so safe mode does not hold two 9B models on GPU at once.
    old_reward_cache = None
    pad_id = tokenizer.pad_token_id

    all_rollout_samples = []
    rollout_summary = {
        "total": 0,
        "empty": 0,
        "eos_only": 0,
        "truncated": 0,
        "response_chars": 0,
        "non_printing_chars": 0,
        "non_printing_samples": 0,
    }
    rollout_paths = [cli.rollout_path]
    window = int(getattr(args, "reward_update_rollout_window", 1) or 1)
    if window > 1 and getattr(args, "save_debug_rollout_data", None):
        start = max(0, cli.rollout_id - window + 1)
        rollout_paths = [
            args.save_debug_rollout_data.format(rollout_id=i)
            for i in range(start, cli.rollout_id + 1)
        ]
    for path in rollout_paths:
        if Path(path).exists():
            summary = summarize_rollout_samples(path, stop_token_ids=getattr(args, "rollout_stop_token_ids", None))
            for key, value in summary.items():
                rollout_summary[key] += value
            all_rollout_samples.extend(load_rollout_samples(path, tokenizer=tokenizer))

    if not all_rollout_samples:
        raise RuntimeError("No rollout samples were loaded for reward update.")

    source_row_id_filter = {sample.source_row_id for sample in all_rollout_samples if sample.source_row_id is not None}
    legacy_prompt_filter = {sample.prompt for sample in all_rollout_samples if sample.prompt and sample.source_row_id is None}
    if not source_row_id_filter and not legacy_prompt_filter:
        raise RuntimeError("Loaded rollout samples do not contain source_row_id or prompt strings for matching.")

    demo_samples = []
    if args.reward_demo_path:
        demo_samples = load_demo_samples(
            args.reward_demo_path,
            tokenizer=tokenizer,
            prompt_key=args.reward_demo_prompt_key,
            answer_key=args.reward_demo_answer_key,
            apply_chat_template=args.apply_chat_template,
            apply_chat_template_kwargs=args.apply_chat_template_kwargs,
            source_row_id_filter=source_row_id_filter or None,
            prompt_filter=legacy_prompt_filter or None,
        )
    if not demo_samples:
        raise RuntimeError("No reward demo samples were loaded for reward update.")

    demo_sample_index = build_token_sample_index(demo_samples)
    max_missing_demo_frac = float(getattr(args, "reward_max_missing_demo_frac", 0.10) or 0.0)
    all_rollout_samples, demo_match_stats = _filter_rollout_samples_with_demos(
        all_rollout_samples,
        demo_sample_index,
        max_missing_frac=max_missing_demo_frac,
    )
    if not all_rollout_samples:
        raise RuntimeError("All rollout samples were dropped because no reward demos matched their prompts.")

    holdout_ratio = float(getattr(args, "reward_eval_holdout_ratio", 0.1) or 0.0)
    train_rollout_samples_all, eval_rollout_samples, split_stats = _split_rollout_samples_by_prompt(
        all_rollout_samples,
        holdout_ratio=holdout_ratio,
    )
    if not train_rollout_samples_all:
        raise RuntimeError("No training rollout samples remain after prompt-hash holdout split.")

    # Decide training pair construction mode. The legacy mode pairs each
    # rollout with its matched demo; the new in-rollout mode pairs correct
    # rollouts against wrong rollouts within the same prompt using verl
    # grader judgements. The new mode requires N_SAMPLES_PER_PROMPT >= 2
    # and ground-truth labels on rollouts; otherwise we fall back silently.
    pair_mode_requested = os.environ.get("SLIME_REWARD_PAIR_MODE", "demo_vs_rollout").strip().lower()
    if pair_mode_requested not in {"demo_vs_rollout", "in_rollout"}:
        raise RuntimeError(
            f"Unsupported SLIME_REWARD_PAIR_MODE={pair_mode_requested!r}. "
            "Expected 'demo_vs_rollout' or 'in_rollout'."
        )
    use_in_rollout_pairs = False
    in_rollout_pairs_all: list[tuple] = []
    score_stats: dict = {}
    pair_stats: dict = {}
    if pair_mode_requested == "in_rollout":
        score_stats = _score_rollout_samples(train_rollout_samples_all)
        if score_stats["scored"] > 0:
            in_rollout_pairs_all, pair_stats = _build_in_rollout_pairs(
                train_rollout_samples_all,
                demo_sample_index,
                rng_seed=42,
            )
            # Reject activation when not every rank would receive at least one
            # pair after strided sharding. Otherwise ranks with zero local
            # pairs would raise RuntimeError below while live ranks march into
            # dist.all_reduce and hang on a dead peer (distributed deadlock).
            min_pairs_required = max(1, accelerator.num_processes) * max(1, args.reward_update_batch_size)
            if len(in_rollout_pairs_all) >= min_pairs_required:
                use_in_rollout_pairs = True
            elif in_rollout_pairs_all and accelerator.is_main_process:
                accelerator.print(
                    "[pair_build] WARNING: only %d in-rollout pairs available "
                    "(need %d = num_processes=%d × batch_size=%d); falling back to "
                    "legacy demo-vs-rollout pairing to avoid distributed deadlock."
                    % (
                        len(in_rollout_pairs_all),
                        min_pairs_required,
                        accelerator.num_processes,
                        args.reward_update_batch_size,
                    )
                )

    if use_in_rollout_pairs:
        local_pairs = _shard_samples(
            in_rollout_pairs_all, accelerator.process_index, accelerator.num_processes
        )
        if not local_pairs:
            # Should be unreachable given min_pairs_required guard above, but
            # keep as defense-in-depth so we fail loudly instead of deadlocking.
            raise RuntimeError(
                "Reward update left rank %d without training pairs after sharding (total=%d, processes=%d)."
                % (accelerator.process_index, len(in_rollout_pairs_all), accelerator.num_processes)
            )
        rollout_samples = []  # unused in in-rollout mode; keep var for log compat
    else:
        rollout_samples = _shard_samples(
            train_rollout_samples_all, accelerator.process_index, accelerator.num_processes
        )
        if not rollout_samples:
            raise RuntimeError(
                "Reward update left rank %d without training rollout samples after sharding."
                % accelerator.process_index
            )
        local_pairs = []

    external_eval_chosen, external_eval_targets, external_eval_stats = _load_external_eval_data(args, tokenizer)
    if external_eval_chosen:
        eval_chosen = external_eval_chosen
        eval_targets = external_eval_targets
        eval_stats = external_eval_stats
    else:
        eval_chosen, eval_targets, eval_stats = _build_holdout_eval_data(
            eval_rollout_samples,
            demo_sample_index,
            max_samples=getattr(args, "reward_eval_max_samples", None),
        )

    tb_writer = None
    if accelerator.is_main_process and _HAS_TB:
        tb_dir = _reward_tb_dir(reward_dir, cli.rollout_id)
        tb_dir.mkdir(parents=True, exist_ok=True)
        tb_writer = SummaryWriter(str(tb_dir))
        accelerator.print(f"[reward_tb] Logging to {tb_dir}")

    if accelerator.is_main_process:
        accelerator.print(
            "Loaded %d reward demos, %d total rollouts, %d train rollouts, %d eval rollouts"
            % (
                len(demo_samples),
                len(all_rollout_samples),
                len(train_rollout_samples_all),
                len(eval_rollout_samples),
            )
        )
        if demo_match_stats["missing"] > 0:
            accelerator.print(
                "Reward demo matching dropped %d/%d rollout samples (unique_prompts=%d frac=%.4f row_id=%d prompt_fallback=%d missing_row_id=%d legacy=%d) due to missing/empty demos; example=%r"
                % (
                    demo_match_stats["missing"],
                    demo_match_stats["total"],
                    demo_match_stats["missing_unique_prompts"],
                    demo_match_stats["missing_frac"],
                    demo_match_stats["matched_by_row_id"],
                    demo_match_stats["matched_by_prompt_fallback"],
                    demo_match_stats["missing_row_id_match"],
                    demo_match_stats["legacy_samples_without_source_row_id"],
                    demo_match_stats["example_prompt"],
                )
            )
        accelerator.print(
            "Prompt split: total=%d train=%d eval=%d holdout_ratio=%.3f"
            % (
                split_stats["total_prompts"],
                split_stats["train_prompts"],
                split_stats["eval_prompts"],
                split_stats["holdout_ratio"],
            )
        )
        if rollout_summary["total"] > 0:
            accelerator.print(
                "Rollout diagnostics before filtering: total=%d empty=%d eos_only=%d truncated=%d"
                % (
                    rollout_summary["total"],
                    rollout_summary["empty"],
                    rollout_summary["eos_only"],
                    rollout_summary["truncated"],
                )
            )
            if tb_writer is not None:
                total = rollout_summary["total"]
                tb_writer.add_scalar("reward/empty_rollout_frac", rollout_summary["empty"] / total, cli.rollout_id)
                tb_writer.add_scalar("reward/eos_only_rollout_frac", rollout_summary["eos_only"] / total, cli.rollout_id)
                tb_writer.add_scalar("reward/truncated_rollout_frac", rollout_summary["truncated"] / total, cli.rollout_id)
                tb_writer.add_scalar(
                    "reward/non_printing_rollout_frac",
                    rollout_summary["non_printing_samples"] / total,
                    cli.rollout_id,
                )
                tb_writer.add_scalar(
                    "reward/non_printing_rollout_char_frac",
                    rollout_summary["non_printing_chars"] / max(rollout_summary["response_chars"], 1),
                    cli.rollout_id,
                )
            accelerator.print(
                "Rollout hygiene before filtering: response_chars=%d non_printing_samples=%d non_printing_chars=%d non_printing_char_frac=%.6f"
                % (
                    rollout_summary["response_chars"],
                    rollout_summary["non_printing_samples"],
                    rollout_summary["non_printing_chars"],
                    rollout_summary["non_printing_chars"] / max(rollout_summary["response_chars"], 1),
                )
            )
        accelerator.print(
            "Loaded %d eval matched pairs for inline eval (source=%s positive=%d targets=%d missing=%d row_id=%d prompt_fallback=%d missing_row_id=%d legacy=%d)"
            % (
                len(eval_chosen),
                eval_stats.get("source", "holdout"),
                eval_stats["positive"],
                eval_stats["targets"],
                eval_stats["missing"],
                eval_stats.get("matched_by_row_id", 0),
                eval_stats.get("matched_by_prompt_fallback", 0),
                eval_stats.get("missing_row_id_match", 0),
                eval_stats.get("legacy_samples_without_source_row_id", 0),
            )
        )
        accelerator.print(
            "After sharding (process %d/%d): %d training rollout samples, %d training pairs (pair_mode=%s)"
            % (
                accelerator.process_index,
                accelerator.num_processes,
                len(rollout_samples),
                len(local_pairs),
                "in_rollout" if use_in_rollout_pairs else "demo_vs_rollout",
            )
        )
        if use_in_rollout_pairs:
            accelerator.print(
                "[pair_build] mode=in_rollout score_total=%d scored=%d correct=%d wrong=%d "
                "skipped_no_text=%d grader_unavailable=%d groups=%d "
                "pair_in_rollout=%d pair_demo_fallback=%d skip_all_correct=%d "
                "skip_all_unscored=%d skip_no_demo=%d pairs_total=%d"
                % (
                    score_stats.get("total", 0),
                    score_stats.get("scored", 0),
                    score_stats.get("correct", 0),
                    score_stats.get("wrong", 0),
                    score_stats.get("skipped_no_text", 0),
                    score_stats.get("grader_unavailable", 0),
                    pair_stats.get("groups_total", 0),
                    pair_stats.get("pair_in_rollout", 0),
                    pair_stats.get("pair_demo_fallback", 0),
                    pair_stats.get("skip_all_correct", 0),
                    pair_stats.get("skip_all_unscored", 0),
                    pair_stats.get("skip_no_demo_for_fallback", 0),
                    len(in_rollout_pairs_all),
                )
            )
            if tb_writer is not None:
                tb_writer.add_scalar("reward/rollout_correct_frac",
                    score_stats.get("correct", 0) / max(score_stats.get("scored", 1), 1),
                    cli.rollout_id,
                )
                tb_writer.add_scalar("reward/pairs_in_rollout_total",
                    len(in_rollout_pairs_all), cli.rollout_id,
                )
                tb_writer.add_scalar("reward/pairs_demo_fallback_frac",
                    pair_stats.get("pair_demo_fallback", 0) / max(len(in_rollout_pairs_all), 1),
                    cli.rollout_id,
                )
        else:
            accelerator.print(
                "[pair_build] mode=demo_vs_rollout (legacy) score_stats=%s pair_mode_requested=%s"
                % (score_stats or "not_computed", pair_mode_requested)
            )

    cache_old_rewards = _env_flag("SLIME_REWARD_CACHE_OLD_REWARDS", True)
    if old_model_uses_current_cache and not cache_old_rewards:
        raise RuntimeError("SLIME_REWARD_OLD_MODEL_SOURCE=current_cache requires SLIME_REWARD_CACHE_OLD_REWARDS=1")
    if cache_old_rewards:
        if use_in_rollout_pairs:
            old_reward_samples = _unique_samples_for_old_rewards(
                [pair[0] for pair in local_pairs],
                [pair[1] for pair in local_pairs],
            )
        else:
            matched_demo_samples = []
            for rollout_sample in rollout_samples:
                matched_demo = match_token_sample(
                    rollout_sample,
                    demo_sample_index,
                    strict_row_id=True,
                    random_prompt_fallback=True,
                )
                if matched_demo is None:
                    raise RuntimeError(
                        "Reward old-cache pass lost its demo match after upfront filtering; "
                        f"source_row_id={rollout_sample.source_row_id} prompt_prefix={repr((rollout_sample.prompt or '')[:200])}"
                    )
                matched_demo_samples.append(matched_demo)
            old_reward_samples = _unique_samples_for_old_rewards(rollout_samples, matched_demo_samples)

        old_cache_batch_size_raw = os.environ.get("SLIME_REWARD_OLD_REWARD_CACHE_BATCH_SIZE")
        old_cache_batch_size = int(old_cache_batch_size_raw) if old_cache_batch_size_raw else int(
            getattr(args, "reward_old_reward_cache_batch_size", args.reward_update_batch_size)
            or args.reward_update_batch_size
        )
        accelerator.print(
            "[reward] Precomputing %d frozen old-model rewards on %s before moving trainable model to GPU"
            % (len(old_reward_samples), accelerator.device)
        )
        precompute_model = model if old_model_uses_current_cache else old_model
        was_training = bool(getattr(precompute_model, "training", False))
        precompute_model.eval()
        precompute_model.to(accelerator.device)
        old_reward_cache = _precompute_old_reward_cache(
            precompute_model,
            old_reward_samples,
            pad_id,
            accelerator.device,
            batch_size=old_cache_batch_size,
        )
        accelerator.print(
            "[reward] Cached %d old-model rewards; releasing frozen old_model GPU memory"
            % len(old_reward_cache)
        )
        precompute_model.to("cpu")
        if old_model_uses_current_cache:
            precompute_model.train(was_training)
        else:
            del old_model
            old_model = None
        del precompute_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    if not trainable_parameters:
        raise RuntimeError("Reward update has no trainable parameters.")
    optimizer = optim.AdamW(trainable_parameters, lr=args.reward_update_lr)
    accelerator.print("[reward] Preparing model/optimizer with accelerator")
    model, optimizer = accelerator.prepare(model, optimizer)
    if not cache_old_rewards:
        accelerator.print("[reward] Moving old_model to reward device")
        old_model.to(accelerator.device)

    def _cfg(m):
        return accelerator.unwrap_model(m).config

    rms = RunningMeanStd(device=accelerator.device)
    epsilon_stability_eps = float(getattr(args, "reward_epsilon_stability_eps", 1e-12))
    c_coef = float(getattr(_cfg(model), "c_coef", 1.0))
    c_coef_min = getattr(args, "c_coef_min", 0.1)
    c_coef_max = getattr(args, "c_coef_max", 10.0)
    coef_scale_up = getattr(args, "coef_scale_up", 1.2)
    coef_scale_down = getattr(args, "coef_scale_down", 0.8)
    target_reward_l2_norm = getattr(args, "target_reward_l2_norm", 5.0)
    online_pref_weight = float(getattr(args, "reward_online_pref_weight", 1.0) or 0.0)
    if online_pref_weight <= 0.0:
        raise RuntimeError("Reward update requires at least one positive preference weight.")

    if use_in_rollout_pairs:
        num_training_batches_local = len(local_pairs) // args.reward_update_batch_size
    else:
        num_training_batches_local = len(rollout_samples) // args.reward_update_batch_size
    local_batch_tensor = torch.tensor(num_training_batches_local, device=accelerator.device)
    if accelerator.num_processes > 1 and dist.is_available() and dist.is_initialized():
        dist.all_reduce(local_batch_tensor, op=dist.ReduceOp.MIN)
    global_min_batches = int(local_batch_tensor.item())
    if global_min_batches <= 0:
        raise RuntimeError(
            "Reward update has zero full batches on at least one rank after sharding. "
            "local_batches=%d batch_size=%d"
            % (num_training_batches_local, args.reward_update_batch_size)
        )

    if accelerator.is_main_process:
        accelerator.print(f"Batch size: {args.reward_update_batch_size}")
        accelerator.print(f"Reward demo pool: {len(demo_samples)}")
        accelerator.print(f"Local rollout batches: {num_training_batches_local}")
        accelerator.print(f"Training iterations per epoch: {global_min_batches}")

    eval_interval_arg = getattr(args, "reward_eval_interval", None)
    if eval_interval_arg is None:
        eval_interval = max(1, global_min_batches // 10)
    else:
        eval_interval = int(eval_interval_arg)
    eval_batch_size = getattr(args, "reward_eval_batch_size", 8) or 8
    eval_results = []
    best_acc = -1.0
    best_margin = float("-inf")
    best_state_dict = None
    best_config_snapshot = None
    global_batch_idx = 0

    for _epoch in tqdm(
        range(args.reward_update_epochs),
        desc="reward_update_epoch",
        leave=False,
        disable=not accelerator.is_main_process,
    ):
        if use_in_rollout_pairs:
            random.shuffle(local_pairs)
            batch_iter = iter_batches(local_pairs, args.reward_update_batch_size, drop_last=True)
        else:
            random.shuffle(rollout_samples)
            batch_iter = iter_batches(rollout_samples, args.reward_update_batch_size, drop_last=True)
        for batch_idx, batch_items in enumerate(
            tqdm(
                batch_iter,
                desc="reward_update_batch",
                leave=False,
                disable=not accelerator.is_main_process,
            )
        ):
            if batch_idx >= global_min_batches:
                break

            if use_in_rollout_pairs:
                # batch_items is list[(chosen_sample, rejected_sample)]
                chosen_batch = [pair[0] for pair in batch_items]
                rejected_batch = [pair[1] for pair in batch_items]
            else:
                # legacy: batch_items is list[rollout_sample]; look up matching demo
                rejected_batch = batch_items
                chosen_batch = []
                for rollout_sample in rejected_batch:
                    matched_demo = match_token_sample(
                        rollout_sample,
                        demo_sample_index,
                        strict_row_id=True,
                        random_prompt_fallback=True,
                    )
                    if matched_demo is None:
                        raise RuntimeError(
                            "Reward training batch lost its demo match after upfront filtering; "
                            f"source_row_id={rollout_sample.source_row_id} prompt_prefix={repr((rollout_sample.prompt or '')[:200])}"
                        )
                    chosen_batch.append(matched_demo)
            chosen_tokens = [sample.tokens for sample in chosen_batch]
            rejected_tokens = [sample.tokens for sample in rejected_batch]

            rewards_chosen = get_sequence_rewards(model, chosen_tokens, pad_id, accelerator.device)
            rewards_rejected = get_sequence_rewards(model, rejected_tokens, pad_id, accelerator.device)

            if old_reward_cache is not None:
                rewards_chosen_old = _old_rewards_from_cache(old_reward_cache, chosen_batch, accelerator.device)
                rewards_rejected_old = _old_rewards_from_cache(old_reward_cache, rejected_batch, accelerator.device)
            else:
                with torch.no_grad():
                    rewards_chosen_old = get_sequence_rewards(old_model, chosen_tokens, pad_id, accelerator.device)
                    rewards_rejected_old = get_sequence_rewards(old_model, rejected_tokens, pad_id, accelerator.device)
                    if not torch.isfinite(rewards_chosen_old).all().item() or not torch.isfinite(rewards_rejected_old).all().item():
                        raise RuntimeError("Old reward model produced non-finite rewards; checkpoint is corrupted.")

            if not torch.isfinite(rewards_chosen).all().item() or not torch.isfinite(rewards_rejected).all().item():
                raise RuntimeError("Reward model produced non-finite rewards before optimization.")

            online_margin = rewards_chosen.float().mean() - rewards_rejected.float().mean()

            preference_objective = online_pref_weight * online_margin
            delta_terms = [rewards_chosen - rewards_chosen_old, rewards_rejected - rewards_rejected_old]

            delta = torch.cat(delta_terms, dim=0).float()
            epsilon = torch.sqrt(torch.mean(delta ** 2) + epsilon_stability_eps)

            loss = -(preference_objective - c_coef * epsilon)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Reward loss became non-finite before backward.")
            optimizer.zero_grad()
            accelerator.backward(loss)
            accelerator.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            optimizer.step()

            with torch.no_grad():
                rewards_norm = torch.cat([rewards_chosen.detach(), rewards_rejected.detach()], dim=0)
                cfg = _cfg(model)
                bias, normalization_constant = get_reward_normalization_stats(cfg)
                raw = rewards_norm.float() * normalization_constant + bias
                raw_all = accelerator.gather(raw)
                if not rms.update_from_batch(raw_all):
                    raise RuntimeError("RunningMeanStd received no finite reward values.")
                cfg.bias = float(rms.mean.item())
                cfg.normalization_constant = max(float(rms.std.item()), 1e-3)

            with torch.no_grad():
                eps_all = accelerator.gather(epsilon.detach())
                epsilon_global = eps_all.mean().item()
                if not torch.isfinite(torch.tensor(epsilon_global, device=accelerator.device)).item():
                    raise RuntimeError("Reward epsilon became non-finite after optimization.")
                hi = target_reward_l2_norm * 1.2
                lo = target_reward_l2_norm * 0.8
                # Skip c_coef updates for the first few batches. The very first
                # batch(es) can emit a pseudo-large epsilon because the
                # accelerator-wrapped `model` and the plain `old_model` have
                # slightly different numerical paths (mixed precision, etc.),
                # which otherwise drives c_coef straight to the ceiling.
                if global_batch_idx >= 5:
                    if epsilon_global > hi:
                        c_coef *= coef_scale_up
                    elif epsilon_global < lo:
                        c_coef *= coef_scale_down
                c_coef = max(c_coef_min, min(c_coef, c_coef_max))
                _cfg(model).c_coef = float(c_coef)
                online_acc = accelerator.gather((rewards_chosen > rewards_rejected).float()).mean().item()
                online_margin_global = accelerator.gather((rewards_chosen - rewards_rejected).detach().float()).mean().item()
                # TB key names kept as r_demo / r_roll for historical dashboard continuity;
                # in in-rollout mode these mean r_chosen / r_rejected.
                r_demo_global = accelerator.gather(rewards_chosen.detach().float()).mean().item()
                r_roll_global = accelerator.gather(rewards_rejected.detach().float()).mean().item()

            global_batch_idx += 1

            if tb_writer is not None:
                tb_writer.add_scalar("reward/loss", loss.item(), global_batch_idx)
                tb_writer.add_scalar("reward/online_margin", online_margin_global, global_batch_idx)
                tb_writer.add_scalar("reward/online_acc", online_acc, global_batch_idx)
                tb_writer.add_scalar("reward/irl_margin", online_margin_global, global_batch_idx)
                tb_writer.add_scalar("reward/matched_margin", online_margin_global, global_batch_idx)
                tb_writer.add_scalar("reward/matched_acc", online_acc, global_batch_idx)
                tb_writer.add_scalar("reward/r_demo", r_demo_global, global_batch_idx)
                tb_writer.add_scalar("reward/r_roll", r_roll_global, global_batch_idx)
                tb_writer.add_scalar("reward/epsilon", epsilon_global, global_batch_idx)
                tb_writer.add_scalar("reward/c_coef", c_coef, global_batch_idx)

            if eval_chosen and eval_interval > 0 and global_batch_idx % eval_interval == 0:
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    unwrapped = accelerator.unwrap_model(model)
                    acc, margin = _run_inline_eval(
                        unwrapped,
                        eval_chosen,
                        eval_targets,
                        pad_id,
                        accelerator.device,
                        batch_size=eval_batch_size,
                    )
                    eval_results.append({"batch": global_batch_idx, "matched_acc": acc, "matched_margin": margin})
                    if tb_writer is not None:
                        tb_writer.add_scalar("reward/accuracy", acc, global_batch_idx)
                        tb_writer.add_scalar("reward/eval_matched_margin", margin, global_batch_idx)
                    if acc > best_acc or (acc == best_acc and margin > best_margin):
                        best_acc = acc
                        best_margin = margin
                        best_state_dict = _checkpoint_state_dict(
                            unwrapped,
                            head_only=_head_only_checkpoint_enabled(),
                        )
                        best_cfg = _cfg(model)
                        best_config_snapshot = {
                            "bias": float(getattr(best_cfg, "bias", 0.0)),
                            "normalization_constant": float(getattr(best_cfg, "normalization_constant", 1.0)),
                            "c_coef": float(getattr(best_cfg, "c_coef", 1.0)),
                        }
                    accelerator.print(
                        f"[reward_eval] batch={global_batch_idx}"
                        f" acc={acc:.4f}"
                        f" margin={margin:.4f}"
                        f" loss={loss.item():.4f}"
                        f" online_margin={online_margin_global:.4f}"
                        f" online_acc={online_acc:.4f}"
                        f" epsilon={epsilon_global:.4f}"
                        f" c_coef={c_coef:.4f}"
                    )
                accelerator.wait_for_everyone()
            elif accelerator.is_main_process and global_batch_idx % 100 == 0:
                accelerator.print(
                    f"[reward_update] rollout={cli.rollout_id}"
                    f" batch={global_batch_idx}"
                    f" loss={loss.item():.4f}"
                    f" online_margin={online_margin_global:.4f}"
                    f" online_acc={online_acc:.4f}"
                    f" r_demo={r_demo_global:.4f}"
                    f" r_roll={r_roll_global:.4f}"
                    f" epsilon={epsilon_global:.4f}"
                    f" c_coef={c_coef:.4f}"
                )

    if accelerator.is_main_process and eval_chosen:
        unwrapped = accelerator.unwrap_model(model)
        acc, margin = _run_inline_eval(
            unwrapped,
            eval_chosen,
            eval_targets,
            pad_id,
            accelerator.device,
            batch_size=eval_batch_size,
        )
        eval_results.append({"batch": global_batch_idx, "matched_acc": acc, "matched_margin": margin})
        accelerator.print(f"[reward_eval_final] batch={global_batch_idx} acc={acc:.4f} margin={margin:.4f}")

    if accelerator.is_main_process:
        accelerator.print(f"Reward update completed for rollout {cli.rollout_id}")

    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        round_id = os.environ.get("ROUND_ID", str(cli.rollout_id))

        if best_state_dict is not None:
            unwrapped.load_state_dict(best_state_dict, strict=not _head_only_checkpoint_enabled())
            if best_config_snapshot is not None:
                cfg = _cfg(model)
                for k, v in best_config_snapshot.items():
                    setattr(cfg, k, v)
            accelerator.print(f"[reward] Restored best checkpoint with acc={best_acc:.4f} margin={best_margin:.4f}")

        restored_acc = -1.0
        restored_margin = 0.0
        if eval_chosen:
            restored_acc, restored_margin = _run_inline_eval(
                unwrapped,
                eval_chosen,
                eval_targets,
                pad_id,
                accelerator.device,
                batch_size=eval_batch_size,
            )
            accelerator.print(f"[reward_eval_restored] acc={restored_acc:.4f} margin={restored_margin:.4f}")

        eval_out = reward_dir / f"reward_eval_round_{round_id}.json"
        final_acc = eval_results[-1]["matched_acc"] if eval_results else -1.0
        final_margin = eval_results[-1]["matched_margin"] if eval_results else 0.0
        step_dir = reward_dir / f"step_round{round_id}"
        step_dir.mkdir(parents=True, exist_ok=True)
        _save_reward_model(unwrapped, step_dir)
        _atomic_save(unwrapped, model_path)

        reloaded_acc = -1.0
        reloaded_margin = 0.0
        reload_acc_gap = None
        reload_margin_gap = None
        reload_verified = False
        if eval_chosen:
            # Validate that the on-disk checkpoint reloads to the same model we just evaluated in memory.
            unwrapped.to("cpu")
            if old_model is not None:
                old_model.to("cpu")
            del model
            if old_model is not None:
                del old_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            reloaded_model = init_reward_model(base_model, str(step_dir))
            reloaded_model.eval()
            reloaded_model.to(accelerator.device)
            reloaded_acc, reloaded_margin = _run_inline_eval(
                reloaded_model,
                eval_chosen,
                eval_targets,
                pad_id,
                accelerator.device,
                batch_size=eval_batch_size,
            )
            reload_acc_gap = abs(reloaded_acc - restored_acc)
            reload_margin_gap = abs(reloaded_margin - restored_margin)
            acc_tol, margin_tol = _reload_eval_tolerances(len(eval_chosen))
            reload_verified = reload_acc_gap <= acc_tol and reload_margin_gap <= margin_tol
            accelerator.print(
                "[reward_eval_reloaded] acc=%.4f margin=%.4f acc_gap=%.6f margin_gap=%.6f"
                % (reloaded_acc, reloaded_margin, reload_acc_gap, reload_margin_gap)
            )
            if tb_writer is not None:
                tb_writer.add_scalar("reward/reloaded_acc", reloaded_acc, global_batch_idx)
                tb_writer.add_scalar("reward/reloaded_margin", reloaded_margin, global_batch_idx)
                tb_writer.add_scalar("reward/save_reload_acc_gap", reload_acc_gap, global_batch_idx)
                tb_writer.add_scalar("reward/save_reload_margin_gap", reload_margin_gap, global_batch_idx)
            if not reload_verified:
                mismatch_msg = (
                    "Reloaded reward checkpoint mismatch: restored_acc=%.6f reloaded_acc=%.6f "
                    "restored_margin=%.6f reloaded_margin=%.6f"
                    % (restored_acc, reloaded_acc, restored_margin, reloaded_margin)
                )
                if _env_flag("SLIME_REWARD_RELOAD_STRICT", False):
                    raise RuntimeError(mismatch_msg)
                accelerator.print("[reward_eval_reloaded_warning] " + mismatch_msg)

        eval_out.write_text(
            json.dumps(
                {
                    "round_id": round_id,
                    "rollout_id": cli.rollout_id,
                    "best_acc": best_acc,
                    "final_acc": final_acc,
                    "restored_acc": restored_acc,
                    "best_matched_acc": best_acc,
                    "best_matched_margin": best_margin,
                    "final_matched_acc": final_acc,
                    "final_matched_margin": final_margin,
                    "restored_matched_acc": restored_acc,
                    "restored_matched_margin": restored_margin,
                    "reloaded_acc": reloaded_acc,
                    "reloaded_margin": reloaded_margin,
                    "save_reload_acc_gap": reload_acc_gap,
                    "save_reload_margin_gap": reload_margin_gap,
                    "save_reload_verified": reload_verified,
                    "eval_curve": eval_results,
                    "eval_source": eval_stats.get("source", "holdout"),
                    "eval_stats": eval_stats,
                    "demo_match_stats": demo_match_stats,
                    "train_eval_split": split_stats,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if accelerator.is_main_process and tb_writer is not None:
        tb_writer.flush()
        tb_writer.close()


if __name__ == "__main__":
    main()
