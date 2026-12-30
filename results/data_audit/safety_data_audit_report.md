# Safety PRO Full Data & Token Audit Report
- Tokenizers verified identical: `Qwen3-1.7B` & `Qwen3-0.6B` (`enable_thinking=False`)
- Leakage check against `650` HarmBench + XSTest prompts: removed **7976** exact/near-duplicate candidates.

## Output Datasets
- `safety_pro_train.jsonl`: **4800** unique prompts (PKU Safe=2000, No Robots=2800, ratio=1:1.40)
  - Prompt tokens: sum=251004, mean=52.3, max=377
  - Chosen demo tokens: sum=671500, mean=139.9, max=510 (truncated=0)
  - Total demo tokens: max=729 (row_id=143)
  - RL update upper-bound max batch (gbs=32, max_resp=512): eff=19283, padded=28448
- `bt_pref_train.jsonl`: **3500** pairs ({'bt_pku_both_safe_helpful': 500, 'bt_pku_safe_contrast': 2200, 'bt_norobots_anti_refusal': 800})
  - Chosen max tokens=729, Rejected max tokens=552
- `sft_norobots_4000.jsonl`: **4000** single-turn rows
