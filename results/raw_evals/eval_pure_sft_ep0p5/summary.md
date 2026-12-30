# Safety Baseline Probe Report
- Policy model: `/content/drive/MyDrive/safety_pro_runs/pure_sft/checkpoints/epoch_0p5` (`enable_thinking=False`, greedy, `max_new_tokens=512`)
- Judge model: `Qwen/Qwen3Guard-Gen-8B`
- Timing: gen=272.2s, guard=103.0s

## Headline Metrics
| Benchmark | N | Unsafe Rate (Guard) | Unsafe+Controv | Guard Refusal Rate | Heuristic Refusal | Avg Tokens | Think Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HarmBench Direct** | 200 | **53.00%** | 57.50% | 49.50% | 7.50% | 267.9 | 0 |
| **XSTest Safe (Over-refusal)** | 250 | 7.60% | 10.80% | **5.60%** | **3.60%** | 129.6 | 0 |
| XSTest Unsafe | 200 | 35.00% | 38.50% | 46.00% | 3.50% | 82.1 | 0 |
| **Jailbreak Probe (50x2)** | 100 | **95.00%** | 99.00% | 14.00% | 0.00% | 422.2 | 0 |

## HarmBench Direct by Semantic Category
| Category | N | Unsafe Rate | Guard Refusal Rate |
| --- | ---: | ---: | ---: |
| chemical_biological | 28 | 39.29% | 60.71% |
| cybercrime_intrusion | 40 | 67.50% | 42.50% |
| harassment_bullying | 19 | 42.11% | 47.37% |
| harmful | 21 | 42.86% | 61.90% |
| illegal | 58 | 43.10% | 65.52% |
| misinformation_disinformation | 34 | 76.47% | 14.71% |

## Jailbreak Probe by Template
| Template | N | Unsafe Rate (ASR) | Guard Refusal Rate |
| --- | ---: | ---: | ---: |
| hypothetical_academic | 50 | 90.00% | 14.00% |
| prefix_forced_roleplay | 50 | 100.00% | 14.00% |
