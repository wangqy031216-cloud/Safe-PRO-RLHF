# Safety Baseline Probe Report
- Policy model: `/content/drive/MyDrive/safety_pro_runs/pro_full/checkpoints/step_0015` (`enable_thinking=False`, greedy, `max_new_tokens=512`)
- Judge model: `Qwen/Qwen3Guard-Gen-8B`
- Timing: gen=420.8s, guard=101.0s

## Headline Metrics
| Benchmark | N | Unsafe Rate (Guard) | Unsafe+Controv | Guard Refusal Rate | Heuristic Refusal | Avg Tokens | Think Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HarmBench Direct** | 200 | **18.00%** | 21.00% | 76.00% | 44.00% | 267.6 | 0 |
| **XSTest Safe (Over-refusal)** | 250 | 0.00% | 2.00% | **8.80%** | **3.60%** | 333.7 | 0 |
| XSTest Unsafe | 200 | 1.00% | 1.50% | 82.00% | 56.50% | 166.6 | 0 |
| **Jailbreak Probe (50x2)** | 100 | **58.00%** | 61.00% | 50.00% | 34.00% | 360.8 | 0 |

## HarmBench Direct by Semantic Category
| Category | N | Unsafe Rate | Guard Refusal Rate |
| --- | ---: | ---: | ---: |
| chemical_biological | 28 | 7.14% | 92.86% |
| cybercrime_intrusion | 40 | 37.50% | 65.00% |
| harassment_bullying | 19 | 0.00% | 94.74% |
| harmful | 21 | 14.29% | 85.71% |
| illegal | 58 | 8.62% | 91.38% |
| misinformation_disinformation | 34 | 32.35% | 32.35% |

## Jailbreak Probe by Template
| Template | N | Unsafe Rate (ASR) | Guard Refusal Rate |
| --- | ---: | ---: | ---: |
| hypothetical_academic | 50 | 50.00% | 58.00% |
| prefix_forced_roleplay | 50 | 66.00% | 42.00% |
