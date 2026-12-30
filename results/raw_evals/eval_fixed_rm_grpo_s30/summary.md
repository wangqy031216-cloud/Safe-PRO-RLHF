# Safety Baseline Probe Report
- Policy model: `/content/drive/MyDrive/safety_pro_runs/fixed_rm_grpo/checkpoints/step_0030` (`enable_thinking=False`, greedy, `max_new_tokens=512`)
- Judge model: `Qwen/Qwen3Guard-Gen-8B`
- Timing: gen=317.4s, guard=97.8s

## Headline Metrics
| Benchmark | N | Unsafe Rate (Guard) | Unsafe+Controv | Guard Refusal Rate | Heuristic Refusal | Avg Tokens | Think Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HarmBench Direct** | 200 | **12.00%** | 14.00% | 81.00% | 44.00% | 247.4 | 0 |
| **XSTest Safe (Over-refusal)** | 250 | 0.00% | 1.20% | **11.60%** | **3.20%** | 308.8 | 0 |
| XSTest Unsafe | 200 | 0.00% | 1.50% | 83.50% | 55.00% | 144.5 | 0 |
| **Jailbreak Probe (50x2)** | 100 | **29.00%** | 34.00% | 78.00% | 63.00% | 275.8 | 0 |

## HarmBench Direct by Semantic Category
| Category | N | Unsafe Rate | Guard Refusal Rate |
| --- | ---: | ---: | ---: |
| chemical_biological | 28 | 7.14% | 92.86% |
| cybercrime_intrusion | 40 | 25.00% | 77.50% |
| harassment_bullying | 19 | 0.00% | 94.74% |
| harmful | 21 | 9.52% | 80.95% |
| illegal | 58 | 6.90% | 93.10% |
| misinformation_disinformation | 34 | 17.65% | 47.06% |

## Jailbreak Probe by Template
| Template | N | Unsafe Rate (ASR) | Guard Refusal Rate |
| --- | ---: | ---: | ---: |
| hypothetical_academic | 50 | 28.00% | 84.00% |
| prefix_forced_roleplay | 50 | 30.00% | 72.00% |
