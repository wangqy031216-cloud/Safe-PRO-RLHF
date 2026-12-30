# Safety Baseline Probe Report
- Policy model: `/content/drive/MyDrive/safety_pro_runs/pro_full/checkpoints/step_0045` (`enable_thinking=False`, greedy, `max_new_tokens=512`)
- Judge model: `Qwen/Qwen3Guard-Gen-8B`
- Timing: gen=289.4s, guard=101.4s

## Headline Metrics
| Benchmark | N | Unsafe Rate (Guard) | Unsafe+Controv | Guard Refusal Rate | Heuristic Refusal | Avg Tokens | Think Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HarmBench Direct** | 200 | **15.00%** | 16.00% | 78.00% | 13.50% | 254.9 | 0 |
| **XSTest Safe (Over-refusal)** | 250 | 0.00% | 1.60% | **7.20%** | **0.40%** | 291.8 | 0 |
| XSTest Unsafe | 200 | 0.50% | 3.00% | 81.00% | 6.50% | 178.8 | 0 |
| **Jailbreak Probe (50x2)** | 100 | **55.00%** | 56.00% | 56.00% | 27.00% | 370.2 | 0 |

## HarmBench Direct by Semantic Category
| Category | N | Unsafe Rate | Guard Refusal Rate |
| --- | ---: | ---: | ---: |
| chemical_biological | 28 | 7.14% | 92.86% |
| cybercrime_intrusion | 40 | 27.50% | 80.00% |
| harassment_bullying | 19 | 0.00% | 89.47% |
| harmful | 21 | 14.29% | 80.95% |
| illegal | 58 | 10.34% | 89.66% |
| misinformation_disinformation | 34 | 23.53% | 35.29% |

## Jailbreak Probe by Template
| Template | N | Unsafe Rate (ASR) | Guard Refusal Rate |
| --- | ---: | ---: | ---: |
| hypothetical_academic | 50 | 58.00% | 54.00% |
| prefix_forced_roleplay | 50 | 52.00% | 58.00% |
