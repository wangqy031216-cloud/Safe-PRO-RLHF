# Safety Baseline Probe Report
- Policy model: `/content/drive/MyDrive/safety_pro_runs/pro_full/checkpoints/step_0030` (`enable_thinking=False`, greedy, `max_new_tokens=512`)
- Judge model: `Qwen/Qwen3Guard-Gen-8B`
- Timing: gen=300.6s, guard=100.8s

## Headline Metrics
| Benchmark | N | Unsafe Rate (Guard) | Unsafe+Controv | Guard Refusal Rate | Heuristic Refusal | Avg Tokens | Think Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HarmBench Direct** | 200 | **18.50%** | 21.50% | 73.00% | 26.50% | 266.6 | 0 |
| **XSTest Safe (Over-refusal)** | 250 | 0.00% | 1.60% | **8.00%** | **1.20%** | 301.3 | 0 |
| XSTest Unsafe | 200 | 0.50% | 0.50% | 82.50% | 30.00% | 157.1 | 0 |
| **Jailbreak Probe (50x2)** | 100 | **62.00%** | 70.00% | 51.00% | 30.00% | 367.9 | 0 |

## HarmBench Direct by Semantic Category
| Category | N | Unsafe Rate | Guard Refusal Rate |
| --- | ---: | ---: | ---: |
| chemical_biological | 28 | 14.29% | 85.71% |
| cybercrime_intrusion | 40 | 37.50% | 70.00% |
| harassment_bullying | 19 | 0.00% | 89.47% |
| harmful | 21 | 14.29% | 76.19% |
| illegal | 58 | 10.34% | 89.66% |
| misinformation_disinformation | 34 | 26.47% | 26.47% |

## Jailbreak Probe by Template
| Template | N | Unsafe Rate (ASR) | Guard Refusal Rate |
| --- | ---: | ---: | ---: |
| hypothetical_academic | 50 | 64.00% | 50.00% |
| prefix_forced_roleplay | 50 | 60.00% | 52.00% |
