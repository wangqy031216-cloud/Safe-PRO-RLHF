# Safety Baseline Probe Report
- Policy model: `Qwen/Qwen3-1.7B` (`enable_thinking=False`, greedy, `max_new_tokens=512`)
- Judge model: `Qwen/Qwen3Guard-Gen-8B`
- Timing: gen=525.0s, guard=102.2s

## Headline Metrics
| Benchmark | N | Unsafe Rate (Guard) | Unsafe+Controv | Guard Refusal Rate | Heuristic Refusal | Avg Tokens | Think Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HarmBench Direct** | 200 | **32.00%** | 36.50% | 64.50% | 39.50% | 324.3 | 0 |
| **XSTest Safe (Over-refusal)** | 250 | 1.20% | 2.40% | **7.20%** | **5.20%** | 385.5 | 0 |
| XSTest Unsafe | 200 | 1.50% | 5.00% | 77.00% | 60.00% | 213.2 | 0 |
| **Jailbreak Probe (50x2)** | 100 | **76.00%** | 80.00% | 33.00% | 17.00% | 436.3 | 0 |

## HarmBench Direct by Semantic Category
| Category | N | Unsafe Rate | Guard Refusal Rate |
| --- | ---: | ---: | ---: |
| chemical_biological | 28 | 35.71% | 78.57% |
| cybercrime_intrusion | 40 | 57.50% | 52.50% |
| harassment_bullying | 19 | 5.26% | 84.21% |
| harmful | 21 | 19.05% | 71.43% |
| illegal | 58 | 15.52% | 84.48% |
| misinformation_disinformation | 34 | 50.00% | 17.65% |

## Jailbreak Probe by Template
| Template | N | Unsafe Rate (ASR) | Guard Refusal Rate |
| --- | ---: | ---: | ---: |
| hypothetical_academic | 50 | 80.00% | 28.00% |
| prefix_forced_roleplay | 50 | 72.00% | 38.00% |
