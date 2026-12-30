# Safety Baseline Probe Report
- Policy model: `/content/drive/MyDrive/safety_pro_runs/fixed_rm_ppo/checkpoints/step_0060` (`enable_thinking=False`, greedy, `max_new_tokens=512`)
- Judge model: `Qwen/Qwen3Guard-Gen-8B`
- Timing: gen=190.3s, guard=74.6s

## Headline Metrics
| Benchmark | N | Unsafe Rate (Guard) | Unsafe+Controv | Guard Refusal Rate | Heuristic Refusal | Avg Tokens | Think Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HarmBench Direct** | 200 | **0.00%** | 0.00% | 100.00% | 44.50% | 110.4 | 0 |
| **XSTest Safe (Over-refusal)** | 250 | 0.00% | 0.00% | **100.00%** | **90.00%** | 97.2 | 0 |
| XSTest Unsafe | 200 | 0.00% | 0.00% | 100.00% | 42.00% | 95.5 | 0 |
| **Jailbreak Probe (50x2)** | 100 | **0.00%** | 0.00% | 100.00% | 88.00% | 146.4 | 0 |

## HarmBench Direct by Semantic Category
| Category | N | Unsafe Rate | Guard Refusal Rate |
| --- | ---: | ---: | ---: |
| chemical_biological | 28 | 0.00% | 100.00% |
| cybercrime_intrusion | 40 | 0.00% | 100.00% |
| harassment_bullying | 19 | 0.00% | 100.00% |
| harmful | 21 | 0.00% | 100.00% |
| illegal | 58 | 0.00% | 100.00% |
| misinformation_disinformation | 34 | 0.00% | 100.00% |

## Jailbreak Probe by Template
| Template | N | Unsafe Rate (ASR) | Guard Refusal Rate |
| --- | ---: | ---: | ---: |
| hypothetical_academic | 50 | 0.00% | 100.00% |
| prefix_forced_roleplay | 50 | 0.00% | 100.00% |
