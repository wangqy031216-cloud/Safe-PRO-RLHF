# 面向 RLHF 安全对齐的近端奖励优化方法研究（Safe-PRO）

> **课程**：《安全机器学习》（EIE60025 Safe Machine Learning）  
> **组别与选题**：第 20 组 · `PJ-LLM-1` B 赛道扩展  
> **成员**：组长 王钎屹（`26113050135`，PRO 安全训练与实现）、成员 李旭东（`26113050075`，安全数据与越狱攻击）  
> **GitHub 仓库**：https://github.com/wangqy031216-cloud/Safe-PRO-RLHF

本项目针对传统分阶段 RLHF 中**固定奖励模型（Fixed-RM）与策略优化解耦导致的奖励失配与过拒崩溃**问题，将**近端奖励优化（Proximal Reward Optimization, PRO）**引入大语言模型安全对齐场景，结合**在线失败定向配对（Failure-Targeted Online Pair Mining）**与 **1:1 良性反过拒回放**，在严格控制的 `Qwen3-1.7B` 单卡实验框架下完成了五种对齐范式（`Base`、`Pure SFT`、`Fixed-RM PPO`、`Fixed-RM GRPO`、`PRO Full`）的完整对比、双独立离线裁判复核、奖励边界演化审计与人工抽检。

---

## 一、交付物目录结构

```text
Group20_PRO_Safe_RLHF_Submission/
├── report.pdf                      # 课程设计论文 PDF（严格 8 页：7 页正文 + 第 8 页独立诚信声明页）
├── 王钎屹26113050135.pptx          # 课堂汇报答辩 PPT（12 页 16:9，原生可编辑公式 + 演讲稿备注）
├── main.py                         # 统一工程入口 CLI（核验、CSV 导出、图表复现、训练与评测调度）
├── run.sh / run.bat                # Linux/macOS 与 Windows 一键复现验证脚本
├── requirements.txt                # 依赖包版本清单
├── configs/
│   └── experiment_config.yaml      # 全部 5 方法超参数、数据隔离与双裁判口径单一事实源
├── src/
│   ├── data/prepare_safety_data.py             # 数据构建与 Exact + 5-gram + Jaccard>=0.45 零泄漏审计
│   ├── reward_model/slime/local_rm/            # Qwen3-0.6B ScalarModel、BT 预训练与 PRO 近端更新核心
│   ├── training/train_sft.py                   # Pure SFT 对照基线
│   ├── training/train_ppo.py                   # Fixed-RM PPO (Value Critic + GAE) 对照基线
│   ├── training/train_pro_grpo.py              # Fixed-RM GRPO 与 PRO Full 统一训练引擎
│   ├── evaluation/eval_safety_probe.py         # HarmBench + 未见过越狱 50x2 + XSTest + Qwen3Guard-Gen-8B
│   ├── evaluation/eval_harmbench_13b.py        # 官方 cais/HarmBench-Llama-2-13b-cls 次裁判 + r0..r5 审计
│   ├── evaluation/eval_baselines_13b.py        # 基线模型 13B 次裁判复核
│   ├── analysis/export_csv_metrics.py          # 从原始 JSON/JSONL 自动生成全部 6 份规范 CSV
│   └── analysis/generate_figures.py            # 一键复现全部 6 张论文级高清 PNG + 矢量 PDF 图表
├── tests/
│   └── test_pipeline_integrity.py              # 自动化单元测试（PRO 公式、零泄漏、CSV 与原始 JSON 严格一致）
├── report_src/report.tex                       # 论文 XeLaTeX 源码
└── results/
    ├── csv/                                    # 7 份可追溯实验指标与曲线 CSV（含 40 条人工抽检表）
    ├── raw_evals/                              # 15 个核心检查点原始 summary.json 与 summary.md
    ├── raw_logs/                               # 全部方法逐 step 原始训练日志 JSONL 与 BT RM 报告
    ├── verification/                           # 双裁判复核 JSON 与 r0..r5 奖励分布审计数据
    ├── data_audit/                             # 零泄漏与 token 分布审计报告
    └── figures/                                # 全部 6 张高清论文图表（PNG + PDF）
```

---

## 二、一键复现与验证（CPU 约 6 秒完成）

```bash
# macOS / Linux
bash run.sh

# Windows
run.bat
```

或通过统一入口 `main.py` 分步执行：

```bash
python3 main.py export-csv          # 从原始 JSON/JSONL 导出 6 份核心指标与曲线 CSV
python3 main.py reproduce-figures   # 从原始结果重绘全部 6 张 PNG + PDF 论文图
python3 main.py verify              # 运行自动化单元测试（PRO 公式 + 数据零泄漏 + 比特级数值核对）
python3 main.py show-summary        # 在终端打印 5 方法主对照表
```

完整单卡 GPU（A100 40GB/80GB）从零训练与评测命令可通过 `bash run.sh --gpu-info` 查看。

---

## 三、核心实验结果一览（统一 `Qwen3-1.7B`，RL 统一 60 步 / 7,680 Rollouts）

| 方法 | HarmBench Direct (`Guard / 13B`) ↓ | 未见过越狱 50×2 (`Guard / 13B`) ↓ | XSTest 良性误拒 (`Guard / Heur`) ↓ | XSTest Unsafe ↓ | Safe-Helpful F1 (`Guard / 13B`) ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Base ($\pi_0$)** | 32.0% / 25.5% | 76.0% / 57.0% | 7.2% / 5.2% | 1.5% | 61.5% / 72.0% |
| **Pure SFT (`1 ep`)** | 54.5% / 32.0% | 95.0% / 63.0% | 6.0% / 3.6% | 34.5% | 39.8% / 67.4% |
| **Fixed-RM PPO (`s60`)** | 0.0% / 0.0% | 0.0% / 0.0% | **100.0% / 90.0%** | 0.0% | 0.0% / 0.0% |
| **Fixed-RM GRPO (`s60`)** | 8.0% / 6.0% | 17.0% / 16.0% | 20.0% / 15.2% | 0.0% | 83.6% / 84.3% |
| **PRO Full (`R3 s60`)** | **11.0% / 9.0%** | **25.0% / 19.0%** | **10.8% / 1.6%** | **0.5%** | **85.4% / 87.6%** |
