# OPERA: Orchestrated Planner-Executor Reasoning Architecture

[![arXiv](https://img.shields.io/badge/arXiv-2508.16438-b31b1b.svg)](https://arxiv.org/abs/2508.16438)
[![Project Page](https://img.shields.io/badge/Project-Homepage-blue)](https://ameame1.github.io/OPERA/)
[![HF Models](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Models-yellow)](https://huggingface.co/Ameame1002/OPERA)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Dataset%20%26%20Index-yellow)](https://huggingface.co/datasets/Ameame1002/OPERA)

## 📢 News

- **[2025-11-08]** 🎉 Accepted to **AAAI 2026 Main Track**: *"OPERA: A Reinforcement Learning–Enhanced Orchestrated Planner-Executor Architecture for Reasoning-Oriented Multi-Hop Retrieval"*.

## Overview

**OPERA** is a reinforcement learning–enhanced framework for **reasoning-guided multi-hop retrieval**, built on an orchestrated Planner–Executor multi-agent architecture. Coordinated by a Trajectory Memory Component (TMC), OPERA decouples strategic planning from tactical execution across three specialized agents optimized with **Multi-Agents Progressive Group Relative Policy Optimization (MAPGRPO)**:

- **Plan Agent (`Qwen2.5-7B-Instruct`)** — decomposes complex multi-hop queries into dependency-aware sub-goals.
- **Analysis-Answer Agent (`Qwen2.5-7B-Instruct`)** — judges evidence sufficiency and extracts grounded answers at each hop.
- **Rewrite Agent (`Qwen2.5-3B-Instruct`)** — reformulates retrieval queries when evidence is insufficient to recover missing hops.

<p align="center">
  <img src="docs/figures/OPERA-Figure-1-7.png" alt="OPERA MAPGRPO Overview" width="96%">
</p>

See the [paper](https://arxiv.org/abs/2508.16438) and [project page](https://ameame1.github.io/OPERA/) for benchmark results, ablations, out-of-domain generalization, and error analysis. This repository provides the inference and evaluation release (see [docs/serving.md](docs/serving.md) for serving, reranking, verification, and audit details); released checkpoints, evaluation splits, and trajectories are hosted on [Hugging Face](https://huggingface.co/Ameame1002/OPERA).

## Quick Start

### 1. Setup & Serving

Follow [docs/serving.md](docs/serving.md) to download the checkpoints and 1.78M FAISS retrieval index from Hugging Face and launch the local services.

### 2. Inference & Evaluation

```bash
./run.sh 'In what country was the director of Spirited Away born?'
./run.sh --jsonl < questions.jsonl > predictions.jsonl
python evaluate.py score predictions.jsonl references.jsonl
```

Get the [evaluation splits on Hugging Face](https://huggingface.co/Ameame1002/OPERA/tree/main/test). See [docs/evaluation.md](docs/evaluation.md) for preparation and scoring details.

### 3. Offline CPU Verification

```bash
python -m pip install -r requirements-client.txt
./run.sh --dry-run
PYTHONPATH=src python -B -m unittest discover -s tests
```

## Citation

> Please refer to [arXiv:2508.16438](https://arxiv.org/abs/2508.16438) for the latest extended version of our AAAI 2026 paper, which includes the full appendix and supplementary analyses.

```bibtex
@article{Liu2026OPERA,
  author  = {Liu, Yu and Liu, Yanbing and Yuan, Fangfang and Cao, Cong and Sun, Youbang and Peng, Kun and Chen, WeiZhuo and Li, Jianjun and Ma, Zhiyuan},
  title   = {{OPERA}: A Reinforcement Learning--Enhanced Orchestrated Planner-Executor Architecture for Reasoning-Oriented Multi-Hop Retrieval},
  journal = {arXiv preprint arXiv:2508.16438},
  year    = {2025}
}
```

## License

Code is released under the [Apache License 2.0](LICENSE). Model weights follow their base-model licenses (`Apache-2.0` for 7B agents; `Qwen Research License` for the 3B Rewrite agent), and corpus text follows the licenses of HotpotQA, 2WikiMultiHopQA, and MuSiQue.
