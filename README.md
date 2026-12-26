# llm-batch-eval-kit

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10%2B-5A1869?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Focus-Multi--GPU%20Sharded%20Eval%20%26%20Leak--Free%20Data-2E103B?style=flat-square" alt="Focus"/>
  <img src="https://img.shields.io/badge/License-MIT-4B5563?style=flat-square" alt="License"/>
</p>

A lightweight, zero-bloat Python toolkit for **automated LLM / VLM evaluation pipelines**:

- **Multi-GPU Data Sharding & Atomic JSONL Resume (`shard_runner.py`):** Deterministic contiguous/round-robin sharding across ranks, crash-safe per-batch JSONL checkpointing with automatic resume (skipping already-scored sample IDs), and clean shard merging.
- **Leak-Free Dataset Deduplication & Splitting (`dedup_split.py`):** Group-preserving train/val/test splits keyed by **`pixel_sha256` / content hash / entity ID** (e.g., patient ID or image hash) to guarantee zero cross-split leakage, plus label-free rule-based noise filtering.
- **Metrics, Paired Bootstrap CI & Ablation Tables (`aggregator.py`):** Exact Match, Relaxed Numeric Accuracy, Normalized Levenshtein Similarity (`ANLS`), **clustered paired bootstrap 95% confidence intervals**, and automatic **JSON / Markdown / LaTeX `booktabs`** multi-model comparison table generation.

---

## Repository Structure

```text
llm-batch-eval-kit/
├── llm_eval_kit/
│   ├── __init__.py
│   ├── shard_runner.py   # Multi-GPU sharding, atomic JSONL resume, throughput tracking
│   ├── dedup_split.py    # Content/pixel SHA-256 leak-free group splitting & rule filtering
│   └── aggregator.py     # EM / ANLS / Relaxed Acc, clustered bootstrap CI, MD & LaTeX tables
├── examples/
│   └── run_demo.py       # End-to-end runnable demo (zero GPU required)
├── tests/
│   └── test_kit.py       # Unit tests covering resume, leak-free splits, and bootstrap CIs
└── LICENSE
```

---

## Quick Start

```bash
# Run unit tests
python3 -m unittest discover -s tests -v

# Run end-to-end sharded evaluation + resume + Markdown/LaTeX report demo
python3 examples/run_demo.py
```

### Example Usage

```python
from llm_eval_kit import ShardedEvalRunner, leak_free_group_split, EvalAggregator

# 1. Guarantee zero image/entity leakage across train/val/test
splits = leak_free_group_split(records, group_key="pixel_sha256", ratios=(0.7, 0.15, 0.15), seed=42)

# 2. Run sharded batch inference with automatic JSONL checkpoint & resume
runner = ShardedEvalRunner(output_dir="runs/qwen_eval", num_shards=4, batch_size=16)
runner.run_shard(samples=splits["test"], shard_id=0, infer_fn=my_vllm_batch_fn)
merged = runner.merge_shards()

# 3. Aggregate metrics + paired bootstrap 95% CI + LaTeX booktabs table
agg = EvalAggregator()
print(agg.render_markdown_table(summary_rows))
print(agg.render_latex_booktabs(summary_rows))
```

## License

MIT License.
