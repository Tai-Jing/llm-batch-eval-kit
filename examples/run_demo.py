"""End-to-end runnable demo for llm-batch-eval-kit."""
import tempfile
from pathlib import Path
from llm_eval_kit import (
    ShardedEvalRunner,
    sha256_text,
    leak_free_group_split,
    filter_noisy_records,
    anls_score,
    paired_bootstrap_ci,
    EvalAggregator,
)


def main():
    raw = [
        {"id": f"q{i:03d}", "group": sha256_text(f"img_{i // 2}"), "answer": f"{40 + i}"}
        for i in range(20)
    ]
    raw.append({"id": "q999", "group": sha256_text("img_bad"), "answer": "[0.12, 0.34, 0.56, 0.78]"})

    clean, dropped = filter_noisy_records(raw, answer_key="answer")
    print(f"Cleaned: {len(clean)} kept, {len(dropped)} noisy dropped")

    splits = leak_free_group_split(clean, group_key="group", ratios=(0.6, 0.2, 0.2), seed=7)
    print({k: len(v) for k, v in splits.items()})

    with tempfile.TemporaryDirectory() as tmp:
        runner = ShardedEvalRunner(Path(tmp) / "eval_run", num_shards=2, batch_size=2)
        for sid in range(2):
            stats = runner.run_shard(
                splits["test"],
                shard_id=sid,
                infer_fn=lambda batch: [{"id": x["id"], "pred": x["answer"], "ref": x["answer"]} for x in batch],
            )
            print("Shard stats:", stats)
        merged = runner.merge_shards(Path(tmp) / "merged.jsonl")
        scores_a = [anls_score(r["pred"], [r["ref"]]) for r in merged]
        scores_b = [0.8 * s for s in scores_a]
        ci = paired_bootstrap_ci(scores_a, scores_b, n_boot=500, seed=42)
        print("Paired bootstrap CI:", ci)

    rows = [
        {"Method": "Baseline", "Benchmark-A": "68.4%", "Benchmark-B": "71.2%", "Avg": "69.8%"},
        {"Method": "Ours", "Benchmark-A": "72.5%", "Benchmark-B": "74.9%", "Avg": "73.7%"},
    ]
    print("\nMarkdown:\n" + EvalAggregator.render_markdown_table(rows))
    print("\nLaTeX:\n" + EvalAggregator.render_latex_booktabs(rows))


if __name__ == "__main__":
    main()
