import tempfile
import unittest
from pathlib import Path
from llm_eval_kit import (
    ShardedEvalRunner,
    leak_free_group_split,
    filter_noisy_records,
    exact_match,
    anls_score,
    relaxed_accuracy,
    paired_bootstrap_ci,
    EvalAggregator,
)


class TestEvalKit(unittest.TestCase):
    def test_leak_free_group_split(self):
        recs = [{"id": i, "g": f"entity_{i // 3}"} for i in range(60)]
        splits = leak_free_group_split(recs, group_key="g", ratios=(0.7, 0.15, 0.15), seed=42)
        g_tr = {r["g"] for r in splits["train"]}
        g_va = {r["g"] for r in splits["val"]}
        g_te = {r["g"] for r in splits["test"]}
        self.assertTrue(g_tr.isdisjoint(g_va))
        self.assertTrue(g_tr.isdisjoint(g_te))
        self.assertTrue(g_va.isdisjoint(g_te))
        self.assertEqual(sum(len(v) for v in splits.values()), len(recs))

    def test_filter_noisy_records(self):
        recs = [
            {"id": "1", "answer": "42"},
            {"id": "2", "answer": "[0.11, 0.22, 0.33, 0.44]"},
            {"id": "3", "answer": "a " * 40},
        ]
        clean, dropped = filter_noisy_records(recs)
        self.assertEqual(len(clean), 1)
        self.assertEqual(len(dropped), 2)

    def test_sharded_runner_resume(self):
        samples = [{"id": f"s{i}", "x": i} for i in range(10)]
        with tempfile.TemporaryDirectory() as td:
            runner = ShardedEvalRunner(Path(td), num_shards=2, batch_size=2)
            calls = []

            def infer(batch):
                calls.append(len(batch))
                return [{"id": b["id"], "y": b["x"] * 2} for b in batch]

            st1 = runner.run_shard(samples, 0, infer)
            self.assertEqual(st1["newly_evaluated"], 5)
            # Second run should skip all 5 completed items
            st2 = runner.run_shard(samples, 0, infer)
            self.assertEqual(st2["newly_evaluated"], 0)
            self.assertEqual(st2["resumed_skipped"], 5)

            runner.run_shard(samples, 1, infer)
            merged = runner.merge_shards()
            self.assertEqual(len(merged), 10)

    def test_metrics_and_bootstrap(self):
        self.assertEqual(exact_match("  Hello  ", ["hello"]), 1.0)
        self.assertGreater(anls_score("tokyo", ["toky"]), 0.7)
        self.assertEqual(relaxed_accuracy("104", "100", tol=0.05), 1.0)
        self.assertEqual(relaxed_accuracy("110", "100", tol=0.05), 0.0)
        ci = paired_bootstrap_ci([1, 1, 1, 0], [0, 0, 1, 0], clusters=["c1", "c1", "c2", "c3"], n_boot=300)
        self.assertGreater(ci["delta"], 0.0)
        md = EvalAggregator.render_markdown_table([{"Model": "A", "Acc": "90%"}])
        self.assertIn("| Model | Acc |", md)


if __name__ == "__main__":
    unittest.main()
