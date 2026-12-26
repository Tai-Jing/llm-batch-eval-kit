"""Multi-GPU sharded batch inference runner with atomic JSONL checkpointing and resume."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence


class ShardedEvalRunner:
    """Distribute evaluation records across ranks/GPUs with crash-safe JSONL resume."""

    def __init__(
        self,
        output_dir: str | os.PathLike[str],
        num_shards: int = 1,
        batch_size: int = 16,
        id_key: str = "id",
    ) -> None:
        if num_shards < 1:
            raise ValueError("num_shards must be >= 1")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_shards = num_shards
        self.batch_size = batch_size
        self.id_key = id_key

    def shard_path(self, shard_id: int) -> Path:
        return self.output_dir / f"shard_{shard_id:03d}_of_{self.num_shards:03d}.jsonl"

    def slice_shard(self, samples: Sequence[Dict[str, Any]], shard_id: int) -> List[Dict[str, Any]]:
        if not (0 <= shard_id < self.num_shards):
            raise ValueError(f"shard_id {shard_id} out of range [0, {self.num_shards})")
        # Round-robin sharding balances heterogeneous prompt lengths across GPUs
        return [s for i, s in enumerate(samples) if i % self.num_shards == shard_id]

    def load_completed_ids(self, shard_id: int) -> set[str]:
        path = self.shard_path(shard_id)
        done: set[str] = set()
        if not path.exists():
            return done
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if self.id_key in rec:
                        done.add(str(rec[self.id_key]))
                except json.JSONDecodeError:
                    # Ignore a partial trailing line from an interrupted write
                    continue
        return done

    def run_shard(
        self,
        samples: Sequence[Dict[str, Any]],
        shard_id: int,
        infer_fn: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        shard_samples = self.slice_shard(samples, shard_id)
        completed = self.load_completed_ids(shard_id)
        pending = [s for s in shard_samples if str(s[self.id_key]) not in completed]

        path = self.shard_path(shard_id)
        t0 = time.perf_counter()
        written = 0

        with path.open("a", encoding="utf-8") as f:
            for start in range(0, len(pending), self.batch_size):
                batch = pending[start : start + self.batch_size]
                preds = infer_fn(batch)
                if len(preds) != len(batch):
                    raise RuntimeError(
                        f"infer_fn returned {len(preds)} items for batch of {len(batch)}"
                    )
                for src, pred in zip(batch, preds):
                    row = dict(pred)
                    row.setdefault(self.id_key, src[self.id_key])
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += 1
                f.flush()
                os.fsync(f.fileno())

        elapsed = max(time.perf_counter() - t0, 1e-6)
        return {
            "shard_id": shard_id,
            "shard_total": len(shard_samples),
            "resumed_skipped": len(shard_samples) - len(pending),
            "newly_evaluated": written,
            "elapsed_s": round(elapsed, 4),
            "samples_per_s": round(written / elapsed, 2),
        }

    def merge_shards(self, out_file: Optional[str | os.PathLike[str]] = None) -> List[Dict[str, Any]]:
        merged: Dict[str, Dict[str, Any]] = {}
        for sid in range(self.num_shards):
            p = self.shard_path(sid)
            if not p.exists():
                continue
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    merged[str(rec[self.id_key])] = rec

        ordered = [merged[k] for k in sorted(merged.keys())]
        if out_file is not None:
            dest = Path(out_file)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("w", encoding="utf-8") as f:
                for rec in ordered:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return ordered
