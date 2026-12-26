"""Leak-free content-hashed dataset splitting and label-free noise filtering."""
from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

_BBOX_RE = re.compile(r"\[\s*0?\.\d+\s*,\s*0?\.\d+\s*,\s*0?\.\d+\s*,\s*0?\.\d+\s*\]")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def leak_free_group_split(
    records: Sequence[Dict[str, Any]],
    group_key: str,
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Partition records into train/val/test with zero group overlap across splits
    (e.g., pixel_sha256 for image VQA or patient_id for clinical waveforms).
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1.0, got {ratios}")

    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if group_key not in rec:
            raise KeyError(f"Record missing group_key={group_key!r}")
        by_group[str(rec[group_key])].append(rec)

    groups = sorted(by_group.keys())
    rng = random.Random(seed)
    rng.shuffle(groups)

    n = len(groups)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    train_g = set(groups[:n_train])
    val_g = set(groups[n_train : n_train + n_val])
    test_g = set(groups[n_train + n_val :])

    assert train_g.isdisjoint(val_g) and train_g.isdisjoint(test_g) and val_g.isdisjoint(test_g)

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for g in groups:
        target = "train" if g in train_g else ("val" if g in val_g else "test")
        splits[target].extend(by_group[g])
    return splits


def filter_noisy_records(
    records: Iterable[Dict[str, Any]],
    answer_key: str = "answer",
    max_chars: int = 60,
    max_words: int = 10,
    drop_bbox_answers: bool = True,
    extra_predicate: Callable[[Dict[str, Any]], bool] | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Label-free deterministic cleaning (inspects only reference text, never model scores).
    Returns (clean_records, dropped_records).
    """
    clean: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for rec in records:
        ans = str(rec.get(answer_key, "")).strip()
        is_bad = False
        if not ans:
            is_bad = True
        elif drop_bbox_answers and _BBOX_RE.search(ans):
            is_bad = True
        elif len(ans) > max_chars or len(ans.split()) > max_words:
            is_bad = True
        elif extra_predicate is not None and not extra_predicate(rec):
            is_bad = True
        (dropped if is_bad else clean).append(rec)
    return clean, dropped
