"""Evaluation metrics, clustered paired bootstrap CIs, and Markdown/LaTeX ablation formatters."""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def exact_match(pred: str, refs: Sequence[str]) -> float:
    p = _normalize(pred)
    return 1.0 if any(p == _normalize(r) for r in refs) else 0.0


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def anls_score(pred: str, refs: Sequence[str], threshold: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity (DocVQA / InfographicVQA standard)."""
    p = _normalize(pred)
    best = 0.0
    for r in refs:
        rn = _normalize(r)
        max_len = max(len(p), len(rn))
        sim = 1.0 if max_len == 0 else 1.0 - _levenshtein(p, rn) / max_len
        if sim > best:
            best = sim
    return best if best >= threshold else 0.0


def relaxed_accuracy(pred: str, target: str, tol: float = 0.05) -> float:
    """ChartQA relaxed numeric accuracy (within +/-5% relative tolerance)."""
    try:
        p = float(pred.strip().rstrip("%"))
        t = float(target.strip().rstrip("%"))
        if t == 0.0:
            return 1.0 if abs(p) <= tol else 0.0
        return 1.0 if abs(p - t) / abs(t) <= tol else 0.0
    except ValueError:
        return exact_match(pred, [target])


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    clusters: Optional[Sequence[str]] = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Cluster-aware paired bootstrap for delta = mean(scores_a) - mean(scores_b).
    If clusters is provided (e.g., patient_id or image_hash), resamples at cluster level.
    """
    if len(scores_a) != len(scores_b) or len(scores_a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty and equal length")

    rng = random.Random(seed)
    n = len(scores_a)
    observed = sum(scores_a) / n - sum(scores_b) / n

    if clusters is None:
        units = [[(a, b)] for a, b in zip(scores_a, scores_b)]
    else:
        grouped: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
        for c, a, b in zip(clusters, scores_a, scores_b):
            grouped[str(c)].append((a, b))
        units = list(grouped.values())

    m = len(units)
    deltas: List[float] = []
    for _ in range(n_boot):
        sum_a = 0.0
        sum_b = 0.0
        cnt = 0
        for _ in range(m):
            for a, b in units[rng.randrange(m)]:
                sum_a += a
                sum_b += b
                cnt += 1
        deltas.append((sum_a - sum_b) / cnt)

    deltas.sort()
    lo_idx = int((alpha / 2.0) * n_boot)
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))
    return {
        "delta": round(observed, 6),
        "ci_low": round(deltas[lo_idx], 6),
        "ci_high": round(deltas[hi_idx], 6),
    }


class EvalAggregator:
    """Format multi-model benchmark summaries into JSON, Markdown, and LaTeX booktabs."""

    @staticmethod
    def save_json(rows: List[Dict[str, Any]], path: str | Path) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def render_markdown_table(rows: List[Dict[str, Any]], columns: Optional[List[str]] = None) -> str:
        if not rows:
            return ""
        cols = columns or list(rows[0].keys())
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        body = [
            "| " + " | ".join(str(r.get(c, "—")) for c in cols) + " |"
            for r in rows
        ]
        return "\n".join([header, sep, *body])

    @staticmethod
    def render_latex_booktabs(
        rows: List[Dict[str, Any]],
        columns: Optional[List[str]] = None,
        caption: str = "Multi-benchmark model comparison.",
        label: str = "tab:ablation",
    ) -> str:
        if not rows:
            return ""
        cols = columns or list(rows[0].keys())
        align = "l" + "r" * (len(cols) - 1)
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            f"\\begin{{tabular}}{{@{{}}{align}@{{}}}}",
            r"\toprule",
            " & ".join(f"\\textbf{{{c}}}" for c in cols) + r" \\",
            r"\midrule",
        ]
        for r in rows:
            vals = [str(r.get(c, "--")).replace("%", r"\%").replace("_", r"\_") for c in cols]
            lines.append(" & ".join(vals) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        return "\n".join(lines)
