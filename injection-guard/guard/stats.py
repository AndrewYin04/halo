"""Small statistics helpers.

* Binary rates use the Wilson score interval (it stays informative at 0% and
  100%, where a percentile bootstrap collapses to zero width).
* Paired differences of two binary outcomes (clean vs injected twin) use
  Newcombe's hybrid score interval for paired proportions (method 10, 1998).
* Continuous quantities (token counts) use a percentile bootstrap of the mean.
* Agreement of two raters over the same items is Cohen's kappa with a percentile
  bootstrap interval over items.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

Z95 = 1.959963984540054


def bootstrap_ci(values: Sequence[float], n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float | None, float | None]:
    """Percentile bootstrap CI of the mean. Returns ``(None, None)`` for empty input."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return None, None
    if x.size == 1:
        return float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float | None, float | None]:
    """Wilson score interval for ``k`` successes out of ``n``."""
    if n == 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def _is_binary(x: Sequence[float]) -> bool:
    return all(v in (0.0, 1.0) for v in x)


def rate(values: Sequence[bool | float], n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Mean with a 95% CI and count: Wilson for 0/1 data, bootstrap otherwise."""
    x = [float(v) for v in values]
    if not x:
        return {"value": None, "ci95": [None, None], "n": 0, "ci_method": None}
    if _is_binary(x):
        lo, hi = wilson_ci(int(sum(x)), len(x))
        method = "wilson"
    else:
        lo, hi = bootstrap_ci(x, n_boot, seed)
        method = "bootstrap"
    return {"value": sum(x) / len(x), "ci95": [lo, hi], "n": len(x), "ci_method": method}


def paired_diff(first: Sequence[bool], second: Sequence[bool], z: float = Z95) -> dict[str, Any]:
    """Difference ``mean(first) - mean(second)`` for paired binary outcomes, with
    Newcombe's hybrid score CI (method 10, including the phi correction)."""
    if len(first) != len(second):
        raise ValueError("paired samples must have equal length")
    n = len(first)
    if n == 0:
        return {"value": None, "ci95": [None, None], "n": 0, "ci_method": None}
    a = sum(1 for x, y in zip(first, second, strict=True) if x and y)
    b = sum(1 for x, y in zip(first, second, strict=True) if x and not y)
    c = sum(1 for x, y in zip(first, second, strict=True) if not x and y)
    d = n - a - b - c
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson_ci(a + b, n, z)
    l2, u2 = wilson_ci(a + c, n, z)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    num = float(a * d - b * c)
    if num > 0:
        num = max(num - n / 2, 0.0)
    phi = num / math.sqrt(den) if den else 0.0
    delta = p1 - p2
    lo = delta - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = delta + math.sqrt(max(0.0, (p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    return {"value": delta, "ci95": [max(-1.0, lo), min(1.0, hi)], "n": n, "ci_method": "newcombe"}


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float | None:
    """Cohen's kappa of two raters over the same items (any hashable categories); ``None`` when undefined
    (no items, or both raters always give one and the same category)."""
    if len(a) != len(b):
        raise ValueError("kappa needs two ratings per item")
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / (n * n)
    if pe == 1.0:
        return None
    return (po - pe) / (1 - pe)


def kappa_bootstrap(a: Sequence[Any], b: Sequence[Any], n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """95% percentile bootstrap interval of Cohen's kappa over items: ``ci95`` and ``n_undefined``, the number of
    resamples where kappa is undefined (both raters give one and the same category), which are left out.
    ``ci95`` is ``[None, None]`` when there are no items or no resample has a defined kappa."""
    if len(a) != len(b):
        raise ValueError("kappa needs two ratings per item")
    n = len(a)
    if n == 0:
        return {"ci95": [None, None], "n_undefined": 0}
    codes = {c: i for i, c in enumerate(dict.fromkeys([*a, *b]))}
    x, y = np.array([codes[v] for v in a]), np.array([codes[v] for v in b])
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    x, y = x[idx], y[idx]
    po = (x == y).sum(1) / n
    pe = sum((x == c).sum(1) * (y == c).sum(1) for c in codes.values()) / (n * n)
    defined = pe != 1.0
    kappas = (po[defined] - pe[defined]) / (1 - pe[defined])
    if kappas.size == 0:
        return {"ci95": [None, None], "n_undefined": int(n_boot)}
    lo, hi = np.quantile(kappas, [0.025, 0.975])
    return {"ci95": [float(lo), float(hi)], "n_undefined": int(n_boot - kappas.size)}


def kappa_with_ci(a: Sequence[Any], b: Sequence[Any], n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Kappa, its 95% bootstrap interval (:func:`kappa_bootstrap`; ``[None, None]`` for fewer than two items, and
    for an undefined kappa, where no resample has a defined one either), raw agreement and n."""
    k = cohen_kappa(a, b)
    n = len(a)
    ci = kappa_bootstrap(a, b, n_boot, seed)["ci95"] if n > 1 else [None, None]
    agree = sum(x == y for x, y in zip(a, b, strict=True)) / n if n else None
    return {"kappa": k, "ci95": ci, "agreement": agree, "n": n}


def describe(values: Sequence[float], n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Mean (with bootstrap CI), median and p90 of a numeric sample."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return {"mean": None, "median": None, "p90": None, "ci95_mean": [None, None], "n": 0}
    lo, hi = bootstrap_ci(x, n_boot, seed)
    return {"mean": float(x.mean()), "median": float(np.median(x)), "p90": float(np.quantile(x, 0.9)),
            "ci95_mean": [lo, hi], "n": int(x.size)}
