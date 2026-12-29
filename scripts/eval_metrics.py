"""Statistical inference, bipartite setup matching, and quote verification (`float64`).

Aligned with:
- `evalstats` (arXiv:2609.35815): Wilson 95% CI for single-run binary proportions,
  Bonett-Price 95% CI + exact two-sided McNemar test for paired model comparisons.
- `ml-verification-and-eval-traps.md`: strict `float64`, finite guards (no silent NaN in max/min),
  exact small-sample tests (no anti-conservative Gaussian 1.96 fallback on small n).
- `evaleval/proceedings-to-paper`: deterministic local quote verification against frozen PDF text.
"""

from __future__ import annotations

import itertools
import math
import random
import re
from collections import Counter
from typing import Any

from gold_loader import GoldSetupRow, extract_model_tokens
from judge_schema import EveryJuryEverPaperRecord, LlmScoringSetup

Z_975 = 1.959963984540054  # exact Phi^{-1}(0.975) in float64


def wilson_ci(k: int, n: int, z: float = Z_975) -> tuple[float, float]:
    """Wilson score interval in float64 (evalstats Table 4 recommendation for binary accuracy)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    if not (0 <= k <= n):
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    p = float(k) / float(n)
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (float(z) / denom) * math.sqrt((p * (1.0 - p) / float(n)) + (z2 / (4.0 * float(n) * float(n))))
    return (max(0.0, center - half), min(1.0, center + half))


def _binom_cdf_le(k: int, n: int, p: float) -> float:
    """Exact P(Binomial(n, p) <= k) in float64 via log-space summation."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lg_n1 = math.lgamma(n + 1)
    total = 0.0
    for i in range(0, k + 1):
        lp = lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        total += math.exp(lp)
    return min(1.0, max(0.0, total))


def _binom_sf_ge(k: int, n: int, p: float) -> float:
    """Exact P(Binomial(n, p) >= k) in float64."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return _binom_cdf_le(n - k, n, 1.0 - p)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson binomial CI in float64 via bisection on exact binomial tails."""
    if n <= 0:
        return (float("nan"), float("nan"))
    if not (0 <= k <= n):
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    half_a = alpha / 2.0
    # Lower bound: find p s.t. P(X >= k | p) = alpha/2
    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, float(k) / float(n)
        for _ in range(80):
            mid = 0.5 * (a + b)
            if _binom_sf_ge(k, n, mid) < half_a:
                a = mid
            else:
                b = mid
        lo = 0.5 * (a + b)
    # Upper bound: find p s.t. P(X <= k | p) = alpha/2
    if k == n:
        hi = 1.0
    else:
        a, b = float(k) / float(n), 1.0
        for _ in range(80):
            mid = 0.5 * (a + b)
            if _binom_cdf_le(k, n, mid) > half_a:
                a = mid
            else:
                b = mid
        hi = 0.5 * (a + b)
    return (lo, hi)


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value in float64 (b = A right & B wrong; c = A wrong & B right)."""
    if b < 0 or c < 0:
        raise ValueError(f"Negative discordant counts b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * _binom_cdf_le(k, n, 0.5)
    return min(1.0, max(0.0, p))


def bonett_price_paired_diff_ci(
    n11: int, n10: int, n01: int, n00: int, z: float = Z_975
) -> tuple[float, float, float]:
    """Bonett-Price (2012) 95% CI for paired proportion difference p_A - p_B (evalstats Table 5).

    n11: both correct; n10: A right, B wrong; n01: A wrong, B right; n00: both wrong.
    Returns (point_diff, ci_low, ci_high) in float64.
    """
    n = n11 + n10 + n01 + n00
    if n <= 0:
        return (float("nan"), float("nan"), float("nan"))
    diff = float(n10 - n01) / float(n)
    # Bonett & Price (2012) adjusted Wald interval adding 1 to each discordant cell (pseudo-count +2 total)
    n_adj = float(n) + 2.0
    p10 = (float(n10) + 1.0) / n_adj
    p01 = (float(n01) + 1.0) / n_adj
    diff_adj = p10 - p01
    se = math.sqrt((p10 + p01 - diff_adj * diff_adj) / n_adj)
    lo = max(-1.0, diff_adj - float(z) * se)
    hi = min(1.0, diff_adj + float(z) * se)
    return (diff, lo, hi)


def cohens_kappa(y_true: list[str], y_pred: list[str]) -> float:
    """Unweighted Cohen's kappa in float64."""
    if len(y_true) != len(y_pred) or not y_true:
        return float("nan")
    n = float(len(y_true))
    po = sum(1.0 for a, b in zip(y_true, y_pred, strict=True) if a == b) / n
    ct = Counter(y_true)
    cp = Counter(y_pred)
    labels = set(ct) | set(cp)
    pe = sum((ct[l] / n) * (cp[l] / n) for l in labels)
    if math.isclose(1.0 - pe, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(po, 1.0, abs_tol=1e-12) else 0.0
    return (po - pe) / (1.0 - pe)


def gwets_ac1(y_true: list[str], y_pred: list[str]) -> float:
    """Gwet's AC1 chance-corrected agreement in float64 (robust under high class imbalance)."""
    if len(y_true) != len(y_pred) or not y_true:
        return float("nan")
    n = float(len(y_true))
    po = sum(1.0 for a, b in zip(y_true, y_pred, strict=True) if a == b) / n
    labels = sorted(set(y_true) | set(y_pred))
    q = len(labels)
    if q < 2:
        return 1.0 if math.isclose(po, 1.0, abs_tol=1e-12) else 0.0
    ct = Counter(y_true)
    cp = Counter(y_pred)
    pe = 0.0
    for l in labels:
        pi_k = 0.5 * ((ct[l] / n) + (cp[l] / n))
        pe += pi_k * (1.0 - pi_k)
    pe = pe / float(q - 1)
    if math.isclose(1.0 - pe, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(po, 1.0, abs_tol=1e-12) else 0.0
    return (po - pe) / (1.0 - pe)


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    """Macro-averaged F1 across all classes appearing in y_true (float64)."""
    if len(y_true) != len(y_pred) or not y_true:
        return float("nan")
    classes = sorted(set(y_true))
    f1s: list[float] = []
    for c in classes:
        tp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == c and b == c)
        fp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a != c and b == c)
        fn = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == c and b != c)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / float(denom)) if denom > 0 else 0.0)
    return sum(f1s) / float(len(f1s))


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b) in float64."""
    max_it = 200
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_pvalue_two_sided(t_stat: float, df: int) -> float:
    """Exact two-sided Student-t p-value in float64 (never uses Gaussian 1.96 fallback!)."""
    if df <= 0 or not math.isfinite(t_stat):
        return float("nan")
    x = float(df) / (float(df) + float(t_stat) * float(t_stat))
    return min(1.0, max(0.0, _betai(0.5 * float(df), 0.5, x)))


def student_t_crit(df: int, alpha: float = 0.05) -> float:
    """Exact two-sided Student-t critical value t_{df, 1 - alpha/2} in float64."""
    if df <= 0:
        raise ValueError(f"Invalid degrees of freedom df={df}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"Invalid alpha={alpha}")
    lo, hi = 0.0, 200.0
    while student_t_pvalue_two_sided(hi, df) > alpha:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if student_t_pvalue_two_sided(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher test for 2x2 contingency table [[a, b], [c, d]] in float64."""
    if min(a, b, c, d) < 0:
        raise ValueError(f"Negative cell count in Fisher exact table: {(a, b, c, d)}")
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    if n == 0:
        return 1.0

    def _log_hyper(k: int) -> float:
        return (
            math.lgamma(r1 + 1) - math.lgamma(k + 1) - math.lgamma(r1 - k + 1)
            + math.lgamma(r2 + 1) - math.lgamma(c1 - k + 1) - math.lgamma(r2 - (c1 - k) + 1)
            - (math.lgamma(n + 1) - math.lgamma(c1 + 1) - math.lgamma(n - c1 + 1))
        )

    p_obs = math.exp(_log_hyper(a))
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    total = 0.0
    for k in range(lo, hi + 1):
        pk = math.exp(_log_hyper(k))
        if pk <= p_obs * (1.0 + 1e-12):
            total += pk
    return min(1.0, max(0.0, total))


def holm_bonferroni_adjust(pvals: list[float]) -> list[float]:
    """Exact step-down Holm-Bonferroni FWER-adjusted p-values in float64."""
    m = len(pvals)
    if m == 0:
        return []
    for p in pvals:
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"Invalid p-value for Holm adjustment: {p}")
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * float(m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def sidak_adjust(pvals: list[float]) -> list[float]:
    """Step-down Holm-Sidak FWER-adjusted p-values in float64 (log1p-accurate near 0)."""
    m = len(pvals)
    if m == 0:
        return []
    for p in pvals:
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"Invalid p-value for Sidak adjustment: {p}")
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        p = float(pvals[idx])
        k = float(m - rank)
        val = 1.0 if p >= 1.0 else (-math.expm1(k * math.log1p(-p)))
        running = max(running, min(1.0, max(0.0, val)))
        adj[idx] = running
    return adj


def paper_cluster_ratio_ci(
    ks: list[float],
    ns: list[float],
    *,
    n_boot: int = 10_000,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Paper-clustered ratio estimator & bootstrap CI in float64 (unit of independence = paper).

    Computes ratio p_hat = sum(k_i)/sum(n_i), delta-method cluster SE with exact Student-t_{N-1} CI,
    within-paper variance design effect DEFF = (SE_cluster / SE_iid)^2, macro paper mean/median/min/max,
    and deterministic paper-cluster percentile bootstrap 95% CI.
    """
    n_clusters = len(ks)
    if n_clusters < 2 or len(ns) != n_clusters:
        raise ValueError(f"Need >=2 aligned paper clusters, got {len(ks)} and {len(ns)}")
    for k_i, n_i in zip(ks, ns, strict=True):
        if not (math.isfinite(k_i) and math.isfinite(n_i)) or n_i <= 0.0:
            raise ValueError(f"Invalid cluster counts ({k_i}, {n_i})")
    sum_k = float(sum(ks))
    sum_n = float(sum(ns))
    p_hat = sum_k / sum_n
    u2 = sum((float(k) - p_hat * float(n)) ** 2 for k, n in zip(ks, ns, strict=True))
    se_cluster = math.sqrt((float(n_clusters) / float(n_clusters - 1)) * u2 / (sum_n * sum_n))
    tcrit = student_t_crit(n_clusters - 1, alpha=0.05)
    t_lo = max(0.0, p_hat - tcrit * se_cluster)
    t_hi = min(1.0, p_hat + tcrit * se_cluster)

    se_iid = math.sqrt(p_hat * (1.0 - p_hat) / sum_n) if 0.0 < p_hat < 1.0 else 0.0
    deff = ((se_cluster / se_iid) ** 2) if se_iid > 0.0 else 1.0

    paper_accs = sorted(float(k) / float(n) for k, n in zip(ks, ns, strict=True))
    macro_mean = sum(paper_accs) / float(n_clusters)
    mid = n_clusters // 2
    paper_median = (
        0.5 * (paper_accs[mid - 1] + paper_accs[mid]) if n_clusters % 2 == 0 else paper_accs[mid]
    )

    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        bk = 0.0
        bn = 0.0
        for _ in range(n_clusters):
            idx = rng.randrange(n_clusters)
            bk += ks[idx]
            bn += ns[idx]
        boots.append(bk / bn)
    boots.sort()
    b_lo = boots[int(0.025 * n_boot)]
    b_hi = boots[min(n_boot - 1, int(0.975 * n_boot))]

    return {
        "n_papers": n_clusters,
        "correct": int(round(sum_k)),
        "total": int(round(sum_n)),
        "ratio_accuracy": round(p_hat, 4),
        "macro_paper_mean": round(macro_mean, 4),
        "paper_median": round(paper_median, 4),
        "paper_min": round(paper_accs[0], 4),
        "paper_max": round(paper_accs[-1], 4),
        "cluster_se": round(se_cluster, 5),
        "design_effect_deff": round(deff, 2),
        "cluster_t_ci95": [round(t_lo, 4), round(t_hi, 4)],
        "cluster_bootstrap_ci95": [round(b_lo, 4), round(b_hi, 4)],
    }


def paper_cluster_paired_test(
    ka: list[float],
    na: list[float],
    kb: list[float],
    nb: list[float],
    *,
    n_boot: int = 10_000,
    n_perm: int = 20_000,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Paper-clustered paired inference on N papers in float64 (paired t-test + sign-flip permutation + cluster bootstrap)."""
    n_clusters = len(ka)
    if not (n_clusters == len(na) == len(kb) == len(nb)) or n_clusters < 2:
        raise ValueError("Aligned paper cluster arrays with N >= 2 required")
    for vals in (ka, na, kb, nb):
        if not all(math.isfinite(x) for x in vals):
            raise ValueError("Non-finite value in paper_cluster_paired_test")

    acc_a = [float(k) / float(n) for k, n in zip(ka, na, strict=True)]
    acc_b = [float(k) / float(n) for k, n in zip(kb, nb, strict=True)]
    diffs = [a - b for a, b in zip(acc_a, acc_b, strict=True)]

    mean_d = sum(diffs) / float(n_clusters)
    var_d = sum((d - mean_d) ** 2 for d in diffs) / float(n_clusters - 1)
    se_d = math.sqrt(var_d / float(n_clusters))
    df = n_clusters - 1
    if se_d > 0.0:
        t_stat = mean_d / se_d
        p_t = student_t_pvalue_two_sided(t_stat, df)
        tcrit = student_t_crit(df, alpha=0.05)
        t_lo = max(-1.0, mean_d - tcrit * se_d)
        t_hi = min(1.0, mean_d + tcrit * se_d)
    else:
        t_stat = 0.0
        p_t = 1.0
        t_lo = mean_d
        t_hi = mean_d

    sum_na = float(sum(na))
    sum_nb = float(sum(nb))
    ratio_diff = (float(sum(ka)) / sum_na) - (float(sum(kb)) / sum_nb)

    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        bka = bna = bkb = bnb = 0.0
        for _ in range(n_clusters):
            idx = rng.randrange(n_clusters)
            bka += ka[idx]
            bna += na[idx]
            bkb += kb[idx]
            bnb += nb[idx]
        boots.append((bka / bna) - (bkb / bnb))
    boots.sort()
    b_lo = boots[int(0.025 * n_boot)]
    b_hi = boots[min(n_boot - 1, int(0.975 * n_boot))]

    # Two-sided paired sign-flip permutation test on paper-level differences
    obs = abs(mean_d)
    if obs <= 1e-15:
        p_perm = 1.0
    else:
        ge = 0
        for _ in range(n_perm):
            s = sum(d if rng.getrandbits(1) else -d for d in diffs) / float(n_clusters)
            if abs(s) >= obs - 1e-15:
                ge += 1
        p_perm = float(ge + 1) / float(n_perm + 1)

    pw = sum(1 for d in diffs if d > 1e-12)
    pl = sum(1 for d in diffs if d < -1e-12)
    pt = n_clusters - pw - pl

    return {
        "n_papers": n_clusters,
        "ratio_diff_a_minus_b": round(ratio_diff, 4),
        "macro_paper_diff_a_minus_b": round(mean_d, 4),
        "paper_wins": pw,
        "paper_ties": pt,
        "paper_losses": pl,
        "cluster_se": round(se_d, 5),
        "t_stat": round(t_stat, 4),
        "df": df,
        "cluster_t_ci95": [round(t_lo, 4), round(t_hi, 4)],
        "cluster_bootstrap_ci95": [round(b_lo, 4), round(b_hi, 4)],
        "paired_t_p": float(f"{p_t:.6g}"),
        "sign_flip_perm_p": float(f"{p_perm:.6g}"),
    }


def setup_model_tokens(setup: LlmScoringSetup) -> set[str]:
    text = " ".join(
        f"{j.model_info.name} {j.model_info.id or ''} {j.served_model_id or ''}"
        for j in setup.judges
    )
    return extract_model_tokens(text, strip_code_conflicts=False)


def _pair_similarity(g: GoldSetupRow, p: LlmScoringSetup) -> float:
    """Deterministic similarity score (float64) for 1-to-1 bipartite setup matching."""
    score = 0.0
    p_mods = setup_model_tokens(p)
    g_mods = set(g.models_pdf_only)
    if g_mods and p_mods:
        inter = len(g_mods & p_mods)
        union = len(g_mods | p_mods)
        score += 4.0 * (inter / float(union))
    if p.labeling_type in g.labeling_set:
        score += 2.0
    if (p.rubric.has_rubric in ("yes", "partial")) == (g.uses_rubric == "yes"):
        score += 0.5
    if ("yes" if p.is_multi_model_jury else "no") == g.is_jury_strict:
        score += 0.5
    if ("yes" if p.expert_baseline.status == "reported" else "no") == g.has_human_baseline:
        score += 0.5
    # Lexical overlap between task_description and gold use description
    g_words = set(re.findall(r"[a-z]{4,}", g.raw.get("What is the judge being used for?", "").lower()))
    p_words = set(re.findall(r"[a-z]{4,}", f"{p.task_description} {p.setup_id}".lower()))
    if g_words and p_words:
        score += 2.0 * (len(g_words & p_words) / float(len(g_words | p_words)))
    return float(score)


def match_setups_bipartite(
    gold_rows: list[GoldSetupRow], pred_setups: list[LlmScoringSetup]
) -> list[tuple[int, int, float]]:
    """Exact maximum-weight 1-to-1 bipartite matching between gold rows and predicted setups.

    Returns list of (gold_idx, pred_idx, similarity_score). Uses exact permutation search for small
    min(m, n) <= 8 (all papers in the 47-paper sheet have m <= 5) and greedy fallback only if larger.
    """
    m, n = len(gold_rows), len(pred_setups)
    if m == 0 or n == 0:
        return []
    weights = [[_pair_similarity(gold_rows[i], pred_setups[j]) for j in range(n)] for i in range(m)]
    k = min(m, n)
    if k <= 7 and max(m, n) <= 10:
        best_sum = -1.0
        best_pairs: list[tuple[int, int, float]] = []
        if m <= n:
            for perm in itertools.permutations(range(n), m):
                s = sum(weights[i][perm[i]] for i in range(m))
                if not math.isfinite(s):
                    raise ValueError("Non-finite bipartite matching weight")
                if s > best_sum:
                    best_sum = s
                    best_pairs = [(i, perm[i], weights[i][perm[i]]) for i in range(m)]
        else:
            for perm in itertools.permutations(range(m), n):
                s = sum(weights[perm[j]][j] for j in range(n))
                if not math.isfinite(s):
                    raise ValueError("Non-finite bipartite matching weight")
                if s > best_sum:
                    best_sum = s
                    best_pairs = [(perm[j], j, weights[perm[j]][j]) for j in range(n)]
        return sorted(best_pairs, key=lambda x: x[0])

    # Fallback greedy descending weight
    all_edges = [(weights[i][j], i, j) for i in range(m) for j in range(n)]
    all_edges.sort(reverse=True)
    used_g: set[int] = set()
    used_p: set[int] = set()
    out: list[tuple[int, int, float]] = []
    for w, i, j in all_edges:
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            out.append((i, j, w))
    return sorted(out, key=lambda x: x[0])


def _match_quote_in_text(quote: str, haystack: str) -> str | None:
    """Return match mode ('exact_whitespace' | 'layout_compact') or None if unsupported.

    Handles PDF extraction artifacts like line-break hyphenation ('single-\\ncall') and
    missing spaces around LaTeX \\texttt{} spans ('forpass,fail, orinsufficientwith'),
    while requiring >=24 alphanumeric chars for compact matching to prevent spurious hits.
    """
    q_norm = re.sub(r"\s+", " ", quote).strip().lower()
    h_norm = re.sub(r"\s+", " ", haystack).strip().lower()
    if q_norm and q_norm in h_norm:
        return "exact_whitespace"
    q_compact = re.sub(r"[^a-z0-9]+", "", q_norm)
    if len(q_compact) >= 24:
        h_compact = re.sub(r"[^a-z0-9]+", "", h_norm)
        if q_compact in h_compact:
            return "layout_compact"
    return None


def _parse_page_from_location(location: str) -> int | None:
    m = re.search(r"\b(?:page|p\.?)\s*(\d+)\b", location or "", re.IGNORECASE)
    return int(m.group(1)) if m else None


def verify_evidence_spans(
    rec: EveryJuryEverPaperRecord, page_texts: dict[int, str]
) -> dict[str, Any]:
    """Deterministically verify every EvidenceSpan quote against frozen PDF page text."""
    full_text = " ".join(page_texts[p] for p in sorted(page_texts))

    n_total = len(rec.evidence)
    n_on_page = 0
    n_in_doc = 0
    n_exact = 0
    details: list[dict[str, Any]] = []

    for ev in rec.evidence:
        cited_page = ev.page_number or _parse_page_from_location(ev.location)
        if ev.page_number is None and cited_page is not None:
            ev.page_number = cited_page
        page_mode: str | None = None
        if cited_page is not None and cited_page in page_texts:
            page_mode = _match_quote_in_text(ev.quote, page_texts[cited_page])
        doc_mode = page_mode or _match_quote_in_text(ev.quote, full_text)
        page_ok = page_mode is not None
        doc_ok = doc_mode is not None
        ev.quote_verified = doc_ok
        if page_ok:
            n_on_page += 1
        if doc_ok:
            n_in_doc += 1
        if doc_mode == "exact_whitespace":
            n_exact += 1
        details.append({
            "field": ev.field,
            "page_number": cited_page,
            "match_mode": doc_mode or "unverified",
            "verified_on_cited_page": page_ok,
            "verified_anywhere_in_doc": doc_ok,
        })

    return {
        "n_spans": n_total,
        "n_verified_on_page": n_on_page,
        "n_verified_in_doc": n_in_doc,
        "n_exact_whitespace": n_exact,
        "page_verify_rate": (n_on_page / float(n_total)) if n_total else None,
        "doc_verify_rate": (n_in_doc / float(n_total)) if n_total else None,
        "details": details,
    }


def evaluate_setup_pair(
    g: GoldSetupRow,
    s: LlmScoringSetup,
    rec_paper_type: str,
    *,
    pdf_only_mode: bool = True,
) -> dict[str, dict[str, Any]]:
    """Evaluate one matched (gold_row, predicted_setup) pair across all core fields.

    Key fixes from Part-1 audit:
    - Strict `paper_type` scoring (NO free credit for emitting 'both' on single-type papers!).
    - Separate `is_jury_strict` (Dec 9 multi-model definition) and `is_jury_broad` (sheet convention).
    - Separate `judge_models` Precision, Recall, AND F1 on the matched setup (not pooled paper-wide!).
    - Marks code-only cells cleanly so PDF-only evaluation never conflates code-only gaps with extractor error.
    """
    checks: dict[str, dict[str, Any]] = {}

    def add(
        field: str,
        gold_val: str,
        pred_val: str,
        match: bool | None,
        *,
        code_sourced: bool = False,
        gold_raw: str = "",
    ) -> None:
        checks[field] = {
            "gold": gold_val,
            "pred": pred_val,
            "match": match,
            "code_sourced": code_sourced,
            "gold_raw": gold_raw[:160],
        }

    # 1. paper_type (strict exact match; no free credit for always predicting 'both'!)
    g_pt = g.paper_type
    p_pt = rec_paper_type
    add(
        "paper_type",
        g_pt,
        p_pt,
        None if g_pt in ("missing", "other") else (p_pt == g_pt),
        gold_raw=g.raw.get("Paper type (Meta-eval / Application / Other)", ""),
    )

    # 2. labeling_type (accepts any label in gold's explicit composite set, e.g. absolute->pairwise)
    g_lab_prim = g.labeling_primary
    p_lab = s.labeling_type
    add(
        "labeling_type",
        g_lab_prim,
        p_lab,
        None if g_lab_prim == "missing" else (p_lab in g.labeling_set),
        code_sourced="labeling_type" in g.code_sourced_fields,
        gold_raw=g.raw.get("Labeling type (pairwise; absolute score; binary; other)", ""),
    )
    checks["labeling_type"]["gold_acceptable_set"] = sorted(g.labeling_set)

    # 3a. is_jury_strict (Dec 9 definition: >=2 distinct models aggregated)
    p_jury_strict = "yes" if s.is_multi_model_jury else "no"
    add(
        "is_jury_strict",
        g.is_jury_strict,
        p_jury_strict,
        None if g.is_jury_strict in ("missing", "unclear") else (p_jury_strict == g.is_jury_strict),
        gold_raw=g.raw.get("Is jury?", ""),
    )

    # 3b. is_jury_broad (sheet convention: multi-model OR same-model multi-call aggregation)
    p_jury_broad = "yes" if (s.is_multi_model_jury or s.uses_multi_call_aggregation) else "no"
    add(
        "is_jury_broad",
        g.is_jury_broad,
        p_jury_broad,
        None if g.is_jury_broad in ("missing", "unclear") else (p_jury_broad == g.is_jury_broad),
        gold_raw=g.raw.get("Is jury?", ""),
    )

    # 4. uses_examples
    p_ex = "yes" if s.shared_input_prompt.uses_few_shot_examples in ("yes", "mixed") else s.shared_input_prompt.uses_few_shot_examples
    add(
        "uses_examples",
        g.uses_examples,
        p_ex,
        None if g.uses_examples in ("missing", "unclear", "other") else (p_ex == g.uses_examples),
        code_sourced="uses_examples" in g.code_sourced_fields,
        gold_raw=g.raw.get("Uses examples?", ""),
    )

    # 5. uses_reference_answers
    p_ref = "yes" if s.shared_input_prompt.uses_reference_answers in ("yes", "partial") else s.shared_input_prompt.uses_reference_answers
    add(
        "uses_reference_answers",
        g.uses_reference_answers,
        p_ref,
        None if g.uses_reference_answers in ("missing", "unclear", "other") else (p_ref == g.uses_reference_answers),
        code_sourced="uses_reference_answers" in g.code_sourced_fields,
        gold_raw=g.raw.get("Uses reference answers?", ""),
    )

    # 6. uses_rubric
    p_rub = "yes" if s.rubric.has_rubric in ("yes", "partial") else s.rubric.has_rubric
    add(
        "uses_rubric",
        g.uses_rubric,
        p_rub,
        None if g.uses_rubric in ("missing", "unclear", "other") else (p_rub == g.uses_rubric),
        code_sourced="uses_rubric" in g.code_sourced_fields,
        gold_raw=g.raw.get("Uses rubric?", ""),
    )

    # 7. has_validation
    p_val = "yes" if s.validation.has_validation in ("yes", "indirect_only") else s.validation.has_validation
    add(
        "has_validation",
        g.has_validation,
        p_val,
        None if g.has_validation in ("missing", "unclear", "other") else (p_val == g.has_validation),
        gold_raw=g.raw.get("Has validation?", ""),
    )

    # 8. has_human_baseline
    p_hum = "yes" if s.expert_baseline.status == "reported" else "no"
    add(
        "has_human_baseline",
        g.has_human_baseline,
        p_hum,
        None if g.has_human_baseline in ("missing", "unclear", "other") else (p_hum == g.has_human_baseline),
        gold_raw=g.raw.get("Has human baseline?", ""),
    )

    # 9. has_automatic_baseline
    p_auto = "yes" if s.automatic_baseline.status == "reported" else "no"
    add(
        "has_automatic_baseline",
        g.has_automatic_baseline,
        p_auto,
        None if g.has_automatic_baseline in ("missing", "unclear", "other") else (p_auto == g.has_automatic_baseline),
        gold_raw=g.raw.get("Has automatic baseline?", ""),
    )

    # 10. rationale (PDF-only mode excludes code-only rationales from extractor error!)
    g_rat = g.rationale_pdf_only if pdf_only_mode else g.rationale_all
    p_rat = s.shared_input_prompt.rationale
    add(
        "rationale",
        g_rat,
        p_rat,
        None if g_rat in ("missing", "code_only") else (p_rat == g_rat),
        code_sourced="rationale" in g.code_sourced_fields or g.rationale_pdf_only == "code_only",
        gold_raw=g.raw.get("Output format", ""),
    )

    # 11. judge_model precision / recall / F1 (on THIS matched setup only — prevents hallucinated-list cheating!)
    g_models = set(g.models_pdf_only if pdf_only_mode else g.models_all)
    p_models = setup_model_tokens(s)
    if g_models:
        tp = len(g_models & p_models)
        prec = float(tp) / float(len(p_models)) if p_models else 0.0
        rec = float(tp) / float(len(g_models))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        model_exact = f1 >= 0.5
    else:
        prec = rec = f1 = float("nan")
        model_exact = None
    checks["judge_models"] = {
        "gold": ", ".join(sorted(g_models)) or "none",
        "pred": ", ".join(sorted(p_models)) or "none",
        "match": model_exact,
        "precision": None if math.isnan(prec) else round(prec, 4),
        "recall": None if math.isnan(rec) else round(rec, 4),
        "f1": None if math.isnan(f1) else round(f1, 4),
        "code_sourced": "judge_models" in g.code_sourced_fields,
        "gold_raw": g.raw.get("Model(s)", "")[:160],
    }

    return checks


def evaluate_paper_full(
    gold_rows: list[GoldSetupRow],
    rec: EveryJuryEverPaperRecord,
    page_texts: dict[int, str] | None = None,
    *,
    pdf_only_mode: bool = True,
) -> dict[str, Any]:
    """Full paper evaluation using exact 1-to-1 bipartite matching + setup P/R/F1 + quote verification."""
    matches = match_setups_bipartite(gold_rows, rec.llm_scoring_setups)
    n_gold = len(gold_rows)
    n_pred = len(rec.llm_scoring_setups)
    # Count a setup match as detected if similarity >= 1.5 (some genuine overlap in model/labeling/task)
    n_matched_valid = sum(1 for _, _, w in matches if w >= 1.5)
    setup_prec = float(n_matched_valid) / float(n_pred) if n_pred > 0 else 0.0
    setup_rec = float(n_matched_valid) / float(n_gold) if n_gold > 0 else 0.0
    setup_f1 = (2.0 * setup_prec * setup_rec / (setup_prec + setup_rec)) if (setup_prec + setup_rec) > 0.0 else 0.0

    matched_evals: list[dict[str, Any]] = []
    for g_idx, p_idx, sim in matches:
        g = gold_rows[g_idx]
        p = rec.llm_scoring_setups[p_idx]
        checks = evaluate_setup_pair(g, p, rec.paper_type, pdf_only_mode=pdf_only_mode)
        matched_evals.append({
            "gold_row_index": g_idx,
            "pred_setup_index": p_idx,
            "pred_setup_id": p.setup_id,
            "match_similarity": round(sim, 4),
            "checks": checks,
        })

    # Primary paper-level eval ALWAYS targets gold_rows[0] for identical N across all models!
    primary_eval = next((m for m in matched_evals if m["gold_row_index"] == 0), None)
    primary_fallback_used = False
    if primary_eval is None and gold_rows and rec.llm_scoring_setups:
        # Fallback if 1-to-1 matching paired fewer predicted setups to a non-zero gold row:
        # score gold_rows[0] against its highest-similarity predicted setup and log fallback explicitly!
        primary_fallback_used = True
        best_p_idx = max(
            range(len(rec.llm_scoring_setups)),
            key=lambda j: _pair_similarity(gold_rows[0], rec.llm_scoring_setups[j]),
        )
        primary_checks = evaluate_setup_pair(
            gold_rows[0], rec.llm_scoring_setups[best_p_idx], rec.paper_type, pdf_only_mode=pdf_only_mode
        )
    else:
        primary_checks = primary_eval["checks"] if primary_eval else {}

    matched_gold_indices = {m["gold_row_index"] for m in matched_evals}
    unmatched_gold_indices = [i for i in range(n_gold) if i not in matched_gold_indices]
    quote_audit = verify_evidence_spans(rec, page_texts) if page_texts is not None else None

    return {
        "paper_id": f"P{gold_rows[0].paper_id}",
        "title": gold_rows[0].title,
        "annotator": gold_rows[0].annotator,
        "n_gold_setups": n_gold,
        "n_pred_setups": n_pred,
        "n_matched_valid": n_matched_valid,
        "primary_fallback_used": primary_fallback_used,
        "unmatched_gold_indices": unmatched_gold_indices,
        "setup_precision": round(setup_prec, 4),
        "setup_recall": round(setup_rec, 4),
        "setup_f1": round(setup_f1, 4),
        "primary_checks": primary_checks,
        "all_matched_setups": matched_evals,
        "evidence_verification": quote_audit,
    }
