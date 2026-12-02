"""Парный блочный бутстрэп для разностей метрик-отношений.

Две разные нулевые гипотезы, их нельзя смешивать:
  H0_weak   — равенство популяционных отношений (recall/precision).
              Её проверяет парный блочный бутстрэп: пул сохраняется
              целиком, счётчики суммируются в реплике, определённость
              проверяется после суммирования. Интервал валиден для H0_weak.
  H0_strong — обменяемость меток baseline/proposed ВНУТРИ блока.
              Только она делает валидным перестановочное p-значение.
              Из H0_weak H0_strong НЕ следует.

Правила бутстрэпа (H0_weak):
  - Единица пересэмплирования — блок; пара блоков пересэмплируется
    СОВМЕСТНО (парность сохраняется).
  - Исходный общий парный пул сохраняется ЦЕЛИКОМ: блоки не удаляются
    заранее, даже если у одного метода знаменатель нулевой.
  - Метрики в реплике — отношения объединённых сумм.
  - Определённость проверяется ПОСЛЕ суммирования; неопределённые
    реплики исключаются (общее правило для обоих методов), интервал
    помечается conditional=True.

Перестановочный тест (H0_strong): парный обмен меток внутри блоков
с пересчётом отношений объединённых сумм. По умолчанию помечается
как exploratory: H0_strong отдельно не обоснована, поэтому p-значение
НЕ используется как подтверждающий тест слабой гипотезы. Поле
"test_role": "exploratory" фиксирует это в отчёте.
"""

import numpy as np


def _agg_ratio(blocks, metric):
    """Отношение объединённых сумм или None, если знаменатель нулевой."""
    tp = sum(b["tp"] for b in blocks)
    fp = sum(b["fp"] for b in blocks)
    fn = sum(b["fn"] for b in blocks)
    if metric == "recall":
        den = tp + fn
        return tp / den if den > 0 else None
    if metric == "precision":
        den = tp + fp
        return tp / den if den > 0 else None
    raise ValueError(metric)


def _replicate_defined(rep_a, rep_b, metric):
    """Определённость в реплике — после суммирования, у ОБЕИХ конфигураций."""
    return (_agg_ratio(rep_a, metric) is not None
            and _agg_ratio(rep_b, metric) is not None)


def paired_block_bootstrap(blocks_a, blocks_b, metric, n_boot=2000,
                           seed=0, alpha=0.05):
    """Интервал для Δ = proposed − baseline. Валиден для H0_weak
    (равенство популяционных отношений)."""
    if len(blocks_a) != len(blocks_b):
        raise ValueError("blocks_a и blocks_b должны быть парными по длине")

    n_total = len(blocks_a)
    base = {"metric": metric, "test_role": "confirmatory_weak_h0",
            "null_model": "ratio-of-sums, paired block bootstrap"}
    if n_total == 0:
        return {**base, "status": "undefined",
                "reason": "пустой набор блоков",
                "n_blocks_total": 0, "n_blocks_used": 0,
                "point": None, "ci_low": None, "ci_high": None,
                "n_replicates_dropped": None, "conditional": None}

    point_a = _agg_ratio(blocks_a, metric)
    point_b = _agg_ratio(blocks_b, metric)
    if point_a is None or point_b is None:
        return {**base, "status": "undefined",
                "reason": "знаменатель метрики нулевой на полном пуле",
                "n_blocks_total": n_total, "n_blocks_used": n_total,
                "point": None, "ci_low": None, "ci_high": None,
                "n_replicates_dropped": None, "conditional": None}
    point = point_b - point_a

    rng = np.random.default_rng(seed)
    deltas = []
    dropped = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n_total, size=n_total)
        ra = [blocks_a[i] for i in idx]
        rb = [blocks_b[i] for i in idx]
        if not _replicate_defined(ra, rb, metric):
            dropped += 1
            continue
        deltas.append(_agg_ratio(rb, metric) - _agg_ratio(ra, metric))

    if not deltas:
        return {**base, "status": "undefined",
                "reason": "все реплики исключены (метрика не определена)",
                "n_blocks_total": n_total, "n_blocks_used": n_total,
                "point": point, "ci_low": None, "ci_high": None,
                "n_replicates_dropped": dropped, "conditional": None}

    lo = float(np.percentile(deltas, 100 * alpha / 2))
    hi = float(np.percentile(deltas, 100 * (1 - alpha / 2)))
    return {**base, "status": "ok", "point": float(point),
            "ci_low": lo, "ci_high": hi,
            "n_blocks_total": n_total, "n_blocks_used": n_total,
            "n_replicates_used": len(deltas),
            "n_replicates_dropped": dropped,
            "conditional": dropped > 0}


def signflip_pvalue(blocks_a, blocks_b, metric, n_perm=2000, seed=0):
    """Перестановочное p-значение для Δ (парный обмен меток внутри блоков).
    Валидно только при H0_strong (обменяемость внутри блока); из H0_weak
    она не следует. Поэтому по умолчанию test_role="exploratory":
    p-значение НЕ подтверждает слабую гипотезу."""
    base = {"metric": metric, "test_role": "exploratory",
            "null_model": "block sign-flip (H0_strong, not established)",
            "note": ("p-значение не является подтверждающим тестом H0_weak; "
                     "H0_strong (обменяемость внутри блока) отдельно "
                     "не обоснована")}
    n_total = len(blocks_a)
    if n_total == 0:
        return {**base, "status": "undefined", "p_value": None}
    point_a = _agg_ratio(blocks_a, metric)
    point_b = _agg_ratio(blocks_b, metric)
    if point_a is None or point_b is None:
        return {**base, "status": "undefined", "p_value": None}
    obs = point_b - point_a

    rng = np.random.default_rng(seed)
    cnt = 0
    n_ok = 0
    for _ in range(n_perm):
        flip = rng.integers(0, 2, size=n_total)
        ra, rb = [], []
        for i, (a, b) in enumerate(zip(blocks_a, blocks_b)):
            if flip[i]:
                ra.append(b); rb.append(a)
            else:
                ra.append(a); rb.append(b)
        if not _replicate_defined(ra, rb, metric):
            continue
        n_ok += 1
        d = _agg_ratio(rb, metric) - _agg_ratio(ra, metric)
        if abs(d) >= abs(obs):
            cnt += 1
    p = (cnt + 1) / (n_ok + 1) if n_ok else None
    return {**base, "status": "ok" if n_ok else "undefined",
            "p_value": p, "n_perm_used": n_ok}


# ---------- Исполняемые проверки правил ----------

def _check_ratio_of_sums_example():
    # baseline (1,0,0) и (0,0,1); proposed (1,0,0) и (0,1,1).
    # Полные Precision: baseline = 1, proposed = 0.5, Δ = -0.5.
    ba = [{"tp": 1, "fp": 0, "fn": 0}, {"tp": 0, "fp": 0, "fn": 1}]
    bb = [{"tp": 1, "fp": 0, "fn": 0}, {"tp": 0, "fp": 1, "fn": 1}]
    res = paired_block_bootstrap(ba, bb, "precision", n_boot=50, seed=0)
    assert res["status"] == "ok"
    assert res["n_blocks_used"] == 2, res["n_blocks_used"]
    assert abs(res["point"] - (-0.5)) < 1e-9, res["point"]
    return {"name": "ratio_of_sums_example", "ok": True,
            "point": res["point"], "n_blocks_used": res["n_blocks_used"]}


def _check_conditional_achievable():
    # conditional=True достижим: часть реплик даёт нулевой знаменатель.
    ba = [{"tp": 1, "fp": 0, "fn": 0}, {"tp": 0, "fp": 0, "fn": 1},
          {"tp": 0, "fp": 0, "fn": 1}]
    bb = [{"tp": 1, "fp": 0, "fn": 0}, {"tp": 0, "fp": 1, "fn": 1},
          {"tp": 0, "fp": 0, "fn": 1}]
    res = paired_block_bootstrap(ba, bb, "precision", n_boot=200, seed=0)
    assert res["status"] == "ok"
    assert res["n_replicates_dropped"] > 0, res["n_replicates_dropped"]
    assert res["conditional"] is True
    return {"name": "conditional_achievable", "ok": True,
            "dropped": res["n_replicates_dropped"],
            "conditional": res["conditional"]}


def _check_mixed_empty_nonempty():
    # Смесь пустых и непустых блоков: точечная оценка определена.
    # Полный пул: recall_a = 3/4, recall_b = 2/4, Δ = -0.25.
    ba = [{"tp": 0, "fp": 0, "fn": 0}, {"tp": 3, "fp": 1, "fn": 1}]
    bb = [{"tp": 0, "fp": 0, "fn": 0}, {"tp": 2, "fp": 1, "fn": 2}]
    res = paired_block_bootstrap(ba, bb, "recall", n_boot=100, seed=0)
    assert res["status"] == "ok"
    assert abs(res["point"] - (-0.25)) < 1e-9, res["point"]
    return {"name": "mixed_empty_nonempty", "ok": True, "point": res["point"]}


def _check_two_null_models_separated():
    # Бутстрэп и перестановочный тест помечают РАЗНЫЕ H0:
    # интервал — confirmatory_weak_h0, p-value — exploratory (H0_strong
    # не обоснована). Перестановочный тест не выдаётся за подтверждающий.
    ba = [{"tp": 1, "fp": 0, "fn": 0}, {"tp": 0, "fp": 1, "fn": 1}]
    bb = [{"tp": 1, "fp": 0, "fn": 0}, {"tp": 1, "fp": 0, "fn": 1}]
    ci = paired_block_bootstrap(ba, bb, "recall", n_boot=50, seed=0)
    pv = signflip_pvalue(ba, bb, "recall", n_perm=50, seed=0)
    assert ci["test_role"] == "confirmatory_weak_h0", ci
    assert pv["test_role"] == "exploratory", pv
    return {"name": "two_null_models_separated", "ok": True,
            "ci_role": ci["test_role"], "p_role": pv["test_role"]}


def _check_example_runs():
    a = _check_ratio_of_sums_example()
    b = _check_conditional_achievable()
    c = _check_mixed_empty_nonempty()
    d = _check_two_null_models_separated()
    return {"name": "stats_bootstrap_example", "ok": True,
            "n_blocks_used": None,
            "conditional": b["conditional"],
            "details": [a["name"], b["name"], c["name"], d["name"]]}


if __name__ == "__main__":
    print(_check_example_runs())