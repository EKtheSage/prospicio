"""Comparison.table computes each summary and each metric's best model once
per call, and gives the rows the per-cell methods give (#1195)."""

import math

import prospicio.models as M
from prospicio.models import Comparison


def rows_by_methods(c):
    return [
        {
            "model": m,
            "metric": k,
            "mean": c.mean(m, k),
            "std_error": c.std_error(m, k),
            "difference_std_error": c.difference_std_error(m, k),
        }
        for m in c.models
        for k in c.metrics
    ]


def same(a, b):
    def key(v):
        return "nan" if isinstance(v, float) and math.isnan(v) else v

    return [{k: key(v) for k, v in r.items()} for r in a] == [
        {k: key(v) for k, v in r.items()} for r in b
    ]


def comparison(scores):
    models = sorted({m for m, _ in scores}, key=lambda m: int(m[1:]))
    metrics = sorted({k for _, k in scores})
    return Comparison(models, metrics, {key: list(v) for key, v in scores.items()})


def ten_models():
    scores = {}
    for i in range(10):
        scores[(f"m{i}", "mse")] = [1.0 + 0.1 * ((i * 7) % 10) + 0.01 * s * i for s in range(3)]
        scores[(f"m{i}", "mae")] = [2.0 - 0.05 * i + 0.3 * math.sin(i + s) for s in range(3)]
    return comparison(scores)


def test_the_table_matches_the_methods_row_for_row():
    c = ten_models()
    assert same(c.table(), rows_by_methods(c))
    assert [(r["model"], r["metric"]) for r in c.table()] == [
        (m, k) for m in c.models for k in c.metrics
    ]


def test_a_tie_goes_to_the_first_model():
    c = Comparison(["a", "b", "c"], ["mse"], {
        ("a", "mse"): [2.0, 2.0],
        ("b", "mse"): [1.0, 3.0],
        ("c", "mse"): [3.0, 1.0],
    })
    assert c.best("mse") == "a"
    rows = c.table()
    assert rows[0]["difference_std_error"] == 0.0
    assert rows[1]["difference_std_error"] > 0.0
    assert same(rows, rows_by_methods(c))


def test_one_split_gives_nan_standard_errors():
    c = Comparison(["a", "b"], ["mse"], {("a", "mse"): [2.0], ("b", "mse"): [1.0]})
    rows = c.table()
    assert [r["mean"] for r in rows] == [2.0, 1.0]
    assert all(math.isnan(r["std_error"]) for r in rows)
    assert all(math.isnan(r["difference_std_error"]) for r in rows)
    assert same(rows, rows_by_methods(c))


def test_a_changed_score_is_seen_by_the_next_call():
    c = Comparison(["a", "b"], ["mse"], {("a", "mse"): [1.0, 2.0], ("b", "mse"): [3.0, 5.0]})
    assert c.table()[0]["mean"] == 1.5
    c.split_scores[("a", "mse")] = [9.0, 8.0]
    rows = c.table()
    assert rows[0]["mean"] == 8.5
    assert rows[1]["difference_std_error"] == 0.0
    assert same(rows, rows_by_methods(c))


def test_no_models_gives_an_empty_table():
    assert Comparison([], ["loss"], {}).table() == []
    c = Comparison(["a"], ["loss"], {("a", "loss"): [1.0, 2.0]})
    c.models.clear()
    assert c.table() == []
    assert Comparison(["a"], [], {}).table() == []


def test_each_summary_and_winner_is_computed_once(monkeypatch):
    c = ten_models()
    calls = []
    real = M._mean_se
    monkeypatch.setattr(M, "_mean_se", lambda v: calls.append(1) or real(v))

    def no_search(self, metric):
        raise AssertionError("table searched for the best model")

    monkeypatch.setattr(Comparison, "best", no_search)
    rows = c.table()
    # One summary and one paired difference for each of the 20 cells.
    assert len(rows) == 20
    assert len(calls) == 40
