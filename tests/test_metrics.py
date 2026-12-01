"""The metric code must reproduce the manuscript's testing-phase columns from its
own confusion matrices (Fig. 4 -> Table 3, Fig. 6 -> Table 4)."""
import numpy as np
import pytest

from tgmf_acac.metrics import evaluate, metrics_from_confusion


def build(cells: str) -> np.ndarray:
    """cells: one 'actual: predicted=count ...' entry per row (1-based ids)."""
    cm = np.zeros((20, 20), dtype=int)
    for line in cells.strip().splitlines():
        actual, entries = line.split(":")
        for entry in entries.split():
            predicted, count = entry.split("=")
            cm[int(actual) - 1, int(predicted) - 1] = int(count)
    return cm


FIG4 = build("""
1: 1=1
2: 2=4 9=1 10=1
3: 3=3
4: 4=2
5: 5=3 18=1
6: 6=2 14=1
7: 2=1 7=2
8: 8=2
9: 9=2
10: 12=1
11: 8=1 11=1 19=1
12: 3=1 12=3
13: 13=5
14: 3=1 7=1 8=1 14=1
15: 6=1 15=5
16: 16=3
17: 7=1 15=1 17=2
18: 4=1 6=1 18=1
19: 2=1
20: 20=1
""")

FIG6 = build("""
1: 1=4 14=1
2: 2=5
3: 3=3
4: 4=1 18=1
5: 5=4
6: 6=3 11=1
7: 7=5
8: 8=5 15=1
9: 9=5 20=1
10: 6=2 7=1 10=2
11: 11=8
12: 8=1 12=4
13: 7=1 13=3
14: 18=1
15: 6=1 15=3
16: 11=1 16=2
17: 17=4 18=1
18: 4=1 8=1 18=3
19: 16=1 17=1 19=4
20: 11=1 20=4
""")


@pytest.mark.parametrize(
    "cm, n, expected",
    [
        (FIG4, 61, (97.05, 68.42, 68.75, 65.83, 83.60, 65.76)),
        (FIG6, 91, (97.91, 78.36, 74.75, 75.11, 86.82, 74.80)),
    ],
)
def test_reproduces_manuscript_tables(cm, n, expected):
    assert cm.sum() == n
    got = metrics_from_confusion(cm)
    keys = ("accuracy", "precision", "recall", "f_score", "auroc", "mcc")
    for key, value in zip(keys, expected):
        assert got[key] == pytest.approx(value, abs=0.006), key


def test_perfect_predictions():
    y = np.repeat(np.arange(20), 3)
    results, cm = evaluate(y, y, 20)
    assert cm.trace() == 60
    assert all(value == pytest.approx(100.0) for value in results.values())
