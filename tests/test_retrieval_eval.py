import json

import pytest

from eval.retrieval_eval import OUT, auroc


@pytest.mark.parametrize(
    "present, absent, expected",
    [
        ([2], [1], 1),
        ([1], [2], 0),
        ([0.5], [0.5], 0.5),
        ([3, 1], [1, 2], 0.625),
        ([1, 3], [2, 1], 0.625),
        ([1, 1], [1, 1, 1], 0.5),
    ],
)
def test_auroc(present, absent, expected):
    assert auroc(present, absent) == expected


@pytest.mark.parametrize("present, absent", [([], [1]), ([1], []), ([float("nan")], [1])])
def test_auroc_rejects_invalid_inputs(present, absent):
    with pytest.raises(ValueError):
        auroc(present, absent)


def test_published_abstention_signal():
    report = json.loads((OUT / "cuad_retrieval.json").read_text())
    scores = json.loads((OUT / "cuad_retrieval_scores.json").read_text())
    pos, neg = scores["present"], scores["absent"]
    assert len(pos) == report["answerable_questions"]
    assert len(neg) == report["absent_questions"]
    signal = report["abstention_signal"]
    threshold = signal["threshold"]
    assert round(auroc(pos, neg), 4) == signal["auroc_top_rerank_score"]
    assert round(sum(p >= threshold for p in pos) / len(pos), 4) == signal["present_kept"]
    assert round(sum(n < threshold for n in neg) / len(neg), 4) == signal["absent_flagged"]


def test_auroc_matches_explicit_pair_comparisons():
    pos = [-3, 0, 0, 2, 2, 5]
    neg = [-3, -3, 0, 2, 7]
    points = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    expected = points / (len(pos) * len(neg))
    assert auroc(pos, neg) == pytest.approx(expected)
