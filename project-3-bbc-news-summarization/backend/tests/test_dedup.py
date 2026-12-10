import numpy as np

from app.core.dedup import select_top_n


def _unit(*rows):
    a = np.array(rows, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def test_duplicate_is_skipped_and_order_is_chronological():
    emb = _unit([1, 0, 0], [0.99, 0.05, 0], [0, 1, 0], [0, 0, 1])
    scores = np.array([0.5, 0.9, 0.8, 0.7])      # sentence 1 is best but 0 is its near-duplicate
    sel = select_top_n(scores, emb, 4, 0.70)
    assert sel.selected == [1, 2, 3]              # chronological, duplicate (0) skipped
    assert 0 in sel.skipped and sel.skipped[0][0] == 1 and sel.skipped[0][1] > 0.7


def test_threshold_one_disables_dedup_and_n_is_clamped():
    emb = _unit([1, 0], [1, 0], [0, 1])
    scores = np.array([0.9, 0.8, 0.1])
    assert select_top_n(scores, emb, 2, 1.0).selected == [0, 1]
    assert select_top_n(scores, emb, 10, 1.0).selected == [0, 1, 2]


def test_may_return_fewer_than_n_when_everything_is_duplicate():
    emb = _unit([1, 0], [1, 0], [1, 0])
    assert select_top_n(np.array([3., 2., 1.]), emb, 3, 0.7).selected == [0]


def test_lower_threshold_is_stricter():
    emb = _unit([1, 0], [0.8, 0.6], [0, 1])       # cos(0,1) = 0.8
    scores = np.array([3., 2., 1.])
    assert select_top_n(scores, emb, 2, 0.9).selected == [0, 1]
    assert select_top_n(scores, emb, 2, 0.7).selected == [0, 2]
