import numpy as np

from app.services.classifier import ranking


def test_top_p_includes_boundary_once_and_preserves_ties():
    order, sizes = ranking(
        np.array([[0.15, 0.65, 0.10, 0.05, 0.05], [0.05, 0.80, 0.05, 0.05, 0.05]]), 0.8
    )
    assert order[0].tolist() == [1, 0, 2, 3, 4]
    assert sizes.tolist() == [2, 1]
