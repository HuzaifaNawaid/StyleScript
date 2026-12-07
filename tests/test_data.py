import pytest

pytestmark = pytest.mark.skip(reason="Module 1 not implemented yet")


def test_leakage_T01():
    """Writers disjoint across splits; refs from target's writer; target not in refs."""


def test_shapes_and_range():
    """refs [10,1,32,128], target [1,32,128], float32, values in [-1,1]."""


def test_eligible_labels():
    """is_target_eligible only for labels matching ^[a-z]{1,10}$ exactly, labels unchanged."""
