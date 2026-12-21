import pytest

from app.boxes import clamp_box, iou


def test_iou_identical() -> None:
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)


def test_iou_disjoint_and_touching() -> None:
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert iou([0, 0, 10, 10], [10, 0, 20, 10]) == 0.0  # shared edge only


def test_iou_partial() -> None:
    # intersection 5x10=50, union 100+100-50=150
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)


def test_iou_contained() -> None:
    assert iou([0, 0, 10, 10], [2, 2, 6, 6]) == pytest.approx(16 / 100)


def test_iou_degenerate_box() -> None:
    assert iou([5, 5, 5, 5], [0, 0, 10, 10]) == 0.0


def test_clamp_box_orders_rounds_and_clamps() -> None:
    assert clamp_box([50.6, 40.2, -5, 10], 40, 30) == [0, 10, 40, 30]
