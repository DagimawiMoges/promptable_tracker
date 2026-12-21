"""postprocess() on synthetic tensors: no model needed."""
import torch

from app.detector import postprocess

HIGH, LOW = 5.0, -5.0  # logits; sigmoid(5) ~ 0.993, sigmoid(-5) ~ 0.007


def run(boxes, logits, W, H, threshold=0.5, nms_iou=0.3, rel_threshold=0.0):
    return postprocess(torch.tensor(logits), torch.tensor(boxes), W, H, threshold, nms_iou, rel_threshold)


def test_non_square_scales_by_max_side_on_both_axes() -> None:
    # 200x100 image: padded to 200x200, so y is also normalised by 200.
    # Box centred at (0.5, 0.25) with size (0.2, 0.1) -> x 80..120, y 40..60.
    xyxy, scores, labels, best = run([[0.5, 0.25, 0.2, 0.1]], [[HIGH]], W=200, H=100)
    assert xyxy.round().tolist() == [[80, 40, 120, 60]]
    assert labels.tolist() == [0]
    assert abs(best - scores[0].item()) < 1e-6


def test_portrait_image_scales_x_by_height() -> None:
    xyxy, *_ = run([[0.25, 0.5, 0.1, 0.2]], [[HIGH]], W=100, H=200)
    assert xyxy.round().tolist() == [[40, 80, 60, 120]]


def test_clamped_to_real_width_and_height() -> None:
    # Box reaching into the padded area below the real image and past the left edge.
    xyxy, *_ = run([[0.05, 0.45, 0.2, 0.3]], [[HIGH]], W=200, H=100)
    assert xyxy.round().tolist() == [[0, 60, 30, 100]]


def test_box_entirely_in_padding_is_dropped() -> None:
    # y from 120 to 160 on a 100-high image clamps to zero height.
    xyxy, scores, labels, best = run([[0.5, 0.7, 0.2, 0.2]], [[HIGH]], W=200, H=100)
    assert xyxy.shape == (0, 4)
    assert best > 0.99  # best score is still reported


def test_threshold_and_label_assignment() -> None:
    boxes = [[0.2, 0.2, 0.1, 0.1], [0.7, 0.3, 0.1, 0.1], [0.5, 0.4, 0.1, 0.1]]
    logits = [[HIGH, LOW], [LOW, 2.0], [LOW, LOW]]
    xyxy, scores, labels, best = run(boxes, logits, W=100, H=100)
    assert labels.tolist() == [0, 1]  # sorted by score, third box below threshold
    assert scores[0] > scores[1] > 0.5


def test_nms_removes_overlapping_duplicate_of_same_label() -> None:
    boxes = [[0.5, 0.5, 0.2, 0.2], [0.51, 0.5, 0.2, 0.2]]
    xyxy, scores, *_ = run(boxes, [[HIGH], [3.0]], W=100, H=100)
    assert len(xyxy) == 1 and scores[0] > 0.99


def test_nms_keeps_overlapping_boxes_with_different_labels() -> None:
    boxes = [[0.5, 0.5, 0.2, 0.2], [0.51, 0.5, 0.2, 0.2]]
    xyxy, *_ = run(boxes, [[HIGH, LOW], [LOW, 3.0]], W=100, H=100)
    assert len(xyxy) == 2


def test_relative_threshold_keeps_only_boxes_near_the_best() -> None:
    boxes = [[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]
    logits = [[0.0], [-0.1], [-3.0]]  # 0.50, 0.475, 0.047
    xyxy, scores, _, best = run(boxes, logits, W=100, H=100, threshold=0.0, rel_threshold=0.9)
    assert len(xyxy) == 2 and abs(best - 0.5) < 1e-6


def test_template_min_score_can_reject_everything() -> None:
    xyxy, _, _, best = run([[0.5, 0.5, 0.1, 0.1]], [[-3.0]], W=100, H=100, threshold=0.3, rel_threshold=0.9)
    assert len(xyxy) == 0 and best < 0.3


def test_min_score_zero_always_returns_best_match() -> None:
    xyxy, *_ = run([[0.5, 0.5, 0.1, 0.1]], [[-8.0]], W=100, H=100, threshold=0.0, rel_threshold=0.9)
    assert len(xyxy) == 1


def test_half_precision_input_is_accepted() -> None:
    xyxy, *_ = postprocess(
        torch.tensor([[HIGH]]).half(), torch.tensor([[0.5, 0.5, 0.2, 0.2]]).half(), 100, 100, 0.5, 0.3
    )
    assert xyxy.dtype == torch.float32 and len(xyxy) == 1
