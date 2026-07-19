import numpy as np
import pytest

from lerobot_policy_hiw500_dit.open_loop.metrics import compute_metrics


def test_physical_metrics() -> None:
    pred = np.zeros((3, 21), np.float32)
    gt = np.ones((3, 21), np.float32)
    result = compute_metrics(pred, gt)
    assert result["action_l1_phys"] == pytest.approx(1.0)
    assert result["action_mse_phys"] == pytest.approx(1.0)
    assert result["by_block"]["gripper"]["l1"] == pytest.approx(1.0)


@pytest.mark.parametrize("shape", [(0, 21), (2, 20), (2, 22)])
def test_rejects_invalid_shape(shape) -> None:
    with pytest.raises(ValueError, match="N,21"):
        compute_metrics(np.zeros(shape), np.zeros(shape))


def test_rejects_non_finite() -> None:
    pred = np.zeros((2, 21))
    pred[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        compute_metrics(pred, np.zeros((2, 21)))
