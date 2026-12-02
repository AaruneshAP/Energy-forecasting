import numpy as np
import pytest

from energy_forecast import metrics


def test_mase_scale_and_mase():
    # |2-1|, |6-3| -> mean 2
    assert metrics.mase_scale([1, 3, 2, 6], m=2) == pytest.approx(2.0)
    # errors 1, 0, 2 -> MAE 1; scale 2 -> 0.5
    assert metrics.mase([10, 12, 14], [11, 12, 12], 2.0) == pytest.approx(0.5)
    # per-hour scale: |e|/s = 1/1, 2/4 -> mean 0.75
    assert metrics.mase([10, 10], [11, 12], [1.0, 4.0]) == pytest.approx(0.75)


def test_mase_scale_skips_nan_pairs_and_rejects_short_history():
    assert metrics.mase_scale([1, np.nan, 3, 6], m=1) == pytest.approx(3.0)  # only |6-3| is usable
    with pytest.raises(ValueError):
        metrics.mase_scale([1, 2], m=2)


def test_pinball_hand_checked():
    # y=10, q=8, tau=.9 -> e=2 -> 0.9*2 = 1.8 ; q=12 -> e=-2 -> (0.9-1)*-2 = 0.2
    assert metrics.pinball_loss([10], [8], 0.9) == pytest.approx(1.8)
    assert metrics.pinball_loss([10], [12], 0.9) == pytest.approx(0.2)
    q = {0.1: [8], 0.5: [10], 0.9: [12]}  # 0.2, 0, 0.2
    assert metrics.avg_pinball([10], q) == pytest.approx(0.4 / 3)


def test_crps_weights_and_point_forecast_equals_mae():
    w = metrics.crps_weights([0.05, 0.1, 0.5, 0.9, 0.95])
    assert list(w.values()) == pytest.approx([0.075, 0.225, 0.4, 0.225, 0.075])
    assert sum(w.values()) == pytest.approx(1.0)
    y, f = np.array([10.0, 20.0]), np.array([8.0, 23.0])
    q = {t: f for t in (0.05, 0.1, 0.5, 0.9, 0.95)}
    assert metrics.crps_quantile(y, q) == pytest.approx(np.abs(y - f).mean())  # (2+3)/2


def test_crps_quantile_hand_checked():
    # levels .1,.5,.9 -> weights .3,.4,.3 ; pinballs 0.2, 0, 0.2 -> 2*(.3*.2 + .3*.2) = 0.24
    assert metrics.crps_quantile([10], {0.1: [8], 0.5: [10], 0.9: [12]}) == pytest.approx(0.24)


def test_coverage_hand_checked():
    # inside: yes, no (2 < 3), yes (closed bounds), no (4 < 5)
    assert metrics.coverage([1, 2, 3, 4], [0, 3, 3, 5], [2, 4, 3, 6]) == pytest.approx(0.5)
