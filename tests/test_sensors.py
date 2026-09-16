import numpy as np
import pytest

from cec.interfaces import RAY_NAMES, SensorFrame
from cec.sensors import DistanceSensorAdapter, FEATURE_NAMES


def frame(*, distances=None, beacon=0.2, battery=0.75):
    return SensorFrame(
        time=0.0,
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        angular_velocity=np.zeros(3),
        acceleration=np.array([0.0, 0.0, 9.81]),
        velocity=np.zeros(3),
        distances=np.full(len(RAY_NAMES), 8.0) if distances is None else np.asarray(distances, dtype=float),
        battery=battery,
        beacon_strength=beacon,
    )


def test_sensor_adapter_emits_named_fixed_width_input_and_scalar_energy_beacon():
    adapter = DistanceSensorAdapter()
    distances = np.array([3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 1.0, 2.0])
    encoded = adapter.encode(frame(distances=distances), 0.05)

    assert encoded.names == FEATURE_NAMES
    assert encoded.values.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(encoded.values).all()
    np.testing.assert_allclose(encoded.values[:8], np.exp(-distances / 1.5))
    assert np.all(encoded.values[8:16] == 0.0)
    assert encoded.values[22] == pytest.approx(0.25)
    assert encoded.values[23] == pytest.approx(0.2)
    assert encoded.values[24] == pytest.approx(0.0)
    assert "beacon_x" not in encoded.names
    assert "beacon_y" not in encoded.names
    assert "beacon_z" not in encoded.names


def test_sensor_adapter_encodes_looming_and_scalar_beacon_change():
    adapter = DistanceSensorAdapter()
    before = np.full(len(RAY_NAMES), 8.0)
    adapter.encode(frame(distances=before, beacon=0.2), 0.1)

    after = before.copy()
    after[0] = 2.0
    encoded = adapter.encode(frame(distances=after, beacon=0.4), 0.1)

    assert encoded.values[8] == pytest.approx(1.0)
    assert np.all(encoded.values[9:16] == 0.0)
    assert encoded.values[23] == pytest.approx(0.4)
    assert encoded.values[24] == pytest.approx(1.0)


@pytest.mark.parametrize("dt", [0.0, -0.01, np.nan])
def test_sensor_adapter_rejects_nonpositive_or_nonfinite_dt(dt):
    with pytest.raises(ValueError):
        DistanceSensorAdapter().encode(frame(), dt)
