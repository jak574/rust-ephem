"""Broadcasting, shape checks and CubeCL dispatch for the native helpers."""

import os

import numpy as np
import pytest

import rust_ephem as re


def test_single_direction_preserves_numpy_scalar_types() -> None:
    matrix = re.attitude_matrix(24, -15, 63)
    ra, dec, roll = re.attitude_from_matrix(matrix)
    assert ra.shape == roll.shape == ()
    assert isinstance(dec, np.float64)
    assert isinstance(re.unit_vector_to_radec(matrix[:, 0])[1], np.float64)


def test_strided_and_empty_inputs() -> None:
    ra = np.arange(20, dtype=np.float32).reshape(4, 5)[::-1, 1::2]
    dec = np.array([[10], [20], [30], [40]])
    matrices = re.attitude_matrix(ra_deg=ra, dec_deg=dec, roll_deg=[10, 50])
    assert matrices.shape == (4, 2, 3, 3)
    assert matrices.dtype == np.float64
    back = re.attitude_from_matrix(matrices[::-1, ::-1])
    np.testing.assert_allclose(back[0], ra[::-1, ::-1])
    np.testing.assert_allclose(back[1], np.broadcast_to(dec[::-1], ra.shape))
    np.testing.assert_allclose(back[2], np.broadcast_to([50, 10], ra.shape))
    vectors = matrices[..., 0]
    np.testing.assert_allclose(re.unit_vector_to_radec(vectors)[0], ra)
    empty = re.attitude_matrix(np.empty((0, 1)), 2, [0, 1])
    assert empty.shape == (0, 2, 3, 3)
    assert all(a.shape == (0, 2) for a in re.attitude_from_matrix(empty))


def test_invalid_shapes() -> None:
    with pytest.raises(ValueError, match="broadcast"):
        re.radec_to_unit_vector([1, 2], [1, 2, 3])
    with pytest.raises(ValueError, match="trailing dimensions"):
        re.unit_vector_to_radec(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="trailing dimensions"):
        re.attitude_from_matrix(np.zeros((9,)))


def test_gpu_threshold_uses_broadcast_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUST_EPHEM_GPU", "1")
    monkeypatch.setenv("RUST_EPHEM_CUBECL_BACKEND", "unknown")
    ra = np.zeros((1024, 1))
    assert re.radec_to_unit_vector(ra, np.zeros(127)).shape == (1024, 127, 3)
    with pytest.raises(
        RuntimeError, match="Unknown RUST_EPHEM_CUBECL_BACKEND|requires a build"
    ):
        re.radec_to_unit_vector(ra, np.zeros(128))


@pytest.mark.skipif(
    os.environ.get("RUST_EPHEM_GPU") not in {"1", "cubecl"},
    reason="requires CubeCL",
)
def test_cubecl_geometry_matches_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # More than a full tile, with a partial last workgroup.
    rng = np.random.default_rng(17)
    n = 262_151
    ra = rng.uniform(0, 360, n)
    dec = rng.uniform(-90, 90, n)
    roll = rng.uniform(0, 360, n)
    ra[:4] = [0, 360, 30, 210]
    dec[:4] = [90, -90, 40 + 1e-9, -40 + 1e-7]
    with monkeypatch.context() as cpu:
        cpu.delenv("RUST_EPHEM_GPU")
        vectors = re.radec_to_unit_vector(ra, dec)
        matrices = re.attitude_matrix(ra, dec, roll)
        angles = re.attitude_from_matrix(matrices)
        vectors[0] = [0, 0, 2]
        vectors[1] = [1, -1e-17, 0]
        coords = re.unit_vector_to_radec(vectors)
        separation = re.angular_separation(30, 40, ra, dec)
        pa = re.position_angle(30, 40, ra, dec)
    np.testing.assert_allclose(
        re.radec_to_unit_vector(ra, dec)[2:], vectors[2:], atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(
        re.attitude_matrix(ra, dec, roll), matrices, atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(
        re.attitude_from_matrix(matrices), angles, atol=1e-4, rtol=0
    )
    actual_coords = re.unit_vector_to_radec(vectors)
    np.testing.assert_allclose(actual_coords, coords, atol=1e-4, rtol=0)
    np.testing.assert_array_equal(actual_coords[0][:2], [0, 0])
    actual = re.angular_separation(30, 40, ra, dec)
    np.testing.assert_allclose(actual, separation, atol=1e-4, rtol=0)
    np.testing.assert_array_equal(actual[2:4], separation[2:4])
    actual_pa = re.position_angle(30, 40, ra, dec)
    np.testing.assert_allclose(actual_pa, pa, atol=1e-3, rtol=0)
    np.testing.assert_array_equal(actual_pa[2:4], pa[2:4])
