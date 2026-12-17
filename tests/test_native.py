"""Direct tests for the optional C++ extension, independent of Devito."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

pytestmark = pytest.mark.native


@pytest.fixture(scope="module")
def native():
    return pytest.importorskip("wavesleuth_native")


def test_native_field_layout_and_ownership(native) -> None:
    assert native.backend == "native"
    velocity = np.array([[1.0, 1.5, 2.0], [2.5, 3.0, 4.0]], dtype=np.float32)
    original = velocity.copy()
    velocity.flags.writeable = False
    owner = weakref.ref(velocity)

    result = native.squared_slowness(velocity)

    assert result.shape == (2, 3)
    assert result.dtype == np.float32
    assert result.flags.c_contiguous and result.flags.owndata and result.flags.writeable
    assert not np.shares_memory(velocity, result)
    np.testing.assert_array_equal(velocity, original)
    del velocity
    gc.collect()
    assert owner() is None
    np.testing.assert_array_equal(result, 1.0 / (original * original))


def test_native_float32_rounding_on_contiguous_offset_view(native) -> None:
    # Computing the square in float64 would change m by one ULP at 3.2.
    backing = np.array([[9.0], [3.2], [2.2]], dtype=np.float32)
    view = backing[1:]
    result = native.squared_slowness(view)
    expected = 1.0 / (view * view)
    view.fill(1.0)
    np.testing.assert_array_equal(result, expected)


def test_native_equivalent_float_dtype(native) -> None:
    # A distinct dtype object can describe the same native-endian storage.
    dtype = np.dtype("f4").newbyteorder("=")
    field = np.full((2, 3), 2.0, dtype=dtype)
    np.testing.assert_array_equal(native.squared_slowness(field), 0.25)


@pytest.mark.parametrize("shape", [(), (6,), (2, 3, 1), (0, 3), (2, 0)])
def test_native_rejects_invalid_shape(native, shape) -> None:
    with pytest.raises(ValueError):
        native.squared_slowness(np.ones(shape, dtype=np.float32))


@pytest.mark.parametrize("dtype", [np.float64, np.int32, np.dtype(np.float32).newbyteorder("S")])
def test_native_rejects_dtype_conversion(native, dtype) -> None:
    with pytest.raises(TypeError):
        native.squared_slowness(np.ones((2, 3), dtype=dtype))


def test_native_rejects_implicit_array_conversion(native) -> None:
    with pytest.raises(TypeError):
        native.squared_slowness([[1.0, 2.0]])


def test_native_rejects_strided_and_unaligned_views(native) -> None:
    field = np.ones((2, 3), dtype=np.float32)
    storage = bytearray(field.nbytes + 1)
    unaligned = np.ndarray(field.shape, dtype=np.float32, buffer=storage, offset=1)
    unaligned.fill(1.0)
    assert unaligned.flags.c_contiguous and not unaligned.flags.aligned
    for view in (field.T, field[:, ::2], field[::-1], unaligned):
        with pytest.raises(ValueError):
            native.squared_slowness(view)


@pytest.mark.parametrize("invalid", [0.0, -1.0, np.nan, np.inf, 1e20, 1e-20, 1e-30])
def test_native_rejects_invalid_velocity_or_unrepresentable_result(native, invalid) -> None:
    velocity = np.array([[1.5, invalid]], dtype=np.float32)
    with pytest.raises(ValueError):
        native.squared_slowness(velocity)
