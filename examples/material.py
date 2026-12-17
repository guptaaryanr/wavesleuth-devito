"""Check the standalone demo's 2 × 3 field through the optional Python binding."""

import numpy as np

import wavesleuth_native
from wavesleuth_devito.backends import squared_slowness


def main() -> None:
    velocity = np.array([[1, 1.5, 2], [2.5, 3, 4]], dtype=np.float32)
    velocity.flags.writeable = False
    actual = squared_slowness(velocity, backend="native")
    np.testing.assert_array_equal(actual, squared_slowness(velocity, backend="numpy"))
    print(f"backend={wavesleuth_native.backend} nx={actual.shape[0]} nz={actual.shape[1]}")
    print("ix iz velocity squared_slowness")
    for ix, iz in np.ndindex(actual.shape):
        print(ix, iz, f"{velocity[ix, iz]:.9g}", f"{actual[ix, iz]:.9g}")


if __name__ == "__main__":
    main()
