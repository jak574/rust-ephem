from typing import TypeAlias

import numpy as np
import numpy.typing as npt

FloatArray: TypeAlias = npt.NDArray[np.float64]

def radec_to_unit_vector(
    ra_deg: npt.ArrayLike, dec_deg: npt.ArrayLike
) -> FloatArray: ...
def unit_vector_to_radec(vectors: npt.ArrayLike) -> tuple[FloatArray, FloatArray]: ...
def angular_separation(
    ra1_deg: npt.ArrayLike,
    dec1_deg: npt.ArrayLike,
    ra2_deg: npt.ArrayLike,
    dec2_deg: npt.ArrayLike,
) -> FloatArray: ...
def position_angle(
    ra1_deg: npt.ArrayLike,
    dec1_deg: npt.ArrayLike,
    ra2_deg: npt.ArrayLike,
    dec2_deg: npt.ArrayLike,
) -> FloatArray: ...
def attitude_matrix(
    ra_deg: npt.ArrayLike, dec_deg: npt.ArrayLike, roll_deg: npt.ArrayLike
) -> FloatArray: ...
def attitude_from_matrix(
    matrix: npt.ArrayLike,
) -> tuple[FloatArray, FloatArray, FloatArray]: ...
