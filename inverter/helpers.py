# This file is part of Negative Inversion Processor.
#
# Negative Inversion Processor  is free software: you can redistribute it
# and/or modify it under the terms of the GNU General Public License as
# published by the Free Software Foundation, either version 3 of the License,
# or (at your option) any later version.
# 
# Negative Inversion Processor is distributed in the hope that it will be
# useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General
# Public License for more details.
# 
# You should have received a copy of the GNU General Public License along with
# Negative Inversion Processor. If not, see <https://www.gnu.org/licenses/>. 

import os
import sys
import colour
import numpy as np
from pathlib import Path


def get_resource_path(relative_path):
    """
    Get absolute path to resource, relative current executable.

    Required for exporting bundled binaries with PyInstaller and Nuitka.
    """
    if hasattr(sys, "_MEIPASS"):
        # PyInstaller onefile path
        base_path = sys._MEIPASS
    elif "__compiled__" in globals():
        # Nuitka path
        base_path = os.path.dirname(os.path.abspath(__file__))
    else:
        # standard interpreter fallback
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)


def determine_m43(filepath, raw):
    """
    Determine if RAW file is from a m43 sensor, and if it's a stacked hi-res
    file.

    This is important because m43 sensors seem more prone to mazing, and require
    specific demosaicing instructions when loaded. These adjustments have to
    be disabled for hi-res stacks however, making my job fun.
    """
    path = Path(filepath)
    suffix = path.suffix.lower()
    print(f"SUFFIX: {suffix}", file=sys.stderr)

    if suffix not in {".orf", ".ori", ".rw2"}:
        print("Suffix not in recognised m43 sensor suffix list.",
              file=sys.stderr)
        return False
    # ORIs are always backup standard-res raws
    if suffix == ".ori":
        return True

    # determine sensor margins
    # hi-res files should have their optical black margins stripped
    # basically: regular files show a raw w/h greater than their usable w/h
    # and hence also a left / top margin that will be greater than 0
    # this only seems to work correctly if prefaced with *not*?
    # does libraw pre-crop? I'm confused!
    return not (raw.sizes.raw_width > raw.sizes.width
                or raw.sizes.raw_height > raw.sizes.height
                or raw.sizes.left_margin > 0
                or raw.sizes.top_margin > 0)


def float_dtype(image_data: np.ndarray) -> np.dtype:
    """
    Helper function to avoid accidentally promoting float32 arrays to float64.
    By default, dtype=float seems to use float64 arrays in Numpy, leading to
    intense memory pressure!
    """
    if image_data.dtype == np.float64:
        return np.dtype(np.float64)
    return np.dtype(np.float32)


def build_mips(image_data: np.ndarray, min_edge: int = 512) -> list[np.ndarray]:
    """
    Build mipmaps for a given image.
    """
    mips = [image_data]
    while min(mips[-1].shape[:2]) >= min_edge:
        p = mips[-1]
        h2, w2 = p.shape[0] // 2, p.shape[1] // 2
        # 2x2 box filter
        mip = (p[0:h2 * 2:2, 0:w2 * 2:2] + p[0:h2 * 2:2, 1:w2 * 2:2] +
               p[1:h2 * 2:2, 0:w2 * 2:2] + p[1:h2 * 2:2, 1:w2 * 2:2]) * np.float32(0.25)
        mips.append(mip)
    return mips


def scale_rotate_primaries(primaries: np.ndarray,
                           whitepoint: np.ndarray,
                           inset: np.ndarray,
                           rotation: np.ndarray):
    """
    Scale / rotate RGB primaries (degrees) around white point (CIE XY).
    """
    scale = 1.0 - inset
    rot_rad = np.deg2rad(rotation)
    vectors = (primaries - whitepoint) * scale[:, np.newaxis]
    cos_t, sin_t = np.cos(rot_rad), np.sin(rot_rad)
    return np.column_stack([
        whitepoint[0] + vectors[:, 0] * cos_t - vectors[:, 1] * sin_t,
        whitepoint[1] + vectors[:, 0] * sin_t + vectors[:, 1] * cos_t
    ])


def generate_inset_outset_matrices(primaries: list | np.ndarray,
                                   whitepoint: list | np.ndarray,
                                   inset: list | np.ndarray,
                                   rotation: list | np.ndarray,
                                   inset_reversal: float = 0.0,
                                   rot_reversal: float = 0.0):
    """
    Generate a 3x3 inset / outset matrix pair based on primary
    purity / rotation, much like blender / darktable.

    Uses float32 to maintain pipeline compatibility (preventing memory blowups).
    """
    ps = np.asarray(primaries, dtype=np.float32)
    w = np.asarray(whitepoint, dtype=np.float32)
    i = np.asarray(inset, dtype=np.float32)
    r = np.asarray(rotation, dtype=np.float32)

    M_base = colour.normalised_primary_matrix(ps, w)
    M_base_inv = np.linalg.inv(M_base)

    ps_in = scale_rotate_primaries(ps, w, i, r)
    M_in = colour.normalised_primary_matrix(ps_in, w)
    inset_matrix = M_base_inv @ M_in

    r_in = i * inset_reversal
    r_rot = r * rot_reversal
    r_ps = scale_rotate_primaries(ps, w, r_in, r_rot)
    M_r = colour.normalised_primary_matrix(r_ps, w)
    outset_matrix = np.linalg.inv(M_r) @ M_base

    return inset_matrix, outset_matrix
