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
import numpy as np
from functools import partial
from processing import chunk_row_step, convert_to_grayscale
from helpers import float_dtype, generate_inset_outset_matrices
from global_vars import (LUT_CACHE,
                         REC2020_WEIGHTS, REC709_WEIGHTS, SMPTE_C_WEIGHTS)
from scipy.ndimage import map_coordinates
from colour import (matrix_RGB_to_RGB, RGB_COLOURSPACES,
                    cctf_encoding, cctf_decoding,
                    read_LUT, models)


# create a custom gamma 2.4 Rec.709 colourspace for common LUTs
rec709_gamma24 = RGB_COLOURSPACES["ITU-R BT.709"].copy()
rec709_gamma24.name = "Gamma 2.4 Encoded Rec.709"
rec709_gamma24.cctf_encoding = partial(models.gamma_function, exponent=1 / 2.4)
rec709_gamma24.cctf_decoding = partial(models.gamma_function, exponent=2.4)
# register this globally for later recall
RGB_COLOURSPACES[rec709_gamma24.name] = rec709_gamma24


# define ACES tonemapping colourspaces
ACES_MAT_IN = np.array([
    [0.9465901, 0.0459193, 0.0074905],
    [0.0127789, 0.9828225, 0.0043986],
    [0.0152831, 0.0506650, 0.9340367]
])
ACES_MAT_OUT = np.array([
    [0.9691157, 0.0255455, 0.0053380],
    [0.0069938, 0.9806634, 0.0123411],
    [0.0047768, -0.0381346, 1.0333577]
])
# and AgX inset / outset
# determined programatically from blender defaults
# 'baked' here as two hard-coded matrices
# also found in Google's Filament:
# https://github.com/google/filament/blob/main/filament%2Fsrc%2FToneMapper.cpp
AGX_MAT_IN = np.array([
    [0.85662717, 0.09512124, 0.04825161],
    [0.13731897, 0.76124200, 0.10143904],
    [0.11189821, 0.07679942, 0.81130236]
])
AGX_MAT_OUT = np.array([
    [1.12710060, -0.11060664, -0.01649393],
    [-0.14132975, 1.15782370, -0.01649393],
    [-0.14132975, -0.11060664, 1.25193640]
])
# telecine and standard matrices
# pull transforms for BT.2020 and BT.709 from colour lib
BT2020 = RGB_COLOURSPACES["ITU-R BT.2020"]
BT601 = RGB_COLOURSPACES["SMPTE C"]
TELE_CT_IN = (BT601.matrix_XYZ_to_RGB @ BT2020.matrix_RGB_to_XYZ).T
TELE_CT_OUT = (BT2020.matrix_XYZ_to_RGB @ BT601.matrix_RGB_to_XYZ).T
TELE_INSET, TELE_OUTSET = generate_inset_outset_matrices(primaries=BT601.primaries,
                                                         whitepoint=BT601.whitepoint,
                                                         inset=[0.15, 0.15, 0.23],
                                                         rotation=[0.0, 3.0, 3.0],
                                                         inset_reversal=0.8,
                                                         rot_reversal=1.0)
TELE_MAT_IN = TELE_INSET.T
TELE_MAT_OUT = TELE_OUTSET.T
# minilab inset/outset matrices (in linear rec.2020)
STANDARD_MAT_IN, STANDARD_MAT_OUT = generate_inset_outset_matrices(primaries=BT2020.primaries,
                                                                   whitepoint=BT2020.whitepoint,
                                                                   inset=[0.15, 0.15, 0.32],
                                                                   rotation=[2.0, -1.0, -3.0],
                                                                   inset_reversal=0.15,
                                                                   rot_reversal=1.0)


def get_supported_colour_profiles():
    return sorted(RGB_COLOURSPACES.keys())


def transform_rgb_chunk(chunk, cs_i, cs_o, mat_T):
    working_dtype = float_dtype(chunk)
    if cs_i.cctf_decoding is not None:
        linear = cs_i.cctf_decoding(chunk)
    else:
        linear = np.asarray(chunk, dtype=working_dtype)
    converted = linear @ mat_T
    if cs_o.cctf_encoding is not None:
        return cs_o.cctf_encoding(converted)
    return converted


def get_lut_planes(lut_name: str) -> tuple[tuple[np.ndarray,
                                                 np.ndarray,
                                                 np.ndarray],
                                           int]:
    mtime_ns = os.stat(lut_name).st_mtime_ns
    cached = LUT_CACHE.get(lut_name)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1], cached[2]
    lut = read_LUT(lut_name)
    table = np.asarray(lut.table, dtype=np.float32)
    # ... expands to include arbitrary numbers of colour channels
    # i.e. 1D or 3D LUTs supported
    planes = tuple(np.ascontiguousarray(table[..., c]) for c in range(3))
    lut_size = int(table.shape[0])
    # flush cache if it grows too large
    if len(LUT_CACHE) >= 8:
        LUT_CACHE.clear()
    LUT_CACHE[lut_name] = (mtime_ns, planes, lut_size)
    return planes, lut_size


def interpolate_lut_planes_inplace(chunk: np.ndarray,
                                   planes: tuple[np.ndarray,
                                                 np.ndarray,
                                                 np.ndarray],
                                   lut_size: int,
                                   coords_buf: np.ndarray,
                                   out_c_buf: np.ndarray) -> None:
    # get total chunk size (x*y) and reshape to flat array
    n = chunk.shape[0] * chunk.shape[1]
    flat = chunk.reshape(n, 3)
    scale = np.float32(lut_size - 1.0)
    coords = coords_buf[:, :n]
    out_c = out_c_buf[:n]
    np.multiply(flat.T, scale, out=coords)
    for c in range(3):
        map_coordinates(planes[c], coords, order=1, mode='nearest',
                        output=out_c, prefilter=False)
        flat[:, c] = out_c


def aces_tonemap(image_data, toe: float = 0.0, out: np.ndarray = None):
    """
    ACES-style tonemapping from HDR to 0.0 <-> 1.0.
    Converts to ACES colour space before re-converting back to Linear Rec.2020.

    https://github.com/TheRealMJP/BakingLab/blob/master/BakingLab/ACES.hlsl
    See THIRD_PARTY_LICENSES.txt for more details.
    """
    # determine precision of input_data
    working_dtype = float_dtype(image_data)
    # and if image is grayscale
    is_grayscale = image_data.ndim < 3 or image_data.shape[-1] == 1

    if out is None:
        out = np.empty(image_data.shape, dtype=working_dtype)
    
    # linear rec.2020 -> aces matrix
    mat_in = ACES_MAT_IN.astype(working_dtype, copy=False)
    # aces -> linear rec.2020 matrix
    mat_out = ACES_MAT_OUT.astype(working_dtype, copy=False)

    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        v = np.asarray(image_data[y:y + step], dtype=working_dtype)
        # apply linear rec.2020 -> aces
        # mat_in.T makes sure numpy respects array shape
        # skip if image is grayscale (only 1 dimension)
        if not is_grayscale:
            v = v @ mat_in.T
        # slightly lift midtones, to account for steep toe
        np.power(v, working_dtype.type(0.8), out=v)
        a = v * (v + 0.0245786) - (0.000090537 * toe)
        b = v * (0.983729 * v + 0.4329510) + 0.238081
        np.divide(a, b, out=a)
        # apply aces -> linear rec.2020
        out_chunk = a @ mat_out.T if not is_grayscale else a
        np.clip(out_chunk, 0.0, 1.0, out=out_chunk)
        out[y:y + step] = out_chunk
    return out


def agx_tonemap(image_data,
                black_ev: float = -10.0,
                white_ev: float = 6.5,
                contrast: float = 3.0,
                toe_power: float = 2.4,
                shoulder_power: float = 1.8,
                out: np.ndarray = None):
    """
    AgX-style tonemapper inspired by the version found in darktable.

    Inset and outset matrices derived from Blender for linear Rec.2020 input
    and output.
    """
    working_dtype = float_dtype(image_data)
    is_grayscale = image_data.ndim < 3 or image_data.shape[-1] == 1

    if out is None:
        out = np.empty(image_data.shape, dtype=working_dtype)

    mat_in = AGX_MAT_IN.astype(working_dtype, copy=False)
    mat_out = AGX_MAT_OUT.astype(working_dtype, copy=False)

    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        v = np.asarray(image_data[y:y + step], dtype=working_dtype)
        if not is_grayscale:
            v = v @ mat_in.T
        # ensure no negative values before log2
        # encode relative to an 18% middle gray
        # 0.18 is used since agx inset puts us into a gamma 2.2 space
        v = np.log2(np.maximum(v / 0.18, 1e-10))
        v = np.clip((v - black_ev) / (white_ev - black_ev), 0.0, 1.0)
        px = -black_ev / (white_ev - black_ev)
        py = 0.18 ** (1.0 / 2.2)
        # clip t_toe to avoid potential divide by zero
        s_toe = contrast * px / py
        t_toe = np.maximum(v / px, 0.0)
        a_toe = s_toe / toe_power
        toe = (py * (t_toe**toe_power) /
               ((1.0 - a_toe) * (t_toe**toe_power) + a_toe))
        # clip t_shoulder to avoid potential divide by zero (as above)
        s_shoulder = contrast * (1.0 - px) / (1.0 - py)
        t_shoulder = np.clip((1.0 - v) / (1.0 - px), a_min=0.0, a_max=1.0)
        a_shoulder = s_shoulder / shoulder_power
        shoulder = (1.0 - (1.0 - py) * (t_shoulder**shoulder_power) /
                    ((1.0 - a_shoulder) * (t_shoulder**shoulder_power) +
                     a_shoulder))

        v = np.where(v <= px, toe, shoulder)
        out_chunk = v @ mat_out.T if not is_grayscale else v
        np.clip(out_chunk, 0.0, 1.0, out=out_chunk)
        # this baked curve and outset have a gamma of 2.2
        # since nip expects linear light a standard 2.2 power is applied to
        # reverse this gamma
        out[y:y + step] = np.power(out_chunk, 2.2)
    return out


def compress_gamut(image_data, threshold: float = 0.9, limit: float = 1.0):
    """
    Smoothly compress hugely out-of-gamut colours in a per-channel manner.
    Setting limit above 1.0 allows some gamut hard-clipping.
    """
    working_dtype = float_dtype(image_data)
    t = working_dtype.type(threshold)
    l = working_dtype.type(limit)
    zero = working_dtype.type(0.0)
    one = working_dtype.type(1.0)
    eps = working_dtype.type(1e-6)

    achrom = np.max(image_data, axis=-1, keepdims=True)
    # avoid div by zero
    safe_achrom = np.maximum(achrom, eps)
    # distance from achromatic peak
    # anything >1 is out of gamut
    distance = (achrom - image_data) / safe_achrom
    # couple distance across RGB to avoid hue skew
    max_dist = np.max(distance, axis=-1, keepdims=True)
    # apply roll-off to any distance above threshold
    span = np.maximum(l - t, eps)
    excess = np.maximum(max_dist - t, zero)
    scale = span * (span / np.maximum(one - t, eps))
    compressed_distance = np.where(max_dist > t,
                                   t + span * (excess / (excess + scale)),
                                   max_dist)
    dist_scale = np.where(max_dist > eps,
                          compressed_distance / np.maximum(max_dist, eps),
                          one)
    compressed = achrom - (distance * dist_scale) * safe_achrom
    return np.maximum(compressed, zero) if limit <= 1.0 else compressed


def standard_tonemap(image_data,
                     gamma: float = 1.08,
                     shoulder: float = 0.95,
                     toe: float = 1.1,
                     transition_length: float = 0.2,
                     black_lift: float = 0.002,
                     channel_weight: float = 0.4,
                     highlight_coupling: float = 2.0,
                     out: np.ndarray = None):
    """
    Standard tonemapper designed to emulate a popular "scanner-style" curve.

    `channel_weight` mixes between a purely luminance-mapped curve (0.0) and a
    purely per-channel curve (1.0).

    `highlight_coupling` additonally weights the per-channel curve more heavily
    as values approach 1.0 to avoid untoward hue skews in highlights.
    """
    working_dtype = float_dtype(image_data)
    is_grayscale = image_data.ndim < 3 or image_data.shape[-1] == 1
    if out is None:
        out = np.empty(image_data.shape, dtype=working_dtype)

    g = working_dtype.type(gamma)
    s = working_dtype.type(shoulder)
    t = working_dtype.type(toe)
    trans = working_dtype.type(transition_length)
    b = working_dtype.type(black_lift)
    cw = working_dtype.type(channel_weight)
    hc = working_dtype.type(highlight_coupling)
    pivot = working_dtype.type(0.18)
    one = working_dtype.type(1.0)
    zero = working_dtype.type(0.0)
    half = working_dtype.type(0.5)
    ten = working_dtype.type(10.0)
    twofour = working_dtype.type(2.4)

    mat_in = STANDARD_MAT_IN.astype(working_dtype, copy=False).T
    mat_out = STANDARD_MAT_OUT.astype(working_dtype, copy=False).T

    # split curve into its own internal function so it can be called on
    # luminance or per-channel
    def sigmoid(v):
        log_e = np.log10(v / pivot)
        toe_slope = g / t
        shoulder_slope = g / s
        blend = half * (one + np.tanh(log_e / trans))
        slope = toe_slope * (one - blend) + shoulder_slope * blend
        sig = one / (one + np.power(ten, -slope * log_e))
        np.power(sig, twofour, out=sig)
        sig = b + (one - b) * sig
        return sig

    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        v = np.asarray(image_data[y:y + step], dtype=working_dtype)
        if is_grayscale:
            out[y:y + step] = sigmoid(v)
        else:
            v = v @ mat_in
            if channel_weight >= 1.0:
                # break early; we aren't mixing luminance-based curves
                out[y:y + step] = sigmoid(v) @ mat_out
                continue
            luminance = np.max(v, axis=-1, keepdims=True)
            chan_scaled_img = sigmoid(v)
            curved_luminance = sigmoid(luminance)
            scale = np.divide(curved_luminance,
                              luminance,
                              out=np.zeros_like(luminance),
                              # avoid divide by zero
                              where=luminance > working_dtype.type(1e-6))
            lum_scaled_img = v * scale
            # normalize lum mapping, 0.0 - 1.0 to weight highlight coupling
            lum_norm = np.clip(curved_luminance, zero, one)
            effective_weight = cw + (one - cw) * np.power(lum_norm, hc)
            out[y:y + step] = ((one - effective_weight) * lum_scaled_img +
                               effective_weight * chan_scaled_img) @ mat_out
    return out


def telecine_tonemap(image_data,
                     knee_start: float = 0.45,
                     white_point: float = 4.00,
                     black_lift: float = 0.006,
                     gamut_threshold: float = 0.88,
                     gamut_limit: float = 1.12,
                     out: np.ndarray = None):
    """
    CRT gamma-based tone curve with steeply compressed shoulder designed
    to emulate 90s television / film transfers.
    """
    working_dtype = float_dtype(image_data)
    is_grayscale = image_data.ndim < 3 or image_data.shape[-1] == 1
    
    if out is None:
        out = np.empty(image_data.shape, dtype=working_dtype)

    ct_in = TELE_CT_IN.astype(working_dtype, copy=False)
    ct_out = TELE_CT_OUT.astype(working_dtype, copy=False)
    mat_in = TELE_MAT_IN.astype(working_dtype, copy=False)
    mat_out = TELE_MAT_OUT.astype(working_dtype, copy=False)

    w = working_dtype.type(white_point)
    k = working_dtype.type(knee_start)
    b = working_dtype.type(black_lift)
    one = working_dtype.type(1.0)
    zero = working_dtype.type(0.0)
    eps = working_dtype.type(1e-6)
    span = np.maximum(one - k, eps)
    wk = np.maximum(w - k, span + eps)
    knee_scale = span * (wk / (wk - span))

    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        v = np.asarray(image_data[y:y + step], dtype=working_dtype)
        if not is_grayscale:
            v = v @ ct_in
            v = compress_gamut(v, threshold=gamut_threshold, limit=gamut_limit)
            v = v @ mat_in
        # apply soft compression above a knee, per-channel
        above_knee = v > k
        compressed = np.copy(v)
        if np.any(above_knee):
            vk = v[above_knee] - k
            compressed[above_knee] = k + span * (vk / (vk + knee_scale))
        # lift midtones going into CRT space
        out_chunk = np.power(np.clip(compressed,
                                     a_min=zero,
                                     a_max=one), working_dtype.type(0.88))
        # apply crt opto-electric transfer function
        out_chunk = models.oetf_BT601(out_chunk)
        # apply black level, if not zero
        if b != zero:
            out_chunk = out_chunk * (one - b) + b
        # return to display-linear
        out_chunk = models.eotf_BT1886(out_chunk)
        # convert back to rec. 2020
        if not is_grayscale:
            out_chunk = out_chunk @ mat_out @ ct_out
        else:
            out_chunk = out_chunk

        np.clip(out_chunk,
                a_min=zero,
                a_max=one,
                out=out[y:y + step])
    return out


def linear_to_ACEScct(image_data, out: np.ndarray = None):
    """
    Convert the given image data's transfer function from linear to ACEScct.

    Notably, uses Linear Rec.2020 primaries to avoid imaginary colours and
    prevent negative values from being introduced into the pipeline when
    converting back to a linear transfer function.

    This is purely a difference in the transfer function
    """
    working_dtype = float_dtype(image_data)
    if out is None:
        out = np.empty(image_data.shape, dtype=working_dtype)
    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        out[y:y + step] = cctf_encoding(image_data[y:y + step],
                                        function='ACEScct')
    return out


def acescct_to_linear(image_data, out: np.ndarray = None):
    """
    Convert the given image data's transfer function from ACEScct to
    linear. See note in `linear_to_ACEScct` above.
    """
    working_dtype = float_dtype(image_data)
    if out is None:
        out = np.empty(image_data.shape, dtype=working_dtype)
    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        linear_chunk = cctf_decoding(image_data[y:y + step],
                                     function='ACEScct')
        # clamp the minimum value to 0.0; sometimes ACEScct likes to return negative
        # values here when re-linearizing. Is clamping evil? Not sure, but it looks
        # much much better
        np.maximum(linear_chunk, 0.0, out=linear_chunk)
        out[y:y + step] = linear_chunk
    return out


def convert_colourspace(image_data, input_colourspace, output_colourspace,
                        out: np.ndarray = None):
    """
    Convert from any supported 'input_colourspace' to any supported
    'output_colourspace'. Preserves grayscale.
    """
    supported_profiles = get_supported_colour_profiles()
    working_dtype = float_dtype(image_data)
    if input_colourspace in supported_profiles and \
       output_colourspace in supported_profiles:
        cs_i = RGB_COLOURSPACES[input_colourspace]
        cs_o = RGB_COLOURSPACES[output_colourspace]
        mat_T = matrix_RGB_to_RGB(cs_i, cs_o,
                                  chromatic_adaptation_transform="CAT02").T
        is_grayscale = image_data.ndim < 3
        if out is None:
            out = np.empty(image_data.shape, dtype=working_dtype)
        step = chunk_row_step(image_data.shape)
        for y in range(0, image_data.shape[0], step):
            sl = image_data[y:y + step]
            rgb_in = np.stack((sl, sl, sl), axis=-1) if is_grayscale else sl
            rgb_out = transform_rgb_chunk(rgb_in, cs_i, cs_o, mat_T)
            out[y:y + step] = rgb_out[:, :, 1] if is_grayscale else rgb_out
        return out
    print("ERROR: Cannot convert colourspace! Profile not suppported,"
          "Returning original, unconverted image.",
          file=sys.stderr)
    return image_data


def interpolate_3d_lut(image_data: np.ndarray,
                       planes: tuple[tuple[np.ndarray,
                                           np.ndarray,
                                           np.ndarray],
                                     int],
                       out: np.ndarray = None) -> np.ndarray:
    """
    Apply 3D LUT with trilinear interpolation across image_data.
    Assumed input range is 0.0 <-> 1.0 with 3D shape.
    """
    working_dtype = float_dtype(image_data)
    if out is None:
        out = np.empty(image_data.shape, dtype=working_dtype)
    step = chunk_row_step(image_data.shape)
    # spin up some reusable buffers to perform in-place interpolation
    chunk_rows = min(step, image_data.shape[0])
    pixels_per_row = int(np.prod(image_data.shape[1:-1])) if image_data.ndim > 2 else 1
    max_n = chunk_rows * pixels_per_row
    coords_buf = np.empty((3, max_n), dtype=working_dtype)
    out_c_buf = np.empty(max_n, dtype=working_dtype)
    for y in range(0, image_data.shape[0], step):
        sl = np.array(image_data[y:y + step], dtype=working_dtype)
        interpolate_lut_planes_inplace(sl, planes[0], planes[1],
                                       coords_buf, out_c_buf)
        out[y:y + step] = sl
    return out


def apply_lut(image_data, input_colourspace, output_colourspace, lut_name,
              out: np.ndarray = None):
    """
    Apply 3D LUT, accounting for input and output colourspaces.
    """
    working_dtype = float_dtype(image_data)
    planes, lut_size = get_lut_planes(lut_name)
    is_grayscale = image_data.ndim < 3
    if out is None:
        out = np.empty(image_data.shape, dtype=working_dtype)
    input_image = np.stack((image_data,
                            image_data,
                            image_data),
                           axis=-1) if is_grayscale else image_data
    work_image = convert_colourspace(input_image,
                                     "ITU-R BT.2020", input_colourspace)
    interpolate_3d_lut(work_image, (planes, lut_size), out=work_image)
    convert_colourspace(work_image.reshape(input_image.shape),
                        output_colourspace, "ITU-R BT.2020",
                        out=work_image)
    if is_grayscale:
        work_image = work_image[:, :, 1]
    return work_image


def linear_to_sRGB(image_data, out: np.ndarray = None):
    """
    Convert the given image data from Linear Rec.2020 to sRGB.
    """
    working_dtype = float_dtype(image_data)
    bt2020_cs = RGB_COLOURSPACES['ITU-R BT.2020']
    srgb_cs = RGB_COLOURSPACES['sRGB']
    mat_T = (srgb_cs.matrix_XYZ_to_RGB @ bt2020_cs.matrix_RGB_to_XYZ).T
    if out is None:
        out = np.empty(image_data.shape, dtype=working_dtype)
    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        linear_srgb = np.asarray(image_data[y:y + step], dtype=working_dtype) @ mat_T
        out[y:y + step] = srgb_cs.cctf_encoding(linear_srgb)
    return out


def convert_to_g22(image_data, out: np.ndarray = None):
    """
    Convert the given grayscale image data with an sRGB-like gamma 2.2
    transfer function.
    """
    working_dtype = float_dtype(image_data)
    if out is None:
        out = np.empty(image_data.shape, dtype=working_dtype)
    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        out[y:y + step] = cctf_encoding(image_data[y:y + step], function='sRGB')
    return out
