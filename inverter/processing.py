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

import sys
import rawpy
import tifffile
import numpy as np
from pathlib import Path
from PIL import Image, ImageCms
from scipy import ndimage
from helpers import determine_m43, float_dtype, get_resource_path
from global_vars import RAW_EXTENSIONS, REC2020_WEIGHTS


CHUNK_TARGET = 1048576  # roughly ~4MiB target strip


def chunk_row_step(shape: tuple[int, ...]) -> int:
    """
    Chunk large arrays into ~4MB strips.
    Allows for operating on large images incrementally, without over-allocating
    memory to keep the entire image resident at once.
    """
    columns = shape[1] if len(shape) > 1 else 1
    channels = shape[2] if len(shape) > 2 else 1
    elements_per_row = max(1, columns * channels)
    return max(1, min(shape[0], CHUNK_TARGET // elements_per_row))


def load_raw_image(path, fast_mode=False):
    print(f"Loading image: {path}", file=sys.stderr)
    path_obj = Path(path)
    load = None
    conversion_required = False
    icc_data = None
    # see ui.py:552 for full explanation of [1:]
    if path_obj.suffix.lower()[1:] in ['tiff', 'tif']:
        load = tifffile.imread(path, return_as='numpy')
        # discard transparency
        if load.shape[-1] == 4 or load.size == 6553600:
            load = load[..., :3]
        # prep for ICC conversion
        conversion_required = True
    elif path_obj.suffix.lower()[1:] in RAW_EXTENSIONS:
        with rawpy.imread(path) as raw:
            # enable special considerations for m43 sensors
            is_m43 = determine_m43(path, raw)
            fbdd_nr_mode = rawpy.FBDDNoiseReductionMode.Off
            if is_m43:
                print(f"m43 sensor detected ({is_m43}), using pre-smoothing!",
                      file=sys.stderr)
                fbdd_nr_mode = rawpy.FBDDNoiseReductionMode.Full
            else:
                print("NOT m43 sensor.",
                      file=sys.stderr)
            demosaic_algo = rawpy.DemosaicAlgorithm.DHT
            half_size = False
            if fast_mode:
                demosaic_algo = rawpy.DemosaicAlgorithm.LINEAR
                half_size = True
            load = raw.postprocess(demosaic_algorithm=demosaic_algo,
                                   use_camera_wb=True,
                                   # user_wb=d65_balance,
                                   fbdd_noise_reduction=fbdd_nr_mode,
                                   no_auto_bright=True,
                                   half_size=half_size,
                                   output_bps=16,
                                   gamma=(1.0, 1.0),
                                   output_color=rawpy.ColorSpace.Rec2020)
    else:
        # make sure images are loaded as numpy arrays
        img = Image.open(path)
        icc_data = img.info.get("icc_profile")
        load = np.asarray(img)
        conversion_required = True
    # make sure any integer-based images operate within the 0.0 <-> 1.0 range
    # ==========================================================================
    # if loading a floating-point image, we can assume it is already operating
    # in the 0.0 <-> 1.0 range in general, though some values may be above 1
    # attempt to normalize floating point images can cause ridiculous brightness
    # shifts, so best to refrain from additional processing in these instances
    # and accept that images with values outside the 0.0 <-> 1.0 range
    # may suffer from clipping artifacts when inverted / processed
    if load.dtype == 'uint8':
        load = load.astype('float32') / 255.0
    elif load.dtype == 'uint16':
        load = load.astype('float32') / 65535.0
    # our current pipeline only supports 32-bit float (PIL errors otherwise)
    # also, it's very consumptive of memory at 64 bit float... and the
    # usefulness of the increased bit depth is dubious
    elif load.dtype == 'float16':
        load = load.astype('float32')
    elif load.dtype == 'float64':
        load = load.astype('float32')
    # convert colourspace if not RAW file
    if conversion_required:
        try:
            output_profile_path = get_resource_path("icc_profiles/Rec2020-elle-V4-g10.icc")
            input_profile = ImageCms.createProfile("sRGB")
            if icc_data is not None:
                input_profile = icc_data
            from_image = Image.fromarray(load)
            to_image = ImageCms.profileToProfile(from_image,
                                                 inputProfile=input_profile,
                                                 outputProfile=output_profile_path,
                                                 renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
            load = np.asarray(to_image)
        except Exception as e:
            print(e, file=sys.stderr)
    return load


def save_image(image_data, output_path, tiff_format='f16', icc_profile=None):
    # default case; save as f32 (input format from processing pipeline)
    image_to_save = image_data
    print(f"NDIM: {image_to_save.ndim}", file=sys.stderr)
    # set predictor if floating point (default)
    p_val = 3
    if tiff_format == "u8" or tiff_format == "ju8":
        image_data = np.clip(image_data, a_min=0, a_max=1)
        image_to_save = np.multiply(image_data, 255).astype(np.uint8)
        p_val = None
    elif tiff_format == "u16":
        image_data = np.clip(image_data, a_min=0, a_max=1)
        image_to_save = np.multiply(image_data, 65535).astype(np.uint16)
        p_val = None
    elif tiff_format == "f16":
        image_to_save = image_data.astype(np.float16)
    elif tiff_format == "f32":
        image_to_save = image_data.astype(np.float32)
    if tiff_format.startswith('j'):
        jpeg_data = Image.fromarray(image_to_save)
        jpeg_data.save(output_path,
                       'JPEG',
                       quality=95,
                       icc_profile=icc_profile)
    else:
        tifffile.imwrite(output_path,
                         image_to_save,
                         compression="zlib",
                         compressionargs={"level":9},
                         predictor=p_val,
                         iccprofile=icc_profile)
    print(f"Saved inversion to {output_path}", file=sys.stderr)


def rotate_image(image_data, direction):
    return np.rot90(image_data, k=direction)


def straighten_image(image_data, angle: float, fast_mode: bool = False,
                     inplace: bool = False):
    if angle == 0.0:
        return image_data
    sample_mode = Image.Resampling.BILINEAR if fast_mode else Image.Resampling.BICUBIC
    working_dtype = float_dtype(image_data)
    # PIL handles straigthening ootb
    # rotates counter-clockwise if angle > 0, so we invert for intuitive feel
    if image_data.ndim < 3:
        plane = np.ascontiguousarray(image_data, dtype=working_dtype)
        rotated = Image.fromarray(plane).rotate(-angle,
                                                resample=sample_mode,
                                                expand=False,
                                                fillcolor=0.0)
        if inplace:
            image_data[...] = np.asarray(rotated, dtype=working_dtype)
            # destroy the original memory pointer to free it (Image thing)
            rotated.close()
            return image_data
        result = np.asarray(rotated, dtype=working_dtype).copy()
        rotated.close()
        return result
    # PIL only supports grayscale images when using floating-point math
    # rotate each channel separately and recombine
    result = image_data if inplace else np.empty(image_data.shape,
                                                 dtype=working_dtype)
    plane = np.empty(image_data.shape[:2], dtype=working_dtype)
    for c in range(image_data.shape[2]):
        np.copyto(plane, image_data[:, :, c])
        rotated = Image.fromarray(plane).rotate(-angle,
                                                resample=sample_mode,
                                                expand=False,
                                                fillcolor=0.0)
        result[:, :, c] = np.asarray(rotated, dtype=working_dtype)
        rotated.close()
    return result


def compute_crop_rect(src_shape: tuple[int, ...],
                      crop_width, crop_height,
                      crop_offset_x, crop_offset_y,
                      crop_ratio, crop_portrait):
    """
    Compute a crop rectangle based purely on the shape of the input image,
    i.e. determine coords of a "cropped image" without actually cropping it
    to save processing time.
    """
    src_h, src_w = src_shape[:2]
    if not crop_ratio and crop_width >= 1.0 and crop_height >= 1.0:
        return 0, 0, src_w, src_h
    if crop_ratio > 0.0:
        aspect = crop_ratio if crop_portrait else (1.0 / crop_ratio)
        if (src_w / src_h) >= aspect:
            max_h = float(src_h)
            max_w = max_h * aspect
        else:
            max_w = float(src_w)
            max_h = max_w / aspect
        target_w = max(1, min(src_w, int(round(max_w * crop_width))))
        target_h = max(1, min(src_h, int(round(max_h * crop_width))))
    else:
        target_w = max(1, min(src_w, int(round(src_w * crop_width))))
        target_h = max(1, min(src_h, int(round(src_h * crop_height))))
    center_x = (src_w * 0.5) + (crop_offset_x * src_w)
    center_y = (src_h * 0.5) + (crop_offset_y * src_h)
    start_x = max(0, min(int(round(center_x - target_w * 0.5)), src_w - target_w))
    start_y = max(0, min(int(round(center_y - target_h * 0.5)), src_h - target_h))
    return start_x, start_y, target_w, target_h


def crop_image(image_data,
               crop_width: float, crop_height: float,
               offset_x: float = 0.0, offset_y: float = 0.0,
               crop_ratio: float = 0.0, crop_portrait: bool = False):
    (start_x, start_y,
     target_w, target_h) = compute_crop_rect(image_data.shape,
                                             crop_width, crop_height,
                                             offset_x, offset_y,
                                             crop_ratio, crop_portrait)
    height, width = image_data.shape[:2]
    if target_w == width and target_h == height:
        return image_data
    return image_data[start_y:start_y + target_h, start_x:start_x + target_w]


def apply_addition(image_data, adjustment: tuple[float, float, float],
                   out: np.ndarray = None):
    """
    Perform addition / subtraction to a given working image and return the
    result.

    Adjustment is a tuple representing (r, g, b)
    """
    if out is None:
        out = np.empty(image_data.shape, dtype=float_dtype(image_data))
    working_adj = np.asarray(adjustment, dtype=out.dtype)
    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        np.add(image_data[y:y + step], working_adj, out=out[y:y + step])
    return out


def apply_gain(image_data, adjustment: tuple[float, float, float],
               out: np.ndarray = None):
    """
    Perform multiplication on a given working image and return the
    result.

    Adjustment is a tuple representing (r, g, b)
    """
    if out is None:
        out = np.empty(image_data.shape, dtype=float_dtype(image_data))
    working_adj = np.asarray(adjustment, dtype=out.dtype)
    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        np.multiply(image_data[y:y + step], working_adj, out=out[y:y + step])
    return out


def apply_division(image_data, adjustment: tuple[float, float, float],
                   out: np.ndarray = None):
    """
    Perform division on a given working image and return the result.

    Adjustment is a tuple representing (r, g, b)
    """
    if out is None:
        out = np.empty(image_data.shape, dtype=float_dtype(image_data))
    working_adj = np.asarray(adjustment, dtype=out.dtype)
    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        np.divide(image_data[y:y + step], working_adj, out=out[y:y + step])
    return out


def apply_power(image_data, adjustment: tuple[float, float, float],
                out: np.ndarray = None):
    """
    Raise image channels to a given exponent and return the result.

    Adjustment is a tuple representing (r, g, b)
    """
    if out is None:
        out = np.empty(image_data.shape, dtype=float_dtype(image_data))
    working_adj = np.asarray(adjustment, dtype=out.dtype)
    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        np.pow(image_data[y:y + step], working_adj, out=out[y:y + step])
    return out


def divide_by_image(a_data: np.ndarray, b_data: np.ndarray,
                    out: np.ndarray = None):
    """
    Divide one array of image data by another.
    Used for flat-field correction.
    """
    result = np.zeros(a_data.shape, dtype=float_dtype(a_data)) if out is None else out
    step = chunk_row_step(a_data.shape)
    for y in range(0, a_data.shape[0], step):
        a_slice = a_data[y:y + step]
        b_slice = b_data[y:y + step]
        r_slice = result[y:y + step]
        nz = b_slice != 0
        np.divide(a_slice, b_slice, out=r_slice, where=nz)
        # if rewriting in-place, division not performed where values of b == 0
        # so, manually set these values to 0
        # ~ == bitwise NOT
        if out is not None and not nz.all():
            r_slice[~nz] = 0.0
    return result


def apply_ffc(image_data: np.ndarray, ffc_data: np.ndarray,
              strength: float = 1.0, makeup_gain: bool = True,
              median: float | None = None,
              out: np.ndarray = None) -> np.ndarray:
    if out is None:
        out = np.empty(image_data.shape, dtype=float_dtype(image_data))
    print("Applying flat-field correction!", file=sys.stderr)
    scalar = image_data.dtype.type(np.median(ffc_data)) if not median else median
    working_strength = image_data.dtype.type(strength)
    corrected_image = divide_by_image(image_data, ffc_data, out=out)
    corrected_image = np.multiply(corrected_image, working_strength, out=out)
    # apply gain correction
    if makeup_gain:
        corrected_image = np.multiply(corrected_image, scalar, out=out)
    return corrected_image


def average_sample_point(image_data, sample_x, sample_y, kernel):
    """
    Average a box around a given sample point and return the value
    as an f32 numpy array.
    """
    offset = int(kernel / 2)
    x_min = int(sample_x - offset)
    x_max = int(sample_x + offset)
    y_min = int(sample_y - offset)
    y_max = int(sample_y + offset)
    average = np.array([0, 0, 0], dtype=np.float32)
    for y in range(y_min, y_max):
        for x in range(x_min, x_max):
            if (y > 0 and y < image_data.shape[0]) and \
               (x > 0 and x < image_data.shape[1]):
                average += image_data[y, x]
    return average / (kernel * kernel)


def estimate_inversion_ratios(low_density: tuple[float, float, float],
                              high_density: tuple[float, float, float]):
    # sampled after inversion!
    # insurance policy: swap low and high if they are inverted
    if low_density[1] > high_density[1]:
        temp = high_density.copy()
        high_density = low_density.copy()
        low_density = temp
    green_delta = high_density[1] - low_density[1]
    red_ratio = green_delta / (high_density[0] - low_density[0])
    blue_ratio = green_delta / (high_density[2] - low_density[2])
    return red_ratio, blue_ratio


def invert_to_density(image_data, out: np.ndarray = None):
    """
    Invert a given film negative into a logarithmic density space where it can
    be further corrected before having its densities mapped back to linear
    luminance.
    """
    if out is None:
        out = np.empty(image_data.shape, dtype=float_dtype(image_data))
    one = out.dtype.type(1.0)
    low = out.dtype.type(1e-3)
    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        # we calculate density from "transmittance" using -log10(x)
        # see https://abpy.github.io/2023/08/20/color-neg.html
        # clamp rgb values to avoid divide by zero
        # sl = slice because 'slice' is (annoyingly) a reserved keyword
        sl = out[y:y + step]
        np.clip(image_data[y:y + step], a_min=low, a_max=one, out=sl)
        np.divide(one, sl, out=sl)
        np.log10(sl, out=sl)
    return out


def to_density(image_data, out: np.ndarray = None):
    if out is None:
        out = np.empty(image_data.shape, dtype=float_dtype(image_data))
    one = out.dtype.type(1.0)
    low = out.dtype.type(1e-3)
    # we bring negative values into positive space without inversion by
    # subtracting the theoretical Dmax (since log10(1e-3) == 3.0)
    dmax = out.dtype.type(3.0)
    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        sl = out[y:y + step]
        np.clip(image_data[y:y + step], a_min=low, a_max=one, out=sl)
        np.divide(one, sl, out=sl)
        np.log10(sl, out=sl)
        np.subtract(dmax, sl, out=sl)
    return out


def density_to_luminance(image_data, scale=0.01, out: np.ndarray = None):
    """
    Map an image from "density space" into its final luminance values.

    This can cause clipping / overflow in a float32 pipeline, so we have to
    perform a bit of persnickety clipping. We assume a max optical density of
    38.0 is, in most cases, 'reasonable'... :)
    """
    working_dtype = float_dtype(image_data)
    if out is None:
        out = np.copy(image_data, order='K')
    ten = out.dtype.type(10.0)
    sc = out.dtype.type(scale)
    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        sl = out[y:y + step]
        if working_dtype == np.float32:
            np.clip(sl, None, 38.0, out=sl)
        np.power(ten, sl, out=sl)
        sl *= sc
    return out


def convert_to_grayscale(image_data, colourspace_weights = REC2020_WEIGHTS):
    if image_data.ndim < 3 or image_data.shape[-1] == 1:
        return image_data
    working_weights = np.asarray(colourspace_weights,
                                 dtype=float_dtype(image_data))
    return np.dot(image_data, working_weights)


def convert_to_grayscale_from_g(image_data):
    return np.ascontiguousarray(image_data[:, :, 1])


def find_brightest_luminance_spot(image_data, colourspace_weights):
    # find max luminance value in region
    pre_lum_values = np.dot(image_data, colourspace_weights)
    # and find point of maximum luminance
    max_lum_y, max_lum_x = np.unravel_index(np.argmax(pre_lum_values),
                                            pre_lum_values.shape)
    # now grab the rgb values at that point
    return average_sample_point(image_data, max_lum_x, max_lum_y, 16)


def find_darkest_luminance_spot(image_data, colourspace_weights):
    # find min luminance value in region
    pre_lum_values = np.dot(image_data, colourspace_weights)
    # and find point of min luminance
    max_lum_y, max_lum_x = np.unravel_index(np.argmin(pre_lum_values),
                                            pre_lum_values.shape)
    # now grab the rgb values at that point
    return average_sample_point(image_data, max_lum_x, max_lum_y, 16)


# TODO: this one needs some work
def shift_blacks(image_data, analysis_inset):
    # inset the region to avoid out of bounds values (negative carrier)
    height, width, channels = image_data.shape
    n_area_width = int(width * analysis_inset)
    n_area_height = int(height * analysis_inset)
    start_x = (width - n_area_width) // 2
    end_x = start_x + n_area_width
    start_y = (height - n_area_height) // 2
    end_y = start_y + n_area_height
    region = [[start_x, start_y], [end_x, end_y]]
    analysis_region = image_data[region[0][1]:region[1][1],
                                 region[0][0]:region[1][0]]
    analysis_region = image_data[region[0][1]:region[1][1],
                                 region[0][0]:region[1][0]]
    lowest_rgb_value = np.argmax(analysis_region)
    if lowest_rgb_value < 0.0:
        print("PROCESS: negative values found, black level shifted back above zero")
        y, x, channel = np.unravel_index(lowest_rgb_value, analysis_region.shape)
        min_val = analysis_region[y, x, channel]
        image_data -= min_val
    adjustment = {
        "type": "shift_blacks",
        "inset": analysis_inset
    }
    return adjustment


def white_balance(image_data, region=None, colourspace_weights=None,
                  rgb_value: tuple = None, custom_wb_point=None, mode='mult'):
    """
    White balance a "brightest point" visible within the bounding box of the
    provided region. This becomes the inverted film's new "black point".

    In most cases, this is none other than the unexposed film base itself.

    Return a dictionary reprsenting the type of adjustment and its values.
    """
    max_rgb_values = None
    if rgb_value is not None and rgb_value.any():
        max_rgb_values = rgb_value
    elif custom_wb_point:
        print(f"CUSTOM: Custom balance point: {custom_wb_point}",
              file=sys.stderr)
        max_rgb_values = average_sample_point(image_data,
                                              custom_wb_point[0],
                                              custom_wb_point[1],
                                              16)
    elif region:
        # create pre-inversion analysis region
        analysis_region = image_data[region[0][1]:region[1][1],
                                     region[0][0]:region[1][0]]
        max_rgb_values = find_brightest_luminance_spot(analysis_region,
                                                       colourspace_weights)
    # determine reference exponents for balance
    # cast to plain float to preserve float32
    factor = float(max_rgb_values[1])
    if mode == 'add':
        rc = factor - float(max_rgb_values[0])
        gc = 0.0
        bc = factor - float(max_rgb_values[2])
    else:
        rc = factor / float(max(max_rgb_values[0], 1e-4))
        gc = 1.0
        bc = factor / float(max(max_rgb_values[2], 1e-4))
    adjustment = {
        "type": mode,
        "values": (rc, gc, bc)
    }
    return adjustment


def density_balance(image_data, region=None, exponent=1.0, ref_point_in=None,
                    red_ratio=1.36, blue_ratio=0.86,
                    pivot=0.745, out_brightness=0.745):
    """
    Multiply the individual colour channels until equalized at a given point.
    Neutralizes colour casts in highlights and shadows.
    """
    ref_in = None
    # introduce facility to use a baseline value from another image here?
    if ref_point_in:
        green_in = image_data[ref_point_in[1], ref_point_in[0], 1]
        ref_in = [green_in, green_in, green_in]
    else:
        # cast to float to preserve float32
        p = float(pivot)
        ref_in = np.array([p, p, p])
    # target output value (ref_in -> ref_out)
    ob = float(out_brightness)
    ref_out = np.array([ob, ob, ob])
    # use ratios to determine channel exponents
    rexp = float(red_ratio * exponent)
    gexp = float(exponent)
    bexp = float(blue_ratio * exponent)
    # determine per-channel offset factor
    radd = float(ref_out[0] - (ref_in[0] * rexp))
    gadd = float(ref_out[1] - (ref_in[1] * gexp))
    badd = float(ref_out[2] - (ref_in[2] * bexp))
    # but we must actually return two adjustments for a "scale-and-shift"
    # scale must occur first
    scale_adjustment = {
        "type": "mult",
        "values": (rexp, gexp, bexp)
    }
    shift_adjustment = {
        "type": "add",
        "values": (radd, gadd, badd)
    }
    return scale_adjustment, shift_adjustment


def normalize_image(image_data, colourspace_weights, analysis_inset=0.5):
    """
    Normalize image data so that it stays between 0 and 1 (in floating point).

    If colourspace_weights are not provided, we default to Rec.2020 weights.
    """
    # we'll need to inset the normalization region to avoid out of bounds
    # values caused by negative carriers on the edge of the image
    height, width, channels = image_data.shape
    n_area_width = int(width * analysis_inset)
    n_area_height = int(height * analysis_inset)
    start_x = (width - n_area_width) // 2
    end_x = start_x + n_area_width
    start_y = (height - n_area_height) // 2
    end_y = start_y + n_area_height
    region = [[start_x, start_y], [end_x, end_y]]

    analysis_region = image_data[region[0][1]:region[1][1],
                                 region[0][0]:region[1][0]]
    lum_values = find_brightest_luminance_spot(analysis_region,
                                               colourspace_weights)
    factor = np.max(lum_values)
    image_data /= factor
    adjustment={
        "type": "norm",
        "values": colourspace_weights,
        "inset": analysis_inset
    }
    return adjustment


def sharpen_image(image_data: np.ndarray,
                  fine_radius: float = 0.5,
                  coarse_radius: float = 1.6,
                  amount: float = 0.0,
                  scale: float = 1.0,
                  out: np.ndarray = None):
    """
    Bandpass difference-of-gaussians based image sharpening.

    Scale is used to scale coarse_radius up/down with preview pipeline.
    """
    if amount == 0.0:
        if out is not None and out is not image_data:
            np.copyto(out, image_data)
            return out
        return image_data

    working_dtype = float_dtype(image_data)
    if out is None:
        out = np.empty(image_data.shape, dtype=working_dtype)
    is_grayscale = image_data.ndim < 3 or image_data.shape[-1] == 1
    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        if is_grayscale:
            lum = image_data[y:y + step]
        else:
            lum = convert_to_grayscale(image_data[y:y + step])
        scaled_fine_radius = fine_radius * scale
        # disable if too small; no sense in blurring as mipmaps have likely
        # already done this for us
        if scaled_fine_radius < 0.3:
            scaled_fine_radius = 0.0
        # keep a coarse minimum to prevent it from blurring 'inside' pixels
        scaled_coarse_radius = max(coarse_radius * scale, 0.5)
        # light blur to clear up noise
        fine_clean = ndimage.gaussian_filter(lum,
                                             sigma=scaled_fine_radius,
                                             mode="nearest")
        # coarse blur to create unsharp mask
        mask_radius = (scaled_coarse_radius**2 - scaled_fine_radius**2) ** 0.5
        coarse_blur = ndimage.gaussian_filter(fine_clean,
                                              sigma=mask_radius,
                                              mode='nearest')
        # boost midrange detail between the two blurs
        detail = (fine_clean - coarse_blur) * amount

        # re-apply to colour image
        new_lum = lum + detail
        gain = new_lum / lum
        if is_grayscale:
            out[y:y + step] = image_data[y:y + step] * gain
        else:
            out[y:y + step] = image_data[y:y + step] * gain[..., np.newaxis]
    return out


def apply_contrast(image_data: np.ndarray,
                   contrast: float = 1.0,
                   pivot: float = 0.18,
                   out: np.ndarray = None) -> np.ndarray:
    if contrast == 1.0:
        if out is not None and out is not image_data:
            np.copyto(out, image_data)
            return out
        return image_data

    working_dtype = float_dtype(image_data)
    if out is None:
        out = np.empty(image_data.shape, dtype=working_dtype)

    pivot_scale = working_dtype.type(pivot**(1.0 - contrast))

    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        chunk = image_data[y:y + step]
        sl = out[y:y + step]
        np.pow(chunk, working_dtype.type(contrast), out=sl)
        sl *= pivot_scale
    return out


def apply_saturation(image_data: np.ndarray,
                     saturation: float = 1.0,
                     out: np.ndarray = None) -> np.ndarray:
    is_grayscale = image_data.ndim < 3 or image_data.shape[-1] == 1
    if is_grayscale or saturation == 1.0:
        if out is not None and out is not image_data:
            np.copyto(out, image_data)
            return out
        return image_data

    working_dtype = float_dtype(image_data)
    if out is None:
        out = np.empty(image_data.shape, dtype=working_dtype)

    weights = np.asarray(REC2020_WEIGHTS, dtype=working_dtype)
    sat = working_dtype.type(saturation)
    # saturation = difference from luminance
    # hence: r = lum + sat * (r - lum), and so on for the other channels
    # luminance and saturation calc can be combined into 3x3 matrix
    luminance_matrix = np.broadcast_to(weights, (3, 3))
    identity_matrix = np.eye(3, dtype=working_dtype)  # represent r, g, b
    saturation_matrix_t = ((working_dtype.type(1.0) - sat) * luminance_matrix +
                           sat * identity_matrix).T
    
    step = chunk_row_step(image_data.shape)
    for y in range(0, image_data.shape[0], step):
        sl = out[y:y + step]
        np.matmul(image_data[y:y + step], saturation_matrix_t, out=sl)
        # clip out-of-gamut negative values
        np.maximum(sl, working_dtype.type(1e-10), out=sl)
    return out


def process_all_adjustments(image_data, adjustments):
    print("INFO: Applying all adjustments to create final image...",
          file=sys.stderr)
    working_data = image_data.copy()
    for adjustment in adjustments:
        type = adjustment["type"]
        if type == "invert_to_density":
            print("PROCESS: invert to density",
                  file=sys.stderr)
            working_data = invert_to_density(working_data)
        elif type == "density_luminance":
            print("PROCESS: density to luminance",
                  file=sys.stderr)
            working_data = density_to_luminance(working_data)
        elif type == "add" or type == "addition":
            print(f"PROCESS: addition\n"
                  f"         {tuple(float(x) for x in adjustment["values"])}",
                  file=sys.stderr)
            working_data = apply_addition(working_data,
                                          adjustment["values"])
        elif type == "mult" or type == "gain":
            print(f"PROCESS: gain\n"
                  f"         {tuple(float(x) for x in adjustment["values"])}",
                  file=sys.stderr)
            working_data = apply_gain(working_data,
                                      adjustment["values"])
        elif type == "pow" or type == "power":
            print(f"PROCESS: power\n"
                  f"         {tuple(float(x) for x in adjustment["values"])}",
                  file=sys.stderr)
            working_data = apply_power(working_data,
                                       adjustment["values"])
        elif type == "norm":
            print("PROCESS: normalize", file=sys.stderr)
            normalize_image(working_data, adjustment["values"],
                            adjustment["inset"])
        elif type == "shift_blacks":
            shift_blacks(working_data, adjustment["inset"])
    return working_data
