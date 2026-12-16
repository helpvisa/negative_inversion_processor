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

# pipeline to process image from load -> preview
# custom class that stores:
#     - source image (unmodifed)
#     - edit_params (per-image)
#     - intermediate working image at each pipeline stage
#         - pre-inversion
#         - inversion
#         - grading
#         - final

import sys
import math
import numpy as np
import time
from scipy import ndimage
from PySide6.QtCore import QObject, Signal, Slot
from deepdiff import DeepDiff
from threads import WorkerThreadPool
from PIL import Image
from edit_params import EditParams, Stage
from processing import (load_raw_image, save_image, rotate_image,
                        straighten_image, crop_image, compute_crop_rect,
                        white_balance, density_balance,
                        average_sample_point,
                        invert_to_density, to_density, density_to_luminance,
                        convert_to_grayscale, convert_to_grayscale_from_g,
                        apply_addition, apply_gain, apply_ffc, apply_contrast,
                        apply_saturation, sharpen_image)
from custom_widgets import ColorPicker
from colour_management import (aces_tonemap, agx_tonemap,
                               telecine_tonemap, standard_tonemap,
                               linear_to_ACEScct, acescct_to_linear,
                               linear_to_sRGB, convert_to_g22, apply_lut)
from sidecars import update_sidecar, load_params_from_sidecar
from global_vars import (PHOTO_INDEX,
                         DEFAULT_VIEWPORT_W, DEFAULT_VIEWPORT_H,
                         MAX_PREVIEW_SIZE, MIN_PREVIEW_SIZE)
from helpers import get_resource_path, build_mips


def resolve_preview_crop(src_shape: tuple[int, ...],
                         crop_width, crop_height,
                         crop_offset_x, crop_offset_y,
                         crop_ratio, crop_portrait,
                         rotation):
    x, y, w, h = compute_crop_rect(src_shape,
                                   crop_width, crop_height,
                                   crop_offset_x, crop_offset_y,
                                   crop_ratio, crop_portrait)
    cur_h, cur_w = src_shape[:2]
    for _ in range(int(rotation) % 4):
        x, y, w, h = y, cur_w - x - w, h, w
        cur_w, cur_h = cur_h, cur_w
    return x, y, w, h, cur_w, cur_h


def resolve_preview_target(crop_w: int, crop_h: int,
                           vis_rect: tuple[float, float, float, float] | None,
                           view_scale: float | None,
                           max_size: int = MAX_PREVIEW_SIZE):
    if vis_rect is None or view_scale is None or view_scale <= 0.0:
        # if these vars are none, we are probably running headless or unsynced
        # fallback to defaults and render into a mini-viewport
        fit_scale = min(max_size / max(1, crop_w),
                        max_size / max(1, crop_h))
        eff_scale = min(1.0, max(1e-4, fit_scale))
        ix0, iy0, ix1, iy1 = 0, 0, crop_w, crop_h
    else:
        # find the intersection of crop + visible QGraphicsView scene
        vx, vy, vw, vh = vis_rect
        x0 = max(0.0, min(float(crop_w), float(vx)))
        y0 = max(0.0, min(float(crop_h), float(vy)))
        x1 = max(x0, min(float(crop_w), float(vx + vw)))
        y1 = max(y0, min(float(crop_h), float(vy + vh)))
        if (x1 - x0) < 1.0 or (y1 - y0) < 1.0:
            ix0, iy0, ix1, iy1 = 0, 0, crop_w, crop_h
        else:
            # snap (floor / ceil) to avoid clipping edge pixels
            ix0 = max(0, int(math.floor(x0)))
            iy0 = max(0, int(math.floor(y0)))
            ix1 = min(crop_w, max(ix0 + 1, int(math.ceil(x1))))
            iy1 = min(crop_h, max(iy0 + 1, int(math.ceil(y1))))
        eff_scale = min(1.0, max(1e-4, float(view_scale)))
    rw = max(1, ix1 - ix0)
    rh = max(1, iy1 - iy0)
    if eff_scale >= 1.0:
        # zoomed in past 100%, render pixels 1:1 or larger
        out_w, out_h = rw, rh
    else:
        # zoomed out, shrink buffer
        min_scale = min(1.0, MIN_PREVIEW_SIZE / max(1, max(rw, rh)))
        eff_scale = max(eff_scale, min_scale)
        out_w = max(1, int(round(rw * eff_scale)))
        out_h = max(1, int(round(rh * eff_scale)))
    # clamp output buffer to our "max_size" output buffer
    if out_w > max_size or out_h > max_size:
        clamp_scale = min(max_size / out_w, max_size / out_h)
        out_w = max(1, int(round(out_w * clamp_scale)))
        out_h = max(1, int(round(out_h * clamp_scale)))
    roi = (float(ix0), float(iy0), float(rw), float(rh))
    return roi, out_w, out_h


def extract_preview_roi(mips: list[np.ndarray],
                        rotation: int, crop_angle: float,
                        crop_x: int, crop_y: int,
                        full_rot_w: int, full_rot_h: int,
                        roi: tuple[float, float, float, float],
                        out_w: int, out_h: int) -> np.ndarray:
    """
    Extract and resample only the visible 'region-of-interest'.
    Handles 90-deg rotation, straightening, offset.
    """
    ix0, iy0, rw, rh = roi
    # determine mip level
    downsample = min(rw / max(1, out_w), rh / max(1, out_h))
    lvl = 0
    while lvl + 1 < len(mips) and (1 << (lvl + 1)) <= downsample:
        lvl += 1

    rot = rotate_image(mips[lvl], rotation)
    rot_h, rot_w = rot.shape[:2]

    # avoid math when zoom >= 100% and there's no straightening applied
    if crop_angle == 0.0 and lvl == 0 and int(rw) == out_w and int(rh) == out_h:
        x0, y0 = crop_x + int(ix0), crop_y + int(iy0)
        return np.ascontiguousarray(rot[y0:y0 + out_h, x0:x0 + out_w])

    # otherwise we have to do... math! :/
    scale_x = rot_w / max(1, full_rot_w)
    scale_y = rot_h / max(1, full_rot_h)
    # determine angle equivalent to PIL
    # this logic should maybe replace PIL straightening outright
    pil_angle = (-crop_angle) % 360.0
    rad = -math.radians(pil_angle)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    cx, cy = rot_w * 0.5, rot_h * 0.5

    sx = (rw * scale_x) / out_w
    sy = (rh * scale_y) / out_h
    ox = (crop_x + ix0) * scale_x + 0.5 * sx - 0.5
    oy = (crop_y + iy0) * scale_y + 0.5 * sy - 0.5

    a, b = cos_a * sx, sin_a * sy
    # c_off... bless you!
    c_off = cos_a * (ox - cx) + sin_a * (oy - cy) + cx
    d, e = -sin_a * sx, cos_a * sy
    # f_off... no, you!
    f_off = -sin_a * (ox - cx) + cos_a * (oy - cy) + cy

    corners = ((0,0), (out_w, 0), (out_w, out_h), (0, out_h))
    xs = [a*u + b*v + c_off for u,v in corners]
    ys = [d*u + e*v + f_off for u,v in corners]
    bx0 = max(0, int(math.floor(min(xs))) - 2)
    by0 = max(0, int(math.floor(min(ys))) - 2)
    bx1 = min(rot_w, int(math.ceil(max(xs))) + 2)
    by1 = min(rot_h, int(math.ceil(max(ys))) + 2)

    out = np.zeros((out_h, out_w, 3), dtype=rot.dtype)
    if bx1 > bx0 and by1 > by0:
        matrix = (a, b, c_off - bx0, d, e, f_off - by0)
        for channel in range(3):
            patch = np.ascontiguousarray(rot[by0:by1, bx0:bx1, channel])
            image = Image.fromarray(patch).transform((out_w, out_h),
                                                     Image.Transform.AFFINE,
                                                     matrix,
                                                     resample=Image.Resampling.BILINEAR,
                                                     fillcolor=0.0)
            out[:, :, channel] = np.asarray(image, dtype=rot.dtype)
    return out


# we must subclass QObject to leverage signals
class ProcessingPipeline(QObject):
    rawLoaded = Signal(str)
    saveInitiated = Signal()
    saveFinished = Signal()
    previewUpdated = Signal()
    editParamsUpdated = Signal()
    photoIndexUpdated = Signal(str)
    colorPicked = Signal(tuple[float, float, float])
    messageRaised = Signal(str)

    def __init__(self, max_preview_size=MAX_PREVIEW_SIZE, analysis_inset=0.8):
        super().__init__()
        self.threadpool = WorkerThreadPool()
        self.edit_params = EditParams()
        self.analysis_inset = analysis_inset
        self.currently_loaded_filename = None
        self.raw_width = 0
        self.raw_height = 0
        self.min_percentile = None
        self.max_percentile = None
        self.ffc_image = None
        self.ffc_image_small = None
        # median must be calculated once, lest brightness change while panning
        self.ffc_median: float = 1.0
        self.source_image = None
        self.source_image_small = None
        self.final_preview = None
        self.preview_frame = None
        self.max_preview_size = max_preview_size
        self.preview_scale = 1.0
        # region-of-interest vars
        self.source_mips: list[np.ndarray] = []
        self.ffc_mips: list[np.ndarray] = []
        self.vis_rect: tuple[float, float, float, float] | None = None
        self.view_scale: float | None = None
        self.current_roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
        self.current_crop_size: tuple[int, int] = (0, 0)
        self.render_target = None
        self.render_generation: int = 0
        # track a median copy for each stage of the pipeline
        self.rotation_inter = []
        self.pre_inv_inter = []
        self.inv_inter = []
        self.ratio_inter = []
        self.grade_gain_inter = []
        self.grade_inter = []
        # queue up most recent change in-case one is already in-progress
        self.processing_preview: bool = False
        self.most_recent_change: EditParams = None


    def wait_for_reprocess(self):
        def current():
            while self.processing_preview:
                time.sleep(0.1)

        def proceed():
            self.pre_inv_process(preview=True)

        thread = self.threadpool.instantiate_thread(current)
        self.threadpool.active_threads[thread.thread_id] = thread
        thread.signals.result.connect(proceed)
        thread.signals.finished.connect(self.threadpool.remove_thread)
        self.threadpool.start(thread)


    def update_viewport(self, vis_rect: tuple[float, float, float, float],
                        view_scale: float, render: bool = True):
        self.vis_rect = vis_rect
        self.view_scale = view_scale
        if not render or self.source_image is None:
            return
        # return early if visible rectangle has not changed; prevents redundant
        # re-rendering on, for example, some cropping changes
        ep = self.edit_params
        _, _, crop_w, crop_h, _, _ = resolve_preview_crop(self.source_image.shape,
                                                          ep.crop_width,
                                                          ep.crop_height,
                                                          ep.crop_offset_x,
                                                          ep.crop_offset_y,
                                                          ep.crop_ratio,
                                                          ep.crop_portrait,
                                                          ep.rotation)
        roi, out_w, out_h = resolve_preview_target(crop_w, crop_h,
                                                   vis_rect, view_scale,
                                                   max_size=self.max_preview_size)
        if (roi, out_w, out_h, crop_w, crop_h) == self.render_target:
            return
        self.wait_for_reprocess()


    # perform a deep comparison of self.edit_params and the new EditParams
    # passed in to determine where in the pipeline the reprocess needs to occur
    def process_image(self, new_edit_params: EditParams | None,
                      force_refresh=False):
        if self.processing_preview:
            if new_edit_params:
                self.most_recent_change = new_edit_params
            return
        if force_refresh and new_edit_params:
            self.edit_params = new_edit_params
            PHOTO_INDEX[self.currently_loaded_filename]['edit_params'] = self.edit_params
            if self.edit_params.ffc_image:
                print("Forcing refresh!", file=sys.stderr)
                self.load_ffc_file(self.edit_params.ffc_image)
                # wait until the ffc image is actually loaded
                self.threadpool.waitForDone()
            self.pre_inv_process(preview=True)
            update_sidecar(self.currently_loaded_filename)
        else:
            if not new_edit_params and self.most_recent_change:
                diff_edit_params = self.most_recent_change
            else:
                diff_edit_params = new_edit_params
            # always reset this at this point; we should be processing the
            # "newest" change now
            self.most_recent_change = None
            difference = DeepDiff(self.edit_params, diff_edit_params)
            if difference:
                self.edit_params = diff_edit_params
                # update the global photo index
                PHOTO_INDEX[self.currently_loaded_filename]['edit_params'] = self.edit_params
                # eventually, we check the difference to update only where
                # a change has actually occurred
                changes = {}
                type_changes = {}
                if 'values_changed' in difference:
                    changes = difference['values_changed']
                if 'type_changes' in difference:
                    type_changes = difference['type_changes']
                # change occurred in pre_inv_process
                pre_inv_changes = ['root.ffc_image', 'root.rotation',
                                   'root.crop_ratio', 'root.crop_portrait',
                                   'root.crop_angle', 'root.crop_offset_x',
                                   'root.crop_offset_y', 'root.crop_width',
                                   'root.crop_height', 'root.base_color',
                                   'root.base_color[0]', 'root.base_color[1]',
                                   'root.base_color[2]']
                inv_changes = ['root.skip_inversion']
                ratio_changes = ['root.pivot', 'root.red_ratio',
                                 'root.blue_ratio', 'root.green_exponent',
                                 'root.bw_mode']
                grade_changes = ['root.red_gain', 'root.green_gain',
                                 'root.blue_gain', 'root.wb_red',
                                 'root.wb_green', 'root.wb_blue',
                                 'root.bpc', 'root.in_saturation']
                tonemap_changes = ['root.final_exposure', 'root.tonemap',
                                   'root.slope', 'root.offset', 'root.power',
                                   'root.sharpening', 'root.final_contrast',
                                   'root.lut', 'root.lut_name',
                                   'root.lut_input_cs', 'root.lut_output_cs',
                                   'root.tonemap_style', 'root.out_saturation',
                                   'root.agx_contrast', 'root.agx_shoulder', 'root.agx_toe',
                                   'root.noritsu_contrast',
                                   'root.frontier_contrast',
                                   'root.minilab_contrast',
                                   'root.minilab_shoulder', 'root.minilab_toe',
                                   'root.minilab_channel_weight']
                if 'root.ffc_image' in changes or 'root.ffc_image' in type_changes:
                    print("ffc_image changed!", file=sys.stderr)
                    if self.edit_params.ffc_image:
                        self.load_ffc_file(self.edit_params.ffc_image)
                        # wait until the ffc image is actually loaded
                        # this freezes the UI but it's quick enough that
                        # I don't care to design around it at the moment
                        self.threadpool.waitForDone()
                if any(key in changes for key in pre_inv_changes) or \
                   any(key in type_changes for key in pre_inv_changes):
                    self.pre_inv_process(preview=True)
                elif any(key in changes for key in inv_changes):
                    self.inv_process(preview=True)
                elif any(key in changes for key in ratio_changes):
                    self.ratio_process(preview=True)
                elif any(key in changes for key in grade_changes):
                    self.grade_process(preview=True)
                elif any(key in changes for key in tonemap_changes):
                    self.tonemap_process(preview=True)
                update_sidecar(self.currently_loaded_filename)
            

    def pre_inv_process(self, preview: bool = False):
        # set here, so we can guarantee that if this is running, the value has
        # been reset, and not in any potential non-processing stage
        self.processing_preview = True
        ep = self.edit_params

        def current():
            # pick image size and apply ffc
            if preview:
                (crop_x, crop_y, crop_w,
                 crop_h, rot_w, rot_h) = resolve_preview_crop(self.source_image.shape,
                                                              ep.crop_width,
                                                              ep.crop_height,
                                                              ep.crop_offset_x,
                                                              ep.crop_offset_y,
                                                              ep.crop_ratio,
                                                              ep.crop_portrait,
                                                              ep.rotation)
                vis_rect = self.vis_rect if (crop_w, crop_h) == self.current_crop_size else None
                view_scale = self.view_scale if vis_rect is not None else None
                roi, out_w, out_h = resolve_preview_target(crop_w, crop_h,
                                                           vis_rect, view_scale,
                                                           max_size=self.max_preview_size)
                self.rotation_inter = extract_preview_roi(self.source_mips,
                                                          ep.rotation,
                                                          ep.crop_angle,
                                                          crop_x, crop_y,
                                                          rot_w, rot_h,
                                                          roi, out_w, out_h)
                if ep.ffc_image and self.ffc_mips:
                    ffc_buf = extract_preview_roi(self.ffc_mips,
                                                  ep.rotation, ep.crop_angle,
                                                  crop_x, crop_y, rot_w, rot_h,
                                                  roi, out_w, out_h)
                    apply_ffc(self.rotation_inter, ffc_buf,
                              strength=self.ffc_median, makeup_gain=False,
                              out=self.rotation_inter)
                self.current_roi = roi
                self.current_crop_size = (crop_w, crop_h)
                self.preview_frame = (self.current_roi, self.current_crop_size)
                self.render_target = (roi, out_w, out_h, crop_w, crop_h)
            else:
                self.rotation_inter = self.source_image
                if ep.ffc_image and self.ffc_image is not None:
                    self.rotation_inter = apply_ffc(self.rotation_inter,
                                                    self.ffc_image)
                # apply crop and rotation
                self.rotation_inter = straighten_image(self.rotation_inter,
                                                       ep.crop_angle,
                                                       fast_mode=preview)
                self.rotation_inter = crop_image(self.rotation_inter,
                                                 ep.crop_width,
                                                 ep.crop_height,
                                                 ep.crop_offset_x,
                                                 ep.crop_offset_y,
                                                 ep.crop_ratio,
                                                 ep.crop_portrait)
                self.rotation_inter = rotate_image(self.rotation_inter,
                                                   ep.rotation)
            # apply white balance
            if ep.base_color is not None and ep.base_color.any():
                wb_adjustment = white_balance(self.rotation_inter,
                                              rgb_value=ep.base_color)
                self.pre_inv_inter = apply_gain(self.rotation_inter,
                                                wb_adjustment['values'])
            else:
                self.pre_inv_inter = self.rotation_inter

        def proceed():
            self.inv_process(preview)

        thread = self.threadpool.instantiate_thread(current)
        self.threadpool.active_threads[thread.thread_id] = thread
        thread.signals.result.connect(proceed)
        thread.signals.finished.connect(self.threadpool.remove_thread)
        self.threadpool.start(thread)

    def inv_process(self, preview: bool = False):
        self.processing_preview = True
        ep = self.edit_params

        def current():
            if not ep.skip_inversion:
                self.inv_inter = invert_to_density(self.pre_inv_inter)
                # calculate percentiles
                # reshape flattens height, width into 1D pixel array
                # this should probably be a separate function called only
                # when needed, not every loop through the pipeline
                array_1d = self.inv_inter.reshape(-1, 3)
                self.min_percentile = np.percentile(array_1d, 0.5, axis=0)
                self.max_percentile = np.percentile(array_1d, 99.8, axis=0)
            else:
                self.inv_inter = to_density(self.pre_inv_inter)

        def proceed():
            self.ratio_process(preview)

        thread = self.threadpool.instantiate_thread(current)
        self.threadpool.active_threads[thread.thread_id] = thread
        thread.signals.result.connect(proceed)
        thread.signals.finished.connect(self.threadpool.remove_thread)
        self.threadpool.start(thread)

    def ratio_process(self, preview: bool = False):
        self.processing_preview = True
        ep = self.edit_params

        def current():
            if not ep.skip_inversion:
                if not ep.bw_mode:
                    scale, shift = density_balance(self.inv_inter,
                                                   exponent=ep.green_exponent,
                                                   red_ratio=ep.red_ratio,
                                                   blue_ratio=ep.blue_ratio,
                                                   pivot=ep.pivot,
                                                   out_brightness=ep.pivot)
                    self.ratio_inter = apply_gain(self.inv_inter, scale['values'])
                    self.ratio_inter = apply_addition(self.ratio_inter, shift['values'])
                else:
                    scale, shift = density_balance(self.inv_inter,
                                                   exponent=ep.green_exponent,
                                                   red_ratio=1.0,
                                                   blue_ratio=1.0,
                                                   pivot=ep.pivot,
                                                   out_brightness=ep.pivot)
                    self.ratio_inter = apply_gain(self.inv_inter, scale['values'])
                    self.ratio_inter = apply_addition(self.ratio_inter, shift['values'])
            else:
                self.ratio_inter = self.inv_inter.copy()

        def proceed():
            self.grade_process(preview)

        thread = self.threadpool.instantiate_thread(current)
        self.threadpool.active_threads[thread.thread_id] = thread
        thread.signals.result.connect(proceed)
        thread.signals.finished.connect(self.threadpool.remove_thread)
        self.threadpool.start(thread)

    def grade_process(self, preview: bool = False):
        self.processing_preview = True
        ep = self.edit_params

        def current():
            self.grade_inter = self.ratio_inter.copy()
            self.grade_gain_inter = self.ratio_inter.copy()
            # first apply grade
            if not ep.bw_mode:
                # apply saturation BEFORE gain/offset
                self.grade_inter = apply_saturation(self.grade_inter,
                                                    ep.in_saturation)
                # gain
                gain_tuple = (ep.red_gain, ep.green_gain, ep.blue_gain)
                self.grade_inter = apply_gain(self.grade_inter, gain_tuple)
                self.grade_gain_inter = self.grade_inter.copy()
                # tune (addition)
                add_tuple = (ep.wb_red, ep.wb_green, ep.wb_blue)
                self.grade_inter = apply_addition(self.grade_inter, add_tuple)
            # then convert to luminance
            self.grade_inter = density_to_luminance(self.grade_inter)
            if ep.bw_mode:
                self.grade_inter = convert_to_grayscale_from_g(self.grade_inter)
            # apply black point compensation
            self.grade_inter = np.clip(self.grade_inter - ep.bpc,
                                       a_min=1e-3, a_max=None) / (1 - ep.bpc)

        def proceed():
            self.tonemap_process(preview)

        thread = self.threadpool.instantiate_thread(current)
        self.threadpool.active_threads[thread.thread_id] = thread
        thread.signals.result.connect(proceed)
        thread.signals.finished.connect(self.threadpool.remove_thread)
        self.threadpool.start(thread)

    def tonemap_process(self, preview: bool = False):
        self.processing_preview = True
        ep = self.edit_params

        def current():
            # apply ASC CDL
            # do this in the ACEScc colour space (logarithmic), then convert
            # back to linear rec.2020 for tonemapping
            self.final_preview = linear_to_ACEScct(self.grade_inter)
            self.final_preview = np.pow(np.maximum(self.final_preview * ep.slope + ep.offset, 0.0),
                                        ep.power)
            # apply sharpening while in ACEScct
            # sharpening in log space should help prevent dark haloing
            # calculate current render scale for accurate sharpening preview
            current_render_scale = self.final_preview.shape[1] / max(1.0, self.current_roi[2])
            self.final_preview = sharpen_image(self.final_preview,
                                               amount=ep.sharpening,
                                               scale=current_render_scale)
            self.final_preview = acescct_to_linear(self.final_preview)
            self.final_preview = apply_contrast(self.final_preview,
                                                ep.final_contrast)
            # apply final makeup gain
            # we first convert exposure from stops -> gain
            exposure_gain = math.pow(2, ep.final_exposure)
            if not ep.bw_mode:
                exposure_tuple = (exposure_gain,
                                  exposure_gain,
                                  exposure_gain)
                self.final_preview = apply_gain(self.final_preview, exposure_tuple)
            else:
                self.final_preview = apply_gain(self.final_preview, exposure_gain)
            # apply saturation immediately before tonemapping
            # this *should* preserve black levels a little more nicely
            self.final_preview = apply_saturation(self.final_preview,
                                                  ep.out_saturation)
            if ep.tonemap:
                if ep.tonemap_style == 'agx':
                    self.final_preview = agx_tonemap(self.final_preview,
                                                     contrast=ep.agx_contrast,
                                                     shoulder_power=ep.agx_shoulder,
                                                     toe_power=ep.agx_toe)
                elif ep.tonemap_style == 'tele':
                    self.final_preview = telecine_tonemap(self.final_preview)
                elif ep.tonemap_style == 'noritsu':
                    self.final_preview = standard_tonemap(self.final_preview,
                                                          gamma=ep.noritsu_contrast)
                elif ep.tonemap_style == 'frontier':
                    self.final_preview = standard_tonemap(self.final_preview,
                                                          channel_weight=1.0,
                                                          gamma=ep.frontier_contrast,
                                                          shoulder=1.22,
                                                          toe=0.98)
                elif ep.tonemap_style == 'minilab':
                    self.final_preview = standard_tonemap(self.final_preview,
                                                          channel_weight=ep.minilab_channel_weight,
                                                          gamma=ep.minilab_contrast,
                                                          shoulder=ep.minilab_shoulder,
                                                          toe=ep.minilab_toe)
                else:
                    self.final_preview = aces_tonemap(self.final_preview)
            if ep.lut:
                # hardcode temporarily for testing
                try:
                    lut_graded_image = apply_lut(self.final_preview,
                                                 ep.lut_input_cs,
                                                 ep.lut_output_cs,
                                                 ep.lut_name)
                    self.final_preview = lut_graded_image
                except Exception as e:
                    print(e, file=sys.stderr)
                    self.messageRaised.emit("ERROR: LUT file corrupted or not found!")

        def proceed():
            self.previewUpdated.emit()
            # we are now done with the preview!
            self.processing_preview = False
            # immediately retrigger, in case we have something in the queue
            if self.most_recent_change:
                self.process_image(None)

        thread = self.threadpool.instantiate_thread(current)
        self.threadpool.active_threads[thread.thread_id] = thread
        thread.signals.result.connect(proceed)
        thread.signals.finished.connect(self.threadpool.remove_thread)
        self.threadpool.start(thread)

    def save_final_image(self, image_to_save: str,
                         output_path: str = None,
                         image_format: str = "f16",
                         icc_profile: str = None):
        self.saveInitiated.emit()
        self.messageRaised.emit(f"Writing {image_to_save} to {output_path}...")
        print(f"Writing {image_to_save} to {output_path}...", file=sys.stderr)

        def process_and_save():
            working_image = load_raw_image(image_to_save)
            ep = EditParams()
            ep = load_params_from_sidecar(image_to_save)
            # pre-inversion
            # apply ffc
            if ep.ffc_image:
                loaded_ffc_raw = load_raw_image(ep.ffc_image)
                apply_ffc(working_image, loaded_ffc_raw, out=working_image)
                # immediately free memory
                del loaded_ffc_raw
            straighten_image(working_image,
                             ep.crop_angle,
                             fast_mode=False,
                             inplace=True)
            working_image = crop_image(working_image,
                                       ep.crop_width,
                                       ep.crop_height,
                                       ep.crop_offset_x,
                                       ep.crop_offset_y,
                                       ep.crop_ratio,
                                       ep.crop_portrait)
            working_image = rotate_image(working_image, ep.rotation)
            if ep.base_color is not None and ep.base_color.any():
                wb_adjustment = white_balance(working_image,
                                              rgb_value=ep.base_color)
                apply_gain(working_image, wb_adjustment['values'],
                           out=working_image)
            # inversion & ratio
            if not ep.skip_inversion:
                invert_to_density(working_image, out=working_image)
                red_ratio = ep.red_ratio
                blue_ratio = ep.blue_ratio
                if ep.bw_mode:
                    red_ratio = 1.0
                    blue_ratio = 1.0
                scale, shift = density_balance(working_image,
                                               exponent=ep.green_exponent,
                                               red_ratio=red_ratio,
                                               blue_ratio=blue_ratio,
                                               pivot=ep.pivot,
                                               out_brightness=ep.pivot)
                apply_gain(working_image, scale['values'], out=working_image)
                apply_addition(working_image, shift['values'],
                               out=working_image)
            else:
                to_density(working_image, out=working_image)
            # grade
            if not ep.bw_mode:
                apply_saturation(working_image, ep.in_saturation,
                                 out=working_image)
                gain_tuple = (ep.red_gain, ep.green_gain, ep.blue_gain)
                apply_gain(working_image, gain_tuple, out=working_image)
                add_tuple = (ep.wb_red, ep.wb_green, ep.wb_blue)
                apply_addition(working_image, add_tuple, out=working_image)
            density_to_luminance(working_image, out=working_image)
            if ep.bw_mode:
                working_image = convert_to_grayscale_from_g(working_image)
            # apply black point compensation
            working_image = np.clip(working_image - ep.bpc,
                                    a_min=1e-3, a_max=None) / (1 - ep.bpc)
            # tonemap
            # ASC CDL
            linear_to_ACEScct(working_image, out=working_image)
            np.pow(np.maximum(working_image * ep.slope + ep.offset, 0.0),
                   ep.power, out=working_image)
            # sharpening in log space
            sharpen_image(working_image, amount=ep.sharpening,
                          out=working_image)
            acescct_to_linear(working_image, out=working_image)
            apply_contrast(working_image, ep.final_contrast,
                           out=working_image)
            # apply final makeup gain
            exposure_gain = math.pow(2, ep.final_exposure)
            if not ep.bw_mode:
                exposure_tuple = (exposure_gain,
                                  exposure_gain,
                                  exposure_gain)
                apply_gain(working_image, exposure_tuple, out=working_image)
            else:
                working_image *= exposure_gain
            apply_saturation(working_image, ep.out_saturation,
                             out=working_image)
            if ep.tonemap:
                if ep.tonemap_style == 'agx':
                    agx_tonemap(working_image, out=working_image,
                                contrast=ep.agx_contrast,
                                shoulder_power=ep.agx_shoulder,
                                toe_power=ep.agx_toe)
                elif ep.tonemap_style == 'tele':
                    telecine_tonemap(working_image, out=working_image)
                elif ep.tonemap_style == 'noritsu':
                    standard_tonemap(working_image,
                                     gamma=ep.noritsu_contrast,
                                     out=working_image)
                elif ep.tonemap_style == 'frontier':
                    standard_tonemap(working_image,
                                     out=working_image,
                                     channel_weight=1.0,
                                     gamma=ep.frontier_contrast,
                                     shoulder=1.22,
                                     toe=0.98)
                elif ep.tonemap_style == 'minilab':
                    standard_tonemap(working_image,
                                     out=working_image,
                                     channel_weight=ep.minilab_channel_weight,
                                     gamma=ep.minilab_contrast,
                                     shoulder=ep.minilab_shoulder,
                                     toe=ep.minilab_toe)
                else:
                    aces_tonemap(working_image, out=working_image)
            if ep.lut:
                try:
                    lut_graded_image = apply_lut(working_image,
                                                 ep.lut_input_cs,
                                                 ep.lut_output_cs,
                                                 ep.lut_name)
                    working_image = lut_graded_image
                except Exception as e:
                    print(e, file=sys.stderr)
                    self.messageRaised.emit("ERROR: LUT file corrupted or not found!")
            # assign correct ICC profile
            save_profile = None
            icc_name = "Rec2020-elle-V4-g10.icc"
            if icc_profile == 'rec2020':
                if ep.bw_mode:
                    icc_name = "Gray-elle-V4-g10.icc"
            else:
                if ep.bw_mode:
                    icc_name = "Gray-elle-V4-g22.icc"
                else:
                    icc_name = "sRGB-elle-V4-g22.icc"
                # also convert image to sRGB format
                if working_image.ndim < 3:
                    convert_to_g22(working_image, out=working_image)
                else:
                    linear_to_sRGB(working_image, out=working_image)
            profile_path = "icc_profiles/" + icc_name
            try:
                with open(get_resource_path(profile_path), "rb") as icc_file:
                    save_profile = icc_file.read()
            except FileNotFoundError:
                print("Rec.2020 Profile not found on disk!", file=sys.stderr)
                self.messageRaised.emit("Rec.2020 profile not found on disk; "
                                        "image being saved with no profile.")
            save_image(working_image, output_path, image_format, save_profile)
            # immediately free memory
            del working_image
            self.saveFinished.emit()
            self.messageRaised.emit(f"Finished writing {image_to_save} to {output_path}.")

        thread = self.threadpool.instantiate_thread(process_and_save)
        self.threadpool.active_threads[thread.thread_id] = thread
        thread.signals.finished.connect(self.threadpool.remove_thread)
        self.threadpool.start(thread)

    def load_raw_file(self, image_path):
        # load raw image and resize it for the preview pane
        if image_path:
            # the function to be executed within a separate thread
            def init_func():
                raw = load_raw_image(image_path,
                                     fast_mode=True)
                self.currently_loaded_filename = image_path
                if image_path not in PHOTO_INDEX:
                    PHOTO_INDEX[image_path] = {}
                # we may have < 3 dimensions (depending on how image was loaded)
                # the *_ syntax lets us ignore any values we don't need
                height, width, *_ = raw.shape
                self.raw_width = width
                self.raw_height = height
                if width > height:
                    self.preview_scale = self.max_preview_size / width
                else:
                    self.preview_scale = self.max_preview_size / height
                # the image that we loaded *might* be grayscale (if tiff)
                # BUT, all functions operate under the assumption of 3 channels
                # stack one-channel images into three-channel images
                if raw.ndim < 3:
                    raw = np.stack((raw, raw, raw), axis=-1)
                self.rawLoaded.emit(image_path)
                return raw, image_path

            # the function to be executed upon thread completion
            def post_func(image_data_tuple):
                # we know it must exist now, since previous func added it
                name = image_data_tuple[1]
                ref = PHOTO_INDEX[name]
                self.source_image = image_data_tuple[0]
                self.source_mips = build_mips(self.source_image)
                self.vis_rect = None
                self.view_scale = None
                self.render_target = None
                if "edit_params" in ref:
                    print(f"Loading edit_params from memory for {name}.",
                          file=sys.stderr)
                    self.edit_params = ref['edit_params']
                else:
                    print(f"Loading edit_params from sidecar for {name}.",
                          file=sys.stderr)
                    self.edit_params = load_params_from_sidecar(name)
                    ref["edit_params"] = self.edit_params
                self.editParamsUpdated.emit()
                self.photoIndexUpdated.emit(name)
                self.process_image(self.edit_params, force_refresh=True)

            # dummy function; raise message in UI
            def error_func(e):
                exctype, value, error = e
                # tell user there's an issue
                self.messageRaised.emit("Error processing image!")

            # instantiate and run a thread
            # should split this out into its own function, surely
            thread = self.threadpool.instantiate_thread(init_func)
            self.threadpool.active_threads[thread.thread_id] = thread
            thread.signals.result.connect(post_func)
            thread.signals.error.connect(error_func)
            thread.signals.finished.connect(self.threadpool.remove_thread)
            self.threadpool.start(thread)

    @Slot()
    def load_ffc_file(self, image_path):
        # load raw file for flat-field correction
        if image_path:
            def init_func():
                self.messageRaised.emit(f"Loading FFC image from {image_path}...")
                image_data = load_raw_image(image_path,
                                            fast_mode=True)
                self.ffc_image = image_data
                self.ffc_median = float(np.median(self.ffc_image))
                self.ffc_mips = build_mips(image_data)
                self.messageRaised.emit("FFC image loaded from disk.")

            def error_func(e):
                exctype, value, error = e
                self.messageRaised.emit("Error processing FFC image!")

            thread = self.threadpool.instantiate_thread(init_func)
            self.threadpool.active_threads[thread.thread_id] = thread
            thread.signals.error.connect(error_func)
            thread.signals.finished.connect(self.threadpool.remove_thread)
            self.threadpool.start(thread)

    @Slot()
    def get_suggested_offset(self):
        # use grade inter (pre-tonemapping) to calculate
        luminance = convert_to_grayscale(self.grade_inter)
        return np.exp(np.mean(np.log(luminance)))

    @Slot()
    def pick_color_from_image(self, point_x, point_y,
                              stage: Stage, picker: ColorPicker):
        stage_mapping = {
            Stage.PRE_INV: self.rotation_inter,
            Stage.INV: self.pre_inv_inter,
            Stage.RATIO: self.inv_inter,
            Stage.GRADE: self.ratio_inter,
            Stage.GAIN_GRADE: self.grade_gain_inter,
        }
        # fetch from stage mapping, defaulting back to the grade inter
        buf = stage_mapping.get(stage, self.grade_inter)
        if buf is None or len(buf) == 0:
            return
        # pick color with roi-awareness
        roi_x0, roi_y0, roi_w, roi_h = self.current_roi
        buf_x = (point_x - roi_x0) * (buf.shape[1] / max(1.0, roi_w))
        buf_y = (point_y - roi_y0) * (buf.shape[0] / max(1.0, roi_h))
        value = average_sample_point(buf, buf_x, buf_y, 16)
        picker.update_color(value)

    @Slot()
    def set_max_preview_size(self, max_preview_size):
        self.max_preview_size = max_preview_size
