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
from scipy import ndimage
from PySide6.QtCore import QObject, Signal, Slot
from deepdiff import DeepDiff
from threads import WorkerThreadPool
from edit_params import EditParams, Stage
from processing import (load_raw_image, save_image, rotate_image,
                        straighten_image, crop_image,
                        white_balance, density_balance,
                        average_sample_point,
                        invert_to_density, to_density, density_to_luminance,
                        convert_to_grayscale_from_g, apply_addition,
                        apply_gain, apply_ffc)
from custom_widgets import ColorPicker
from colour_management import (aces_tonemap, linear_to_ACEScct,
                               acescct_to_linear, linear_to_sRGB,
                               convert_to_g22, apply_lut)
from sidecars import update_sidecar, load_params_from_sidecar
from global_vars import (PHOTO_INDEX,
                         DEFAULT_VIEWPORT_W, DEFAULT_VIEWPORT_H,
                         MIN_PREVIEW_SIZE)
from helpers import get_resource_path


def compute_crop_rect(src_shape: tuple[int, ...],
                      rotation, crop_width, crop_height,
                      crop_offset_x, crop_offset_y):
    """
    Compute a crop rectangle based purely on the shape of the input image,
    i.e. determine coords of a "cropped image" without actually cropping it
    to save processing time.
    """
    src_h, src_w = src_shape[:2]
    rot_k = int(rotation) % 4
    rot_h, rot_w = (src_h, src_w) if (rot_k % 2 == 0) else (src_w, src_h)
    if crop_width >= 1.0 and crop_height >= 1.0:
        return 0, 0, rot_w, rot_h, rot_w, rot_h
    target_w = max(1, min(rot_w, int(round(rot_w * crop_width))))
    target_h = max(1, min(rot_h, int(round(rot_h * crop_height))))
    center_x = (rot_w * 0.5) + (crop_offset_x * rot_w)
    center_y = (rot_h * 0.5) + (crop_offset_y * rot_h)
    start_x = max(0, min(int(round(center_x - target_w * 0.5)), rot_w - target_w))
    start_y = max(0, min(int(round(center_y - target_h * 0.5)), rot_h - target_h))
    return start_x, start_y, target_w, target_h, rot_w, rot_h


def resolve_preview_target(crop_w: int, crop_h: int,
                           vis_rect: tuple[float, float, float, float] | None,
                           view_scale: float | None):
    if vis_rect is None or view_scale is None or view_scale <= 0.0:
        # if these vars are none, we are probably running headless
        # fallback to defaults and render into a mini-viewport
        fit_scale = min(DEFAULT_VIEWPORT_W / max(1, crop_w),
                        DEFAULT_VIEWPORT_H / max(1, crop_h))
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
    roi = (float(ix0), float(iy0), float(rw), float(rh))
    return roi, out_w, out_h


# we must subclass QObject to leverage signals
class ProcessingPipeline(QObject):
    rawLoaded = Signal(str)
    saveInitiated = Signal()
    saveFinished = Signal()
    previewUpdated = Signal()
    editParamsUpdated = Signal()
    photoIndexUpdated = Signal()
    colorPicked = Signal(tuple[float, float, float])
    messageRaised = Signal(str)

    def __init__(self, max_preview_size=1280, analysis_inset=0.8):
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
        self.source_image = None
        self.source_image_small = None
        self.final_preview = None
        self.preview_frame = None
        self.max_preview_size = max_preview_size
        self.preview_scale = 1.0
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

    # perform a deep comparison of self.edit_params and the new EditParams
    # passed in to determine where in the pipeline the reprocess needs to occur
    def process_image(self, new_edit_params: EditParams | None,
                      force_refresh=False):
        if self.processing_preview:
            if new_edit_params:
                self.most_recent_change = new_edit_params
            print("Already processing; rejecting and waiting!", file=sys.stderr)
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
                                 'root.bpc']
                tonemap_changes = ['root.final_exposure', 'root.tonemap',
                                   'root.slope', 'root.offset', 'root.power',
                                   'root.final_contrast', 'root.lut',
                                   'root.lut_name', 'root.lut_input_cs',
                                   'root.lut_output_cs']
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
                self.rotation_inter = self.source_image_small
            else:
                self.rotation_inter = self.source_image
            if ep.ffc_image:
                if preview and self.ffc_image_small is not None:
                    self.rotation_inter = apply_ffc(self.rotation_inter,
                                                    self.ffc_image_small)
                elif self.ffc_image is not None:
                    self.rotation_inter = apply_ffc(self.rotation_inter,
                                                    self.ffc_image)
            # apply rotation
            self.rotation_inter = rotate_image(self.rotation_inter,
                                               ep.rotation)
            self.rotation_inter = straighten_image(self.rotation_inter,
                                                   ep.crop_angle,
                                                   fast_mode=preview)
            self.rotation_inter = crop_image(self.rotation_inter,
                                             ep.crop_width,
                                             ep.crop_height,
                                             ep.crop_offset_x,
                                             ep.crop_offset_y)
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
            self.final_preview = acescct_to_linear(self.final_preview)
            self.final_preview = np.pow(self.final_preview, ep.final_contrast)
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
            if ep.tonemap:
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
            working_image = rotate_image(working_image, ep.rotation)
            straighten_image(working_image,
                             ep.crop_angle,
                             fast_mode=False,
                             inplace=True)
            working_image = crop_image(working_image,
                                       ep.crop_width,
                                       ep.crop_height,
                                       ep.crop_offset_x,
                                       ep.crop_offset_y)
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
            acescct_to_linear(working_image, out=working_image)
            np.pow(working_image, ep.final_contrast, out=working_image)
            # apply final makeup gain
            exposure_gain = math.pow(2, ep.final_exposure)
            if not ep.bw_mode:
                exposure_tuple = (exposure_gain,
                                  exposure_gain,
                                  exposure_gain)
                apply_gain(working_image, exposure_tuple, out=working_image)
            else:
                working_image *= exposure_gain
            if ep.tonemap:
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
                # order == filter quality (0 - 5, 0 is fastest)
                scaled_raw = ndimage.zoom(raw, (self.preview_scale,
                                                self.preview_scale, 1), order=1)
                self.rawLoaded.emit(image_path)
                return raw, scaled_raw, image_path

            # the function to be executed upon thread completion
            def post_func(image_data_tuple):
                # we know it must exist now, since previous func added it
                name = image_data_tuple[2]
                ref = PHOTO_INDEX[name]
                self.source_image = image_data_tuple[0]
                self.source_image_small = image_data_tuple[1]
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
                self.photoIndexUpdated.emit()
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
                self.ffc_image_small = ndimage.zoom(image_data,
                                                    (self.preview_scale,
                                                     self.preview_scale, 1),
                                                    order=0)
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
    def pick_color_from_image(self, point_x, point_y,
                              stage: Stage, picker: ColorPicker):
        if stage == Stage.PRE_INV:
            value = average_sample_point(self.rotation_inter,
                                         point_x, point_y, 16)
            picker.update_color(value)
        elif stage == Stage.INV:
            value = average_sample_point(self.pre_inv_inter,
                                         point_x, point_y, 16)
            picker.update_color(value)
        elif stage == Stage.RATIO:
            value = average_sample_point(self.inv_inter,
                                         point_x, point_y, 16)
            picker.update_color(value)
        elif stage == Stage.GRADE:
            value = average_sample_point(self.ratio_inter,
                                         point_x, point_y, 16)
            picker.update_color(value)
        elif stage == Stage.GAIN_GRADE:
            value = average_sample_point(self.grade_gain_inter,
                                         point_x, point_y, 16)
            picker.update_color(value)
        else:
            value = average_sample_point(self.grade_inter,
                                         point_x, point_y, 16)
            picker.update_color(value)

    @Slot()
    def set_max_preview_size(self, max_preview_size):
        self.max_preview_size = max_preview_size
        self.load_raw_file(self.currently_loaded_filename)
