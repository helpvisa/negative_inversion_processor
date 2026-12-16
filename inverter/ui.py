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
import time
import psutil
import numpy as np
from pathlib import Path
from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import (QImage, QPixmap,
                           QPalette, QColor,
                           QTransform,
                           QShortcut)
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget,
                               QVBoxLayout, QHBoxLayout,
                               QLabel, QPushButton, QFileDialog, QDialog,
                               QGraphicsScene, QSplitter,
                               QCheckBox, QGroupBox, QScrollArea, QComboBox,
                               QSizePolicy, QListWidget, QAbstractItemView,
                               QMessageBox, QMenu, QInputDialog, QLineEdit)
from colour import cctf_encoding
from custom_widgets import ImageView, LabeledSlider, ColorPicker
from colour_management import (linear_to_sRGB, get_supported_colour_profiles,
                               linear_to_ACEScct)
from edit_params import EditParams, Stage
from pipeline import ProcessingPipeline
from processing import estimate_inversion_ratios
from sidecars import load_params_from_sidecar, update_sidecar
from global_vars import (GLOBAL_FLAGS, PHOTO_INDEX, SAVE_FORMATS,
                         RAW_EXTENSIONS, PREVIEW_SIZES, RATIOS,
                         DEFAULT_VIEWPORT_W, DEFAULT_VIEWPORT_H)
from helpers import get_resource_path


# some global variables for tracking information about the current session
CLIPBOARD = None
LOADED_RAW_PATH = None
CURRENT_IMAGE_SOURCE_DATA = []
PIPELINE: ProcessingPipeline = ProcessingPipeline()


# --- UI Definitions
# derive from QWidget to create a custom updateable image class
class PrimaryImageView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(300, 200)
        self.fit_on_next_frame = True

        PIPELINE.rawLoaded.connect(self.on_raw_loaded)
        PIPELINE.previewUpdated.connect(self.update_image)

        # configure QGraphicsScene and ImageView
        self.layout = QHBoxLayout()
        self.scene = QGraphicsScene(0, 0,
                                    DEFAULT_VIEWPORT_W, DEFAULT_VIEWPORT_H)
        self.view = ImageView(self.scene)
        self.view.viewportChanged.connect(self.sync_viewport_to_pipeline)
        # configure preview image itself
        self.preview_pixmap = self.scene.addPixmap(QPixmap(1200, 800))
        self.preview_pixmap.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.preview_pixmap.setPos(0, 0)
        self.layout.addWidget(self.view)
        self.setLayout(self.layout)

    @Slot()
    def on_raw_loaded(self, *_):
        self.fit_on_next_frame = True

    @Slot()
    def sync_viewport_to_pipeline(self):
        vp = self.view.viewport().rect()
        if vp.width() <= 1 or vp.height() <= 1:
            return
        scene_rect = self.view.mapToScene(vp).boundingRect()
        vis_rect = (scene_rect.x(), scene_rect.y(),
                    scene_rect.width(), scene_rect.height())
        # ensure HIDPI displays render 1:1 pixels
        view_scale = self.view.transform().m11() * self.view.devicePixelRatioF()
        PIPELINE.update_viewport(vis_rect, view_scale, render=True)

    def apply_pixmap_frame(self, preview_image: np.ndarray,
                           roi: tuple[float, float, float, float],
                           crop_size: tuple[int, int], center: bool):
        crop_w, crop_h = crop_size
        current_rect = self.scene.sceneRect()
        size_changed = (int(current_rect.width()) != crop_w or
                        int(current_rect.height()) != crop_h)
        if size_changed:
            self.scene.setSceneRect(0, 0, crop_w, crop_h)
        # preview image is assumed to be uint8
        h, w = preview_image.shape[:2]
        q_image = QImage(preview_image, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        roi_x0, roi_y0, roi_w, roi_h = roi
        self.preview_pixmap.setPixmap(QPixmap.fromImage(q_image))
        self.preview_pixmap.setPos(roi_x0, roi_y0)
        sx = roi_w / max(1, q_image.width())
        sy = roi_h / max(1, q_image.height())
        self.preview_pixmap.setTransform(QTransform.fromScale(sx, sy))

        if self.fit_on_next_frame or (size_changed and self.view._auto_fit):
            self.fit_on_next_frame = False
            self.view.fit_scene()
        if center:
            self.view.centerOn(self.scene.sceneRect().center())

    @Slot()
    def update_image(self, center=False):
        """
        Modify numpy pixel data array and update the GUI to display the new
        image
        """
        frame = PIPELINE.preview_frame
        if frame is None:
            return
        roi, crop_size = frame

        def process():
            preview_image = PIPELINE.final_preview.copy()
            if preview_image.ndim < 3:
                preview_image = np.stack((preview_image,
                                          preview_image,
                                          preview_image), axis=-1)
            linear_to_sRGB(preview_image, out=preview_image)
            np.clip(preview_image, a_min=0, a_max=1, out=preview_image)
            display_image = np.ascontiguousarray(np.multiply(preview_image, 255).astype(np.uint8),
                                                 dtype=np.uint8)
            # immediately free memory
            del preview_image
            return display_image

        def finish(display_image):
            self.apply_pixmap_frame(display_image, roi, crop_size, center)

        thread = PIPELINE.threadpool.instantiate_thread(process)
        PIPELINE.threadpool.active_threads[thread.thread_id] = thread
        thread.signals.result.connect(finish)
        thread.signals.finished.connect(PIPELINE.threadpool.remove_thread)
        PIPELINE.threadpool.start(thread)


class ToolPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(300)
        # track all the active tools
        self.tools = []
        # --- top-level tools layout
        self.layout = QVBoxLayout()
        self.layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        # -- no associated layout (generics)
        self.copy_params_button = QPushButton("Copy Parameters")
        self.paste_params_button = QPushButton("Paste Parameters")
        self.layout.addWidget(self.copy_params_button)
        self.layout.addWidget(self.paste_params_button)
        # --- pre-inversion layout (orientation and initial white balance)
        pre_inversion_groupbox = QGroupBox("Pre-Inversion")
        pre_inversion_layout = QVBoxLayout()
        self.ffc_layout = QHBoxLayout()
        self.ffc_label = QLabel("No FFC image loaded.")
        self.ffc_button = QPushButton("Load FFC")
        self.ffc_layout.addWidget(self.ffc_label)
        self.ffc_layout.addWidget(self.ffc_button)
        self.crop_angle_slider = LabeledSlider("Straighten",
                                               -25.0, 25.0, 0.0, 500)
        self.crop_ratio_layout = QHBoxLayout()
        self.crop_ratio_combobox = QComboBox()
        for item in RATIOS:
            self.crop_ratio_combobox.addItem(item['display'],
                                             userData=item['data'])
        self.crop_ratio_combobox.setCurrentText("Freeform")
        self.crop_portrait_checkbox = QCheckBox("Flip Crop Orientation")
        self.crop_ratio_layout.addWidget(self.crop_ratio_combobox)
        self.crop_ratio_layout.addWidget(self.crop_portrait_checkbox)
        self.crop_ratio_layout.addStretch()
        self.crop_size_layout = QHBoxLayout()
        self.crop_width_slider = LabeledSlider("Crop Width",
                                               0.0, 1.0, 1.0, 1000)
        self.crop_height_slider = LabeledSlider("Crop Height",
                                               0.0, 1.0, 1.0, 1000)
        self.crop_size_layout.addWidget(self.crop_width_slider)
        self.crop_size_layout.addWidget(self.crop_height_slider)
        self.crop_offset_layout = QHBoxLayout()
        self.crop_offset_x_slider = LabeledSlider("Center X Offset",
                                                  -0.5, 0.5, 0.0, 2000)
        self.crop_offset_y_slider = LabeledSlider("Center Y Offset",
                                                  -0.5, 0.5, 0.0, 2000)
        self.crop_offset_layout.addWidget(self.crop_offset_x_slider)
        self.crop_offset_layout.addWidget(self.crop_offset_y_slider)
        self.pre_inv_orientation_layout = QHBoxLayout()
        self.pre_inv_rotate_left = QPushButton("Rotate Left")
        self.pre_inv_rotate_right = QPushButton("Rotate Right")
        self.pre_inv_orientation_layout.addWidget(self.pre_inv_rotate_left)
        self.pre_inv_orientation_layout.addWidget(self.pre_inv_rotate_right)
        self.base_color_layout = QHBoxLayout()
        self.pre_inv_wb_red = LabeledSlider("Base R",
                                            0.0, 2.0, 1.0, 1000,
                                            "#ff8888")
        self.pre_inv_wb_green = LabeledSlider("Base G",
                                              0.0, 2.0, 1.0, 1000,
                                              "#88ff88")
        self.pre_inv_wb_blue = LabeledSlider("Base B",
                                             0.0, 2.0, 1.0, 1000,
                                             "#8888ff")
        self.base_color_layout.addWidget(self.pre_inv_wb_blue)
        self.base_color_layout.addWidget(self.pre_inv_wb_green)
        self.base_color_layout.addWidget(self.pre_inv_wb_red)
        self.pre_inv_wb_picker = ColorPicker("Dmin - Base Color", Stage.PRE_INV,
                                             hide_value=True)
        pre_inversion_layout.addLayout(self.ffc_layout)
        pre_inversion_layout.addWidget(self.crop_angle_slider)
        pre_inversion_layout.addLayout(self.crop_ratio_layout)
        pre_inversion_layout.addLayout(self.crop_size_layout)
        pre_inversion_layout.addLayout(self.crop_offset_layout)
        pre_inversion_layout.addLayout(self.pre_inv_orientation_layout)
        pre_inversion_layout.addLayout(self.base_color_layout)
        pre_inversion_layout.addWidget(self.pre_inv_wb_picker)
        pre_inversion_groupbox.setLayout(pre_inversion_layout)
        self.tools.extend([self.crop_angle_slider,
                           self.crop_ratio_combobox,
                           self.crop_portrait_checkbox,
                           self.crop_width_slider,
                           self.crop_height_slider,
                           self.crop_offset_x_slider,
                           self.crop_offset_y_slider,
                           self.pre_inv_rotate_left,
                           self.pre_inv_rotate_right,
                           self.pre_inv_wb_red,
                           self.pre_inv_wb_green,
                           self.pre_inv_wb_blue,
                           self.pre_inv_wb_picker])
        # --- inversion tools layout
        inversion_groupbox = QGroupBox("Inversion")
        inversion_layout = QVBoxLayout()
        checkbox_layout = QHBoxLayout()
        self.skip_inversion_checkbox = QCheckBox("Skip Inversion")
        self.skip_inversion_checkbox.setCheckState(Qt.CheckState.Unchecked)
        self.bw_checkbox = QCheckBox("Black and White")
        self.bw_checkbox.setCheckState(Qt.CheckState.Unchecked)
        checkbox_layout.addWidget(self.skip_inversion_checkbox)
        checkbox_layout.addWidget(self.bw_checkbox)
        self.pivot_slider = LabeledSlider("Pivot",
                                          0.0, 2.0, 0.745, 300)
        self.red_ratio_slider = LabeledSlider("Red Ratio",
                                              0.0, 3.0, 1.36, 300,
                                              "#ffcccc")
        self.blue_ratio_slider = LabeledSlider("Blue Ratio",
                                               0.0, 3.0, 0.86, 300,
                                               "#ccccff")
        self.contrast_slider = LabeledSlider("Development Time",
                                             0.0, 5.0, 1.0, 300)
        self.estimate_ratios_button = QPushButton("Estimate Ratios (Zoom Dependent)")
        inversion_layout.addLayout(checkbox_layout)
        # inversion_layout.addWidget(self.pivot_picker)
        inversion_layout.addWidget(self.pivot_slider)
        inversion_layout.addWidget(self.blue_ratio_slider)
        inversion_layout.addWidget(self.red_ratio_slider)
        inversion_layout.addWidget(self.estimate_ratios_button)
        inversion_layout.addWidget(self.contrast_slider)
        inversion_groupbox.setLayout(inversion_layout)
        self.tools.extend([self.skip_inversion_checkbox,
                           self.bw_checkbox,
                           # self.pivot_picker,
                           self.pivot_slider,
                           self.red_ratio_slider,
                           self.blue_ratio_slider,
                           self.estimate_ratios_button,
                           self.contrast_slider])
        # --- user grading
        custom_grading_groupbox = QGroupBox("Grading")
        custom_grading_layout = QVBoxLayout()
        extra_grade_layout = QHBoxLayout()
        self.in_saturation_slider = LabeledSlider("In Saturation",
                                                  0.0, 2.0, 1.0, 500)
        self.bpc_slider = LabeledSlider("Black Point",
                                        0.0, 0.1, 0.0, 50000,
                                        "#111111")
        extra_grade_layout.addWidget(self.in_saturation_slider)
        extra_grade_layout.addWidget(self.bpc_slider)
        grading_gain_layout = QHBoxLayout()
        self.red_gain_slider = LabeledSlider("R Gain",
                                             0.0, 2.0, 1.0, 1000,
                                             "#ff0000")
        self.green_gain_slider = LabeledSlider("G Gain",
                                               0.0, 2.0, 1.0, 1000,
                                               "#00ff00")
        self.blue_gain_slider = LabeledSlider("B Gain",
                                              0.0, 2.0, 1.0, 1000,
                                              "#0000ff")
        grading_gain_layout.addWidget(self.blue_gain_slider)
        grading_gain_layout.addWidget(self.green_gain_slider)
        grading_gain_layout.addWidget(self.red_gain_slider)
        grading_tune_layout = QHBoxLayout()
        self.red_tune_slider = LabeledSlider("R Offset",
                                             -1.0, 1.0, 0.0, 1000,
                                             "#ffeeee")
        self.green_tune_slider = LabeledSlider("G Offset",
                                               -1.0, 1.0, 0.0, 1000,
                                               "#eeffee")
        self.blue_tune_slider = LabeledSlider("B Offset",
                                              -1.0, 1.0, 0.0, 1000,
                                              "#eeeeff")
        grading_tune_layout.addWidget(self.blue_tune_slider)
        grading_tune_layout.addWidget(self.green_tune_slider)
        grading_tune_layout.addWidget(self.red_tune_slider)
        self.grading_wb_picker = ColorPicker("Pick White Balance", Stage.GAIN_GRADE,
                                             hide_value=True)
        custom_grading_layout.addLayout(extra_grade_layout)
        custom_grading_layout.addLayout(grading_gain_layout)
        custom_grading_layout.addLayout(grading_tune_layout)
        custom_grading_layout.addWidget(self.grading_wb_picker)
        custom_grading_groupbox.setLayout(custom_grading_layout)
        self.tools.extend([self.in_saturation_slider,
                           self.bpc_slider,
                           self.red_gain_slider,
                           self.green_gain_slider,
                           self.blue_gain_slider,
                           self.red_tune_slider,
                           self.green_tune_slider,
                           self.blue_tune_slider,
                           self.grading_wb_picker])
        # --- tonemapping and final output
        tonemap_groupbox = QGroupBox("Tonemapping and Output")
        tonemap_layout = QVBoxLayout()
        cdl_layout = QHBoxLayout()
        look_tweak_layout = QHBoxLayout()
        final_adjustments_layout = QHBoxLayout()
        tonemap_checkbox_layout = QHBoxLayout()
        lut_label_layout = QHBoxLayout()
        lut_layout = QHBoxLayout()
        self.slope_slider = LabeledSlider("Slope",
                                          0.2, 2.0, 1.0, 2000,
                                          "#ababab")
        self.offset_slider = LabeledSlider("Offset",
                                           -1.0, 1.0, 0.0, 2000,
                                           "#000000")
        self.power_slider = LabeledSlider("Power",
                                          0.1, 2.0, 1.0, 2000,
                                          "#efefef")
        cdl_layout.addWidget(self.slope_slider)
        cdl_layout.addWidget(self.offset_slider)
        cdl_layout.addWidget(self.power_slider)
        self.out_saturation_slider = LabeledSlider("Out Saturation",
                                                   0.0, 2.0, 1.0, 500)
        self.sharpening_slider = LabeledSlider("Sharpening",
                                               0.0, 2.0, 0.0, 500)
        look_tweak_layout.addWidget(self.out_saturation_slider)
        look_tweak_layout.addWidget(self.sharpening_slider)
        self.final_contrast_slider = LabeledSlider("Final Contrast",
                                                   0.1, 5.0, 1.0, 500,
                                                   "#ffffff")
        self.exposure_slider = LabeledSlider("Exposure (Stops)",
                                             -10.0, 10.0, 0.0, 400)
        final_adjustments_layout.addWidget(self.final_contrast_slider)
        final_adjustments_layout.addWidget(self.exposure_slider)
        self.tonemap_checkbox = QCheckBox("Apply Tonemapping")
        self.tonemap_combobox = QComboBox()
        self.tonemap_combobox.addItem("AgX (darktable)", userData="agx")
        self.tonemap_combobox.addItem("ACES", userData="aces")
        self.tonemap_combobox.addItem("Telecine", userData="tele")
        self.tonemap_combobox.addItem("Noritsu", userData="noritsu")
        self.tonemap_combobox.addItem("Frontier", userData="frontier")
        self.tonemap_combobox.addItem("Minilab", userData="minilab")
        self.tonemap_combobox.setCurrentIndex(0)
        # various contrast sliders for the different tonemappers
        tonemap_contrast_layout = QVBoxLayout()
        agx_layout = QHBoxLayout()
        self.agx_contrast_slider = LabeledSlider("AgX Contrast",
                                                 1.0, 7.0, 3.0, 500)
        self.agx_shoulder_slider = LabeledSlider("AgX Shoulder",
                                                 0.1, 5.0, 1.8, 500)
        self.agx_toe_slider = LabeledSlider("AgX Toe",
                                            0.1, 5.0, 2.4, 500)
        agx_layout.addWidget(self.agx_contrast_slider)
        agx_layout.addWidget(self.agx_shoulder_slider)
        agx_layout.addWidget(self.agx_toe_slider)
        self.noritsu_contrast_slider = LabeledSlider("Noritsu Curve Gamma",
                                                     0.25, 5.0, 1.08, 500)
        self.frontier_contrast_slider = LabeledSlider("Frontier Curve Gamma",
                                                      0.25, 5.0, 1.34, 500)
        minilab_layout = QHBoxLayout()
        self.minilab_contrast_slider = LabeledSlider("Curve Gamma",
                                                     0.25, 5.0, 1.2, 500)
        self.minilab_shoulder_slider = LabeledSlider("Curve Shoulder",
                                                     0.1, 3.0, 1.0, 500)
        self.minilab_toe_slider = LabeledSlider("Curve Toe",
                                                0.1, 3.0, 1.0, 500)
        self.minilab_weight_slider = LabeledSlider("Channel Weight",
                                                   0.0, 1.0, 0.0, 500)
        minilab_layout.addWidget(self.minilab_contrast_slider)
        minilab_layout.addWidget(self.minilab_shoulder_slider)
        minilab_layout.addWidget(self.minilab_toe_slider)
        minilab_layout.addWidget(self.minilab_weight_slider)
        # disable noritsu and frontier sliders by default since agx is default
        self.noritsu_contrast_slider.setVisible(False)
        self.frontier_contrast_slider.setVisible(False)
        self.minilab_contrast_slider.setVisible(False)
        self.minilab_shoulder_slider.setVisible(False)
        self.minilab_toe_slider.setVisible(False)
        self.minilab_weight_slider.setVisible(False)
        tonemap_contrast_layout.addLayout(agx_layout)
        tonemap_contrast_layout.addWidget(self.noritsu_contrast_slider)
        tonemap_contrast_layout.addWidget(self.frontier_contrast_slider)
        tonemap_contrast_layout.addLayout(minilab_layout)
        self.lut_checkbox = QCheckBox("Apply LUT")
        tonemap_checkbox_layout.addWidget(self.tonemap_checkbox)
        tonemap_checkbox_layout.addWidget(self.tonemap_combobox)
        tonemap_checkbox_layout.addStretch()
        self.lut_input_combobox_label = QLabel("LUT Input Colourspace")
        self.lut_input_combobox = QComboBox()
        self.lut_output_combobox_label = QLabel("LUT Output Colourspace")
        self.lut_output_combobox = QComboBox()
        # add all known profiles in colour_science library to comboboxes
        supported_profiles = get_supported_colour_profiles()
        for entry in supported_profiles:
            self.lut_input_combobox.addItem(entry, userData=entry)
            self.lut_output_combobox.addItem(entry, userData=entry)
        self.lut_input_combobox.setCurrentIndex(0)
        self.lut_output_combobox.setCurrentIndex(0)
        lut_label_layout.addWidget(self.lut_input_combobox_label)
        lut_label_layout.addWidget(self.lut_output_combobox_label)
        lut_layout.addWidget(self.lut_input_combobox)
        lut_layout.addWidget(self.lut_output_combobox)
        lut_selection_layout = QHBoxLayout()
        self.lut_selection_label = QLabel("NO LUT.")
        self.lut_selection_button = QPushButton("Load LUT")
        lut_selection_layout.addWidget(self.lut_selection_label)
        lut_selection_layout.addWidget(self.lut_selection_button)
        tonemap_layout.addLayout(cdl_layout)
        tonemap_layout.addLayout(look_tweak_layout)
        tonemap_layout.addLayout(final_adjustments_layout)
        tonemap_layout.addLayout(tonemap_checkbox_layout)
        tonemap_layout.addLayout(tonemap_contrast_layout)
        tonemap_layout.addWidget(self.lut_checkbox)
        tonemap_layout.addLayout(lut_label_layout)
        tonemap_layout.addLayout(lut_layout)
        tonemap_layout.addLayout(lut_selection_layout)
        tonemap_groupbox.setLayout(tonemap_layout)
        self.tools.extend([self.slope_slider,
                           self.offset_slider,
                           self.power_slider,
                           self.out_saturation_slider,
                           self.sharpening_slider,
                           self.final_contrast_slider,
                           self.exposure_slider,
                           self.tonemap_checkbox,
                           self.tonemap_combobox,
                           self.agx_contrast_slider,
                           self.agx_shoulder_slider,
                           self.agx_toe_slider,
                           self.noritsu_contrast_slider,
                           self.frontier_contrast_slider,
                           self.minilab_contrast_slider,
                           self.minilab_shoulder_slider,
                           self.minilab_toe_slider,
                           self.minilab_weight_slider,
                           self.lut_checkbox,
                           self.lut_input_combobox,
                           self.lut_output_combobox])
        # --- add all layouts
        self.layout.addWidget(pre_inversion_groupbox)
        self.layout.addWidget(inversion_groupbox)
        self.layout.addWidget(custom_grading_groupbox)
        self.layout.addWidget(tonemap_groupbox)
        self.setLayout(self.layout)


class EditingDisplay(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        # internal tracking vars
        self.edit_params = EditParams()

        # image preview / canvas
        self.image_preview = PrimaryImageView(self)
        ip = self.image_preview
        self.performing_batch_export = False
        self.images_to_export = 0
        self.images_exported = 0
        self.current_active_export_threads = 0

        # create tool panel earlier so we can target it in shortcuts
        self.tool_panel = ToolPanel()
        tp = self.tool_panel

        # keyboard controls for mouseless control
        self.current_slider_target = None
        # next image
        QShortcut("Space", self, activated=self.load_next_image)
        QShortcut("Right", self, activated=self.load_next_image)
        # previous image
        QShortcut("Shift+Space", self, activated=self.load_prev_image)
        QShortcut("Backspace", self, activated=self.load_prev_image)
        QShortcut("Left", self, activated=self.load_prev_image)
        # rotate 90deg left/right
        QShortcut("[", self, activated=lambda: self.update_rotation(1))
        QShortcut("]", self, activated=lambda: self.update_rotation(-1))
        # straightening and cropping controls
        QShortcut("I", self, activated=lambda: self.increase_any_slider(tp.crop_angle_slider))
        QShortcut("U", self, activated=lambda: self.decrease_any_slider(tp.crop_angle_slider))
        QShortcut("L", self, activated=lambda: self.increase_any_slider(tp.crop_offset_x_slider))
        QShortcut("H", self, activated=lambda: self.decrease_any_slider(tp.crop_offset_x_slider))
        QShortcut("J", self, activated=lambda: self.increase_any_slider(tp.crop_offset_y_slider))
        QShortcut("K", self, activated=lambda: self.decrease_any_slider(tp.crop_offset_y_slider))
        QShortcut("Ctrl+H", self, activated=lambda: self.increase_any_slider(tp.crop_width_slider))
        QShortcut("Ctrl+L", self, activated=lambda: self.decrease_any_slider(tp.crop_width_slider))
        QShortcut("Ctrl+J", self, activated=lambda: self.increase_any_slider(tp.crop_height_slider))
        QShortcut("Ctrl+K", self, activated=lambda: self.decrease_any_slider(tp.crop_height_slider))
        # inversion checkboxes
        QShortcut("Y", self, activated=lambda: self.toggle_any_checkbox(tp.skip_inversion_checkbox))
        QShortcut("O", self, activated=lambda: self.toggle_any_checkbox(tp.bw_checkbox))
        # select targets
        QShortcut("A", self, activated=self.untarget_slider)
        QShortcut("Z", self, activated=lambda: self.target_slider(tp.contrast_slider))
        QShortcut("Q", self, activated=lambda: self.target_slider(tp.final_contrast_slider))
        QShortcut("W", self, activated=lambda: self.target_slider(tp.blue_tune_slider))
        QShortcut("E", self, activated=lambda: self.target_slider(tp.green_tune_slider))
        QShortcut("R", self, activated=lambda: self.target_slider(tp.red_tune_slider))
        QShortcut("T", self, activated=lambda: self.target_slider(tp.exposure_slider))
        QShortcut("X", self, activated=lambda: self.target_slider(tp.slope_slider))
        QShortcut("C", self, activated=lambda: self.target_slider(tp.offset_slider))
        QShortcut("V", self, activated=lambda: self.target_slider(tp.power_slider))
        QShortcut("B", self, activated=lambda: self.target_slider(tp.sharpening_slider))
        # affect density of targeted control
        QShortcut("S", self, activated=self.decrease_target)
        QShortcut("D", self, activated=self.reset_target)
        QShortcut("F", self, activated=self.increase_target)
        # tonemapping checkboxes
        QShortcut("N", self, activated=lambda: self.toggle_any_checkbox(tp.tonemap_checkbox))
        QShortcut("M", self, activated=lambda: self.toggle_any_checkbox(tp.lut_checkbox))
        # copy and paste params
        QShortcut("Ctrl+C", self, activated=self.copy_parameters)
        QShortcut("Ctrl+V", self, activated=self.paste_parameters)
        QShortcut("Ctrl+Shift+V", self, activated=self.paste_parameters_to_entire_index)
        QShortcut("Ctrl+Return", self, activated=self.open_save_dialog)
        QShortcut("Ctrl+Shift+Return", self, activated=self.open_batch_export_dialog)
        # automation shortcuts
        # set ratios automatically
        QShortcut("Ctrl+E", self, activated=self.estimate_ratios)
        # set offset density automatically
        QShortcut("Ctrl+D", self, activated=self.automate_offset)
        # switch between tonemappers and version easily
        QShortcut("Ctrl+Up", self, activated=self.prev_tonemapper)
        QShortcut("Ctrl+Down", self, activated=self.next_tonemapper)
        QShortcut("Ctrl+PgUp", self, activated=self.prev_version)
        QShortcut("Ctrl+PgDown", self, activated=self.next_version)
        QShortcut("Ctrl+N", self, activated=self.add_version)
        QShortcut("Ctrl+R", self, activated=self.remove_version)

        # UI controls
        self.current_file_label = QLabel("NO FILE LOADED")
        self.current_file_label.setSizePolicy(QSizePolicy.Policy.Preferred,
                                              QSizePolicy.Policy.Fixed)
        self.current_file_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.load_button = QPushButton("Load Image")
        self.load_folder_button = QPushButton("Load Roll (Folder)")
        self.paste_parameters_to_roll_button = QPushButton("Paste Current Parameters to Entire Roll")
        self.preview_quality_label = QLabel("Preview Quality")
        self.preview_quality_combobox = QComboBox()
        for item in PREVIEW_SIZES:
            self.preview_quality_combobox.addItem(item['display'],
                                                  userData=item['data'])
        self.preview_quality_combobox.setCurrentText("Medium")
        self.active_version_layout = QHBoxLayout()
        self.active_version_label = QLabel("Active Version")
        self.active_version_combobox = QComboBox()
        self.add_version_button = QPushButton("New Version")
        self.remove_version_button = QPushButton("Delete Version")
        self.profile_warning = QLabel("NIP processes all images in Linear Rec.2020.")
        self.profile_picker = QComboBox()
        self.profile_picker.addItem("sRGB Gamma 2.2",
                                    userData="srgb")
        self.profile_picker.addItem("Linear Rec.2020 Gamma 1.0",
                                    userData="rec2020")
        self.save_button = QPushButton("Save Processed Image")
        self.batch_export_button = QPushButton("Export Entire Roll")
        self.format_combobox = QComboBox()
        # add items to combobox
        for item in SAVE_FORMATS:
            self.format_combobox.addItem(item['display'],
                                         userData=item['data'])
        # file management side panel
        # file list displaying photo index
        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.file_list.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.file_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.file_list.setTextElideMode(Qt.TextElideMode.ElideLeft)
        self.file_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.file_list.setUniformItemSizes(True)
        # editing side panel
        self.scrollable_sidebar = QScrollArea()
        self.scrollable_sidebar.setWidgetResizable(True)
        self.scrollable_sidebar.setMinimumWidth(350)
        self.scrollable_sidebar.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scrollable_sidebar.setWidget(self.tool_panel)
        # statusbar
        self.message_queue = []
        self.statusbar = QLabel("No status to display.")
        self.statusbar.setSizePolicy(QSizePolicy.Policy.Preferred,
                                     QSizePolicy.Policy.Fixed)

        # define layouts
        # top-level layout
        self.layout = QVBoxLayout()
        # setup header
        self.headerbar_layout = QHBoxLayout()
        self.headerbar_layout.addWidget(self.current_file_label)
        # setup file management layout
        self.management_sidebar = QWidget()
        self.management_layout = QVBoxLayout()
        self.preview_quality_layout = QHBoxLayout()
        self.load_layout = QHBoxLayout()
        self.export_layout = QVBoxLayout()
        self.format_layout = QHBoxLayout()
        self.preview_quality_layout.addWidget(self.preview_quality_label)
        self.preview_quality_layout.addWidget(self.preview_quality_combobox)
        self.load_layout.addWidget(self.load_button)
        self.load_layout.addWidget(self.load_folder_button)
        self.format_layout.addWidget(self.profile_picker)
        self.format_layout.addWidget(self.format_combobox)
        self.active_version_layout.addWidget(self.active_version_label)
        self.active_version_layout.addWidget(self.active_version_combobox)
        self.active_version_layout.addWidget(self.add_version_button)
        self.active_version_layout.addWidget(self.remove_version_button)
        self.export_layout.addLayout(self.active_version_layout)
        self.export_layout.addWidget(self.profile_warning)
        self.export_layout.addLayout(self.format_layout)
        self.export_layout.addWidget(self.save_button)
        self.export_layout.addWidget(self.batch_export_button)
        self.management_layout.addLayout(self.preview_quality_layout)
        self.management_layout.addLayout(self.load_layout)
        self.management_layout.addWidget(self.paste_parameters_to_roll_button)
        self.management_layout.addWidget(self.file_list)
        self.management_layout.addLayout(self.export_layout)
        self.management_sidebar.setLayout(self.management_layout)
        # editing layout
        self.editing_layout = QSplitter(Qt.Horizontal)
        self.editing_layout.setHandleWidth(16)
        self.editing_layout.addWidget(self.management_sidebar)
        self.editing_layout.addWidget(self.image_preview)
        self.editing_layout.addWidget(self.scrollable_sidebar)
        # add all layouts and wrap it all up
        self.layout.addLayout(self.headerbar_layout)
        self.layout.addWidget(self.editing_layout)
        self.layout.addWidget(self.statusbar)
        self.setLayout(self.layout)

        # wiring up functions
        # include some quick shorthand variables for readability
        self.load_button.clicked.connect(self.open_load_dialog)
        self.load_folder_button.clicked.connect(self.open_load_folder_dialog)
        self.paste_parameters_to_roll_button.clicked.connect(self.paste_parameters_to_entire_index)
        self.save_button.clicked.connect(self.open_save_dialog)
        self.batch_export_button.clicked.connect(self.open_batch_export_dialog)
        self.file_list.itemActivated.connect(self.handle_list_view_activation)
        self.file_list.customContextMenuRequested.connect(self.handle_list_view_menu)
        self.preview_quality_combobox.currentIndexChanged.connect(self.handle_preview_size_change)
        self.active_version_combobox.currentIndexChanged.connect(self.change_active_version)
        self.add_version_button.clicked.connect(self.add_version)
        self.remove_version_button.clicked.connect(self.remove_version)
        PIPELINE.rawLoaded.connect(self.update_versions_and_filename_display)
        PIPELINE.messageRaised.connect(self.push_message)
        PIPELINE.editParamsUpdated.connect(self.set_edit_params_from_pipeline)
        PIPELINE.photoIndexUpdated.connect(self.update_list_view)
        PIPELINE.saveFinished.connect(self.update_batch_export_status)
        tp.ffc_button.clicked.connect(self.open_ffc_selection_dialog)
        tp.lut_selection_button.clicked.connect(self.open_lut_selection_dialog)
        tp.copy_params_button.clicked.connect(self.copy_parameters)
        tp.paste_params_button.clicked.connect(self.paste_parameters)
        tp.pre_inv_rotate_left.clicked.connect(lambda: self.update_rotation(1))
        tp.pre_inv_rotate_right.clicked.connect(lambda: self.update_rotation(-1))
        tp.estimate_ratios_button.clicked.connect(self.estimate_ratios)
        # this is kinda weird in practice
        # i.e. two pickers can be activated at once
        # but I think I actually kinda like that?
        # allow pickers to trigger picker mode
        tp.pre_inv_wb_picker.pickRequested.connect(ip.view.enable_pick_mode)
        tp.pre_inv_wb_picker.valueChanged.connect(PIPELINE.pick_color_from_image)
        tp.grading_wb_picker.pickRequested.connect(ip.view.enable_pick_mode)
        tp.grading_wb_picker.valueChanged.connect(PIPELINE.pick_color_from_image)
        # allow view to send values back
        ip.view.pointPicked.connect(tp.pre_inv_wb_picker.finish_pick)
        ip.view.pointPicked.connect(tp.grading_wb_picker.finish_pick)
        # update base panel / grading panel if grading wb picked
        tp.pre_inv_wb_picker.colorChanged.connect(self.update_base_panel)
        tp.grading_wb_picker.colorChanged.connect(self.update_grading_panel)
        # update_edit_params on change of any subvalue of ToolPanel
        for tool in tp.tools:
            # have to checked toggled as well as clicked now that we
            # are using shortcuts
            if hasattr(tool, "toggled"):
                tool.toggled.connect(self.update_edit_params)
            if hasattr(tool, "clicked"):
                tool.clicked.connect(self.update_edit_params)
            elif hasattr(tool, "valueChanged"):
                tool.valueChanged.connect(self.update_edit_params)
            elif hasattr(tool, "currentIndexChanged"):
                tool.currentIndexChanged.connect(self.update_edit_params)

    def change_active_version(self, new_index):
        active_edit_params = self.edit_params.sub_params[new_index].copy()
        active_edit_params.sub_params = self.edit_params.sub_params
        self.edit_params = active_edit_params
        # self.edit_params.current_version = new_index
        if PIPELINE:
            PIPELINE.process_image(self.edit_params.copy())
            self.set_edit_params_from_pipeline()

    def load_next_image(self):
        if self.file_list.count() > 1:
            next_row = (self.file_list.currentRow() + 1) % self.file_list.count()
            self.file_list.setCurrentRow(next_row)
            self.trigger_raw_load(self.file_list.currentItem().text())
        else:
            self.push_message("No next image to load.")

    def load_prev_image(self):
        if self.file_list.count() > 1:
            prev_row = (self.file_list.currentRow() - 1) % self.file_list.count()
            self.file_list.setCurrentRow(prev_row)
            self.trigger_raw_load(self.file_list.currentItem().text())
        else:
            self.push_message("No previous image to load.")

    def next_tonemapper(self):
        tp = self.tool_panel
        next_row = (tp.tonemap_combobox.currentIndex() + 1) % tp.tonemap_combobox.count()
        tp.tonemap_combobox.setCurrentIndex(next_row)

    def prev_tonemapper(self):
        tp = self.tool_panel
        prev_row = (tp.tonemap_combobox.currentIndex() - 1) % tp.tonemap_combobox.count()
        tp.tonemap_combobox.setCurrentIndex(prev_row)

    def next_version(self):
        next_row = (self.active_version_combobox.currentIndex() + 1) % self.active_version_combobox.count()
        self.active_version_combobox.setCurrentIndex(next_row)

    def prev_version(self):
        prev_row = (self.active_version_combobox.currentIndex() - 1) % self.active_version_combobox.count()
        self.active_version_combobox.setCurrentIndex(prev_row)

    def target_slider(self, slider):
        if self.current_slider_target:
            self.current_slider_target.untarget()
        self.current_slider_target = slider
        self.current_slider_target.target()
        self.scrollable_sidebar.ensureWidgetVisible(self.current_slider_target)

    def untarget_slider(self):
        if self.current_slider_target:
            self.current_slider_target.untarget()
        self.current_slider_target = None

    def decrease_target(self, steps: float = 1):
        if self.current_slider_target:
            self.current_slider_target.decreaseValSteps(steps)

    def reset_target(self):
        if self.current_slider_target:
            self.current_slider_target.resetToDefault()

    def increase_target(self, steps: float = 1):
        if self.current_slider_target:
            self.current_slider_target.increaseValSteps(steps)

    def decrease_any_slider(self, slider, steps: float = 1):
        if slider.isEnabled():
            slider.decreaseValSteps(steps)

    def reset_any_slider(self, slider):
        if slider.isEnabled():
            slider.resetToDefault()

    def increase_any_slider(self, slider, steps: float = 1):
        if slider.isEnabled():
            slider.increaseValSteps(steps)

    def toggle_any_checkbox(self, checkbox):
        if checkbox.isEnabled():
            checkbox.setChecked(not checkbox.isChecked())

    def update_rotation(self, direction):
        ep = self.edit_params
        ep.rotation = ep.rotation + direction
        if PIPELINE:
            PIPELINE.process_image(ep.copy())

    def update_base_panel(self, color):
        tp = self.tool_panel
        tp.pre_inv_wb_red.setValue(color[0])
        tp.pre_inv_wb_green.setValue(color[1])
        tp.pre_inv_wb_blue.setValue(color[2])

    def update_grading_panel(self, color):
        tp = self.tool_panel
        tp.red_tune_slider.setValue(color[1] - color[0])
        tp.green_tune_slider.setValue(color[1] - color[1])
        tp.blue_tune_slider.setValue(color[1] - color[2])

    def estimate_ratios(self, color):
        tp = self.tool_panel
        if PIPELINE.min_percentile is not None and \
           PIPELINE.min_percentile.size > 0 and \
           PIPELINE.max_percentile is not None and \
           PIPELINE.max_percentile.size > 0:
            red_ratio, blue_ratio = estimate_inversion_ratios(PIPELINE.min_percentile,
                                                              PIPELINE.max_percentile)
            tp.red_ratio_slider.setValue(red_ratio)
            tp.blue_ratio_slider.setValue(blue_ratio)
            tp.pivot_slider.setValue(PIPELINE.min_percentile[1])

    def automate_offset(self):
        tp = self.tool_panel
        # 0.14 is slightly below middle gray but subjectively looks better :)
        middle_gray = cctf_encoding(0.14, function='ACEScct')
        median = cctf_encoding(PIPELINE.get_suggested_offset(),
                               function='ACEScct')
        difference = middle_gray - median
        tp.offset_slider.setValue(difference)
        tp.offset_slider.valueChanged.emit(difference)
        self.push_message("Automatically set offset to middle gray.")
           
    def add_version(self):
        # first prompt user for a name for this version
        new_idx = self.active_version_combobox.count()
        text, ok = QInputDialog.getText(self,
                                        "Create New Version",
                                        "Enter new version name:",
                                        QLineEdit.EchoMode.Normal,
                                        f"Version {new_idx}")
        if ok and text:
            shallow_clone = self.edit_params.copy()
            shallow_clone.sub_params = []
            # don't add one, since count is always (last_idx)+1
            shallow_clone.current_version = new_idx
            shallow_clone.name = text
            self.edit_params.current_version = new_idx
            self.edit_params.name = text
            self.edit_params.sub_params.append(shallow_clone)
            self.active_version_combobox.setCurrentIndex(new_idx)

    def remove_version(self):
        # first prompt user for a name for this version
        reply = QMessageBox.question(self,
                                     "WARNING",
                                     "Are you sure you want to delete the "
                                     "current version of your edit?")
        if reply == QMessageBox.StandardButton.No:
            return
        if self.active_version_combobox.count() < 2:
            QMessageBox.critical(self,
                                 "NO!",
                                 "Can't delete current version, "
                                 "because it's the only one you've got!")
            return
        current_idx = self.active_version_combobox.currentIndex()
        self.push_message(f"Removing \"{self.edit_params.name}\" "
                          "from version list.")
        # don't worry about other entries if this is the last one
        if current_idx != len(self.edit_params.sub_params) - 1:
            # start from after current_idx
            for entry in self.edit_params.sub_params[current_idx+1:]:
                entry.current_version -= 1
                # safety net
                if entry.current_version < 0:
                    entry.current_version = 0
            self.edit_params.sub_params.pop(current_idx)
            self.change_active_version(current_idx)
        else:
            self.edit_params.sub_params.pop()
            self.change_active_version(current_idx - 1)

    def copy_parameters(self):
        global CLIPBOARD
        CLIPBOARD = self.edit_params.copy()
        self.push_message("Image parameters copied to clipboard.")

    def paste_parameters(self):
        global CLIPBOARD
        if CLIPBOARD and PIPELINE:
            # store current active profile
            current_version = self.edit_params.current_version
            self.push_message("Image parameters pasted from clipboard.")
            new_edit_params = CLIPBOARD.copy()
            new_edit_params.current_version = current_version
            shallow_clone = new_edit_params.copy()
            shallow_clone.sub_params = []
            new_edit_params.sub_params[current_version] = shallow_clone
            PIPELINE.process_image(new_edit_params.copy(), force_refresh=True)
            self.set_edit_params_from_pipeline()

    def paste_parameters_to_entire_index(self):
        # first make sure user understands what they're doing
        reply = QMessageBox.question(self,
                                     "WARNING",
                                     "This will copy the parameters in your "
                                     "clipboard to every image in the file "
                                     "list, updating their sidecars in the "
                                     "process. Please confirm you want to do "
                                     "this.")
        if reply == QMessageBox.StandardButton.No:
            print("NOT copying parameters to entire roll!", file=sys.stderr)
            return
        print("Copying parameters to entire roll!", file=sys.stderr)
        
        if CLIPBOARD:
            self.push_message("Applied clipboard parameters to entire roll.")
            new_edit_params = CLIPBOARD.copy()
            for entry in PHOTO_INDEX:
                PHOTO_INDEX[entry]['edit_params'] = new_edit_params.copy()
                update_sidecar(entry)

    def sync_ui_sliders(self):
        # synchronise edit-value dependent sliders upon any change
        # return string representing what crop ratio to calculate
        tp = self.tool_panel
        if tp.crop_ratio_combobox.currentData() == 0 / 1:
            tp.crop_height_slider.setEnabled(True)
        else:
            tp.crop_height_slider.setEnabled(False)
        # update tonemapping sliders
        # first hide everything
        tp.agx_contrast_slider.setVisible(False)
        tp.agx_shoulder_slider.setVisible(False)
        tp.agx_toe_slider.setVisible(False)
        tp.noritsu_contrast_slider.setVisible(False)
        tp.frontier_contrast_slider.setVisible(False)
        tp.minilab_contrast_slider.setVisible(False)
        tp.minilab_shoulder_slider.setVisible(False)
        tp.minilab_toe_slider.setVisible(False)
        tp.minilab_weight_slider.setVisible(False)
        # then conditionally enable
        tonemapper = tp.tonemap_combobox.currentData()
        if tonemapper == 'agx':
            tp.agx_contrast_slider.setVisible(True)
            tp.agx_shoulder_slider.setVisible(True)
            tp.agx_toe_slider.setVisible(True)
        elif tonemapper == 'noritsu':
            tp.noritsu_contrast_slider.setVisible(True)
        elif tonemapper == 'frontier':
            tp.frontier_contrast_slider.setVisible(True)
        elif tonemapper == 'minilab':
            tp.minilab_contrast_slider.setVisible(True)
            tp.minilab_shoulder_slider.setVisible(True)
            tp.minilab_toe_slider.setVisible(True)
            tp.minilab_weight_slider.setVisible(True)
            

    def update_edit_params(self):
        ep = self.edit_params
        tp = self.tool_panel

        # update slider enable/disable state
        self.sync_ui_sliders()

        ep.current_version = self.active_version_combobox.currentData()
        ep.ffc_image = tp.ffc_label.text()
        ep.crop_angle = tp.crop_angle_slider.value()
        ep.crop_ratio = tp.crop_ratio_combobox.currentData()
        ep.crop_portrait = tp.crop_portrait_checkbox.isChecked()
        ep.crop_width = tp.crop_width_slider.value()
        ep.crop_height = tp.crop_height_slider.value()
        ep.crop_offset_x = tp.crop_offset_x_slider.value()
        ep.crop_offset_y = tp.crop_offset_y_slider.value()
        ep.skip_inversion = tp.skip_inversion_checkbox.isChecked()
        ep.bw_mode = tp.bw_checkbox.isChecked()
        ep.base_color_xy = tp.pre_inv_wb_picker.value()
        # base_color from sliders; maintains compatibility with old sidecars
        new_base_color = np.array([tp.pre_inv_wb_red.value(),
                                   tp.pre_inv_wb_green.value(),
                                   tp.pre_inv_wb_blue.value()])
        ep.base_color = new_base_color
        ep.pivot = tp.pivot_slider.value()
        ep.red_ratio = tp.red_ratio_slider.value()
        ep.blue_ratio = tp.blue_ratio_slider.value()
        ep.green_exponent = tp.contrast_slider.value()
        ep.red_gain = tp.red_gain_slider.value()
        ep.green_gain = tp.green_gain_slider.value()
        ep.blue_gain = tp.blue_gain_slider.value()
        ep.wb_xy = tp.grading_wb_picker.value()
        ep.wb_reference = tp.grading_wb_picker.colorValue()
        ep.wb_red = tp.red_tune_slider.value()
        ep.wb_green = tp.green_tune_slider.value()
        ep.wb_blue = tp.blue_tune_slider.value()
        ep.bpc = tp.bpc_slider.value()
        ep.final_contrast = tp.final_contrast_slider.value()
        ep.final_exposure = tp.exposure_slider.value()
        ep.tonemap = tp.tonemap_checkbox.isChecked()
        ep.tonemap_style = tp.tonemap_combobox.currentData()
        ep.agx_contrast = tp.agx_contrast_slider.value()
        ep.agx_shoulder = tp.agx_shoulder_slider.value()
        ep.agx_toe = tp.agx_toe_slider.value()
        ep.noritsu_contrast = tp.noritsu_contrast_slider.value()
        ep.frontier_contrast = tp.frontier_contrast_slider.value()
        ep.minilab_contrast = tp.minilab_contrast_slider.value()
        ep.minilab_shoulder = tp.minilab_shoulder_slider.value()
        ep.minilab_toe = tp.minilab_toe_slider.value()
        ep.minilab_channel_weight = tp.minilab_weight_slider.value()
        ep.slope = tp.slope_slider.value()
        ep.offset = tp.offset_slider.value()
        ep.power = tp.power_slider.value()
        ep.in_saturation = tp.in_saturation_slider.value()
        ep.out_saturation = tp.out_saturation_slider.value()
        ep.sharpening = tp.sharpening_slider.value()
        ep.lut = tp.lut_checkbox.isChecked()
        ep.lut_name = tp.lut_selection_label.text()
        ep.lut_input_cs = tp.lut_input_combobox.currentData()
        ep.lut_output_cs = tp.lut_output_combobox.currentData()
        # copy current parameters to the active sub-version
        if ep.sub_params[ep.current_version]:
            shallow_clone = ep.copy()
            shallow_clone.sub_params = []
            ep.sub_params[ep.current_version] = shallow_clone
        if PIPELINE:
            PIPELINE.process_image(ep.copy())

    def set_edit_params_from_pipeline(self):
        self.edit_params = PIPELINE.edit_params.copy()
        ep = self.edit_params
        tp = self.tool_panel
        # block signals to prevent early loads / edit corruption
        self.active_version_combobox.blockSignals(True)
        tp.crop_ratio_combobox.blockSignals(True)
        tp.crop_portrait_checkbox.blockSignals(True)
        tp.skip_inversion_checkbox.blockSignals(True)
        tp.bw_checkbox.blockSignals(True)
        tp.tonemap_checkbox.blockSignals(True)
        tp.tonemap_combobox.blockSignals(True)
        tp.lut_checkbox.blockSignals(True)
        tp.lut_input_combobox.blockSignals(True)
        tp.lut_output_combobox.blockSignals(True)
        # now (safely) set params
        self.active_version_combobox.clear()
        for idx, entry in enumerate(ep.sub_params):
            self.active_version_combobox.addItem(f"{entry.name}", userData=idx)
        self.active_version_combobox.setCurrentIndex(ep.current_version)
        tp.ffc_label.setText(ep.ffc_image)
        tp.crop_angle_slider.setValue(ep.crop_angle)
        tp.crop_portrait_checkbox.setChecked(ep.crop_portrait)
        tp.crop_width_slider.setValue(ep.crop_width)
        tp.crop_height_slider.setValue(ep.crop_height)
        tp.crop_offset_x_slider.setValue(ep.crop_offset_x)
        tp.crop_offset_y_slider.setValue(ep.crop_offset_y)
        tp.skip_inversion_checkbox.setChecked(ep.skip_inversion)
        tp.bw_checkbox.setChecked(ep.bw_mode)
        if None is not ep.base_color:
            tp.pre_inv_wb_red.setValue(ep.base_color[0])
            tp.pre_inv_wb_green.setValue(ep.base_color[1])
            tp.pre_inv_wb_blue.setValue(ep.base_color[2])
        else:
            tp.pre_inv_wb_red.setValue(1.0)
            tp.pre_inv_wb_green.setValue(1.0)
            tp.pre_inv_wb_blue.setValue(1.0)
        tp.pre_inv_wb_picker.update_color(ep.base_color)
        tp.pivot_slider.setValue(ep.pivot)
        tp.red_ratio_slider.setValue(ep.red_ratio)
        tp.blue_ratio_slider.setValue(ep.blue_ratio)
        tp.contrast_slider.setValue(ep.green_exponent)
        tp.red_gain_slider.setValue(ep.red_gain)
        tp.green_gain_slider.setValue(ep.green_gain)
        tp.blue_gain_slider.setValue(ep.blue_gain)
        tp.grading_wb_picker.update_color(ep.wb_reference)
        tp.red_tune_slider.setValue(ep.wb_red)
        tp.green_tune_slider.setValue(ep.wb_green)
        tp.blue_tune_slider.setValue(ep.wb_blue)
        tp.bpc_slider.setValue(ep.bpc)
        tp.final_contrast_slider.setValue(ep.final_contrast)
        tp.exposure_slider.setValue(ep.final_exposure)
        tp.tonemap_checkbox.setChecked(ep.tonemap)
        tp.agx_contrast_slider.setValue(ep.agx_contrast)
        tp.agx_shoulder_slider.setValue(ep.agx_shoulder)
        tp.agx_toe_slider.setValue(ep.agx_toe)
        tp.noritsu_contrast_slider.setValue(ep.noritsu_contrast)
        tp.frontier_contrast_slider.setValue(ep.frontier_contrast)
        tp.minilab_contrast_slider.setValue(ep.minilab_contrast)
        tp.minilab_shoulder_slider.setValue(ep.minilab_shoulder)
        tp.minilab_toe_slider.setValue(ep.minilab_toe)
        tp.minilab_weight_slider.setValue(ep.minilab_channel_weight)
        tp.slope_slider.setValue(ep.slope)
        tp.offset_slider.setValue(ep.offset)
        tp.power_slider.setValue(ep.power)
        tp.in_saturation_slider.setValue(ep.in_saturation)
        tp.out_saturation_slider.setValue(ep.out_saturation)
        tp.sharpening_slider.setValue(ep.sharpening)
        tp.lut_checkbox.setChecked(ep.lut)
        tp.lut_selection_label.setText(ep.lut_name)
        # set tonemap style
        tonemap_style_index = tp.tonemap_combobox.findData(ep.tonemap_style)
        tp.tonemap_combobox.setCurrentIndex(tonemap_style_index)
        # set crop ratio
        crop_ratio_index = tp.crop_ratio_combobox.findData(ep.crop_ratio)
        tp.crop_ratio_combobox.setCurrentIndex(crop_ratio_index)
        # make sure that the selected profile actually exists
        supported_profiles = get_supported_colour_profiles()
        if ep.lut_input_cs not in supported_profiles:
            self.push_message("ERROR: LUT Input Colourspace not available. "
                              "Reverting to default.")
            # prevent recursion
            tp.lut_input_combobox.setCurrentIndex(0)
        else:
            in_idx = supported_profiles.index(ep.lut_input_cs)
            tp.lut_input_combobox.setCurrentIndex(in_idx)
        if ep.lut_output_cs not in supported_profiles:
            self.push_message("ERROR: LUT Output Colourspace not available. "
                              "Reverting to default.")
            tp.lut_output_combobox.blockSignals(True)
            tp.lut_output_combobox.setCurrentIndex(0)
        else:
            out_idx = supported_profiles.index(ep.lut_output_cs)
            tp.lut_output_combobox.setCurrentIndex(out_idx)
        # now re-enable signals after setting everything
        self.active_version_combobox.blockSignals(False)
        tp.crop_ratio_combobox.blockSignals(False)
        tp.crop_portrait_checkbox.blockSignals(False)
        tp.skip_inversion_checkbox.blockSignals(False)
        tp.bw_checkbox.blockSignals(False)
        tp.tonemap_checkbox.blockSignals(False)
        tp.tonemap_combobox.blockSignals(False)
        tp.lut_checkbox.blockSignals(False)
        tp.lut_input_combobox.blockSignals(False)
        tp.lut_output_combobox.blockSignals(False)
        # and sync UI slider enable/disable state
        self.sync_ui_sliders()

    def trigger_raw_load(self, image_path):
        global LOADED_RAW_PATH
        if image_path:
            self.push_message(f"Loading {image_path} from disk.")
            PIPELINE.load_raw_file(image_path)
            LOADED_RAW_PATH = image_path

    def update_list_view(self, name: str | None = None):
        self.file_list.clear()
        # sort the PHOTO_INDEX dictionary before redisplay
        sorted_dictionary = dict(sorted(PHOTO_INDEX.items()))
        for entry in sorted_dictionary:
            self.file_list.addItem(entry)
        # highlight most recently loaded file, if we received a name here
        if name:
            items = self.file_list.findItems(name, Qt.MatchFlag.MatchExactly)
            if items:
                self.file_list.setCurrentItem(items[0])

    def handle_list_view_activation(self, list_widget: QListWidget):
        raw_text = list_widget.text()
        self.trigger_raw_load(raw_text)

    def handle_list_view_menu(self, position):
        clicked_item = self.file_list.itemAt(position)
        if clicked_item and not clicked_item.isSelected():
            self.list_widget.clearSelection()
            clicked_item.setSelected(True)
        selected_items = self.file_list.selectedItems()
        if not selected_items:
            return
        menu = QMenu(self)
        delete_action = menu.addAction("Remove selected item(s) from roll")
        export_action = menu.addAction("Export selected item(s) to disk")
        global_pos = self.file_list.viewport().mapToGlobal(position)
        chosen_action = menu.exec(global_pos)
        if chosen_action == delete_action:
            self.handle_list_view_deletion(selected_items)
        elif chosen_action == export_action:
            # assemble PHOTO_INDEX style list of items to export
            items_to_export = dict()
            file_names = [item.text() for item in selected_items]
            for entry in PHOTO_INDEX:
                if entry in file_names:
                    items_to_export[entry] = PHOTO_INDEX[entry]
            self.open_batch_export_dialog(items_to_export)

    def handle_list_view_deletion(self, items):
        for item in items:
            PHOTO_INDEX.pop(item.text(), None)
        self.update_list_view()

    def handle_preview_size_change(self, new_index):
        new_size = self.preview_quality_combobox.itemData(new_index)
        PIPELINE.set_max_preview_size(int(new_size))
        # trigger re-render
        self.image_preview.sync_viewport_to_pipeline()

    def open_ffc_selection_dialog(self):
        filter_string = "Camera RAW ("
        filter_string += " ".join(f"*.{e}" for e in RAW_EXTENSIONS)
        filter_string += ");; All Files (jpeg, etc.) (*)"
        image_path, _ = QFileDialog.getOpenFileName(
            None,
            caption="Select RAW File",
            filter=filter_string
        )
        self.tool_panel.ffc_label.setText(image_path)
        self.push_message(f"FFC image set to {image_path}.")
        self.update_edit_params()

    def open_lut_selection_dialog(self):
        filter_string = "CUBE LUT (*.cube);; All Files (*)"
        lut_path, _ = QFileDialog.getOpenFileName(
            None,
            caption="Select LUT",
            filter=filter_string
        )
        self.tool_panel.lut_selection_label.setText(lut_path)
        self.push_message(f"LUT set to {lut_path}.")
        self.update_edit_params()

    def open_load_dialog(self):
        filter_string = "Camera RAW ("
        filter_string += " ".join(f"*.{e}" for e in RAW_EXTENSIONS)
        filter_string += ");; All Files (jpeg, etc.) (*)"
        image_path, _ = QFileDialog.getOpenFileName(
            None,
            caption="Select RAW File",
            filter=filter_string
        )
        self.trigger_raw_load(image_path)

    def open_load_folder_dialog(self):
        selected_path = QFileDialog.getExistingDirectory()
        if selected_path:
            folder_path = Path(selected_path)
            # reset the photo index (include only current folder)
            # this is why I called them "evil mutable global variables" >:^) hehe
            PHOTO_INDEX.clear()
            # [1:] required to strip period at start of f.suffix.lower()
            files = [f for f in folder_path.iterdir() if \
                     f.is_file() and f.suffix.lower()[1:] in RAW_EXTENSIONS]
            print(files, file=sys.stderr)
            for f in files:
                name = str(f)
                # load each file into the PHOTO_INDEX
                PHOTO_INDEX[name] = {}
                if 'edit_params' not in PHOTO_INDEX[name]:
                    print(f"Loading edit_params from sidecar for {name}.",
                          file=sys.stderr)
                    PHOTO_INDEX[name]['edit_params'] = load_params_from_sidecar(name)
            self.update_list_view()

    def open_save_dialog(self):
        current_format = self.format_combobox.currentData()
        current_profile = self.profile_picker.currentData()
        default_filter = "TIFF Files (*.tiff *.tif)"
        default_extension = "tiff"
        if current_format.startswith('j'):
            default_filter = "JPEG Files (*.jpg *.jpeg)"
            default_extension = "jpg"
        new_dialog = QFileDialog()
        new_dialog.setAcceptMode(QFileDialog.AcceptSave)
        new_dialog.setNameFilter(default_filter)
        new_dialog.setDefaultSuffix(default_extension)
        if new_dialog.exec() == QDialog.DialogCode.Accepted:
            image_path = new_dialog.selectedFiles()
            PIPELINE.save_final_image(image_to_save=LOADED_RAW_PATH,
                                      output_path=image_path[0],
                                      image_format=current_format,
                                      icc_profile=current_profile)

    def open_batch_export_dialog(self, item_batch: dict | None = None):
        # The general approach here:
        # We spin up a new thread that sits and waits until it finds a
        # 'clear' spot to kick off a new export; we cap things at 4
        # concurrent threads to avoid memory / process overloading issues which
        # could trigger an OoM killer in some cases
        # leverage 'time' to avoid cycle-wasting busy wait
        current_format = self.format_combobox.currentData()
        current_profile = self.profile_picker.currentData()
        selected_path = QFileDialog.getExistingDirectory()

        if item_batch:
            items_to_export = item_batch
        else:
            items_to_export = PHOTO_INDEX

        def push_exports():
            self.push_message("Initiating batch export.")
            batch_objs = []
            folder_path = Path(selected_path)
            images_to_export = 0
            for entry in items_to_export:
                images_to_export += 1
                entry_path = Path(entry)
                new_suffix = ".tiff"
                if current_format == "ju8":
                    new_suffix = ".jpg"
                final_path = folder_path / f"{entry_path.stem}{new_suffix}"
                batch_export_path = {
                    "entry_name": entry,
                    "final_path": final_path
                }
                batch_objs.append(batch_export_path)
            batch_objs.sort(key=lambda x: x['entry_name'])
            self.images_to_export = images_to_export
            self.performing_batch_export = True
            current_idx = 0
            # determine number of available CPU threads
            avail_cpus = os.cpu_count()
            # reserve a thread for the OS
            avail_cpus -= 1
            # determine how much free memory we have
            # use to calculate max # of allowed concurrent exports
            # this is merely a general heuristic to avoid the feared OOM killer
            mem = psutil.virtual_memory()
            avail_bytes = mem.available
            # ** == to the power of
            avail_gb = avail_bytes / (1024 ** 3)
            # assume we should reserve *some* memory space
            avail_gb /= 1.2
            print(f"{avail_gb:.2f}GB of memory available for use while exporting.",
                  file=sys.stderr)
            self.push_message(f"{avail_gb:.2f}GB of memory available for export use.")
            # assume (in the worst case) that each scan requires 2GB to process
            # max_concurrent_exports = int(avail_gb / 2)
            # temporary clamp to 1
            # concurrent exports jumble export time and cause out-of-order sort
            max_concurrent_exports = 1
            # don't over-stress low-core CPUs
            if max_concurrent_exports > avail_cpus:
                max_concurrent_exports = avail_cpus
            if max_concurrent_exports < 1:
                max_concurrent_exports = 1
            print(f"Running {max_concurrent_exports} exports at a time, max.",
                  file=sys.stderr)
            self.push_message(f"Running up to {max_concurrent_exports} exports simultaneously."
                              " Preparing queue...")
            while self.images_exported < self.images_to_export and \
                  current_idx < len(batch_objs):
                if self.current_active_export_threads < max_concurrent_exports:
                    self.current_active_export_threads += 1
                    entry = batch_objs[current_idx]
                    PIPELINE.save_final_image(image_to_save=entry['entry_name'],
                                              output_path=entry['final_path'],
                                              image_format=current_format,
                                              icc_profile=current_profile)
                    current_idx += 1
                # sleep the thread to avoid spinlock
                time.sleep(1.0)
            self.push_message("Pushed all images to render queue.")

        if selected_path:
            thread = PIPELINE.threadpool.instantiate_thread(push_exports)
            PIPELINE.threadpool.active_threads[thread.thread_id] = thread
            thread.signals.finished.connect(PIPELINE.threadpool.remove_thread)
            PIPELINE.threadpool.start(thread)

    def update_batch_export_status(self):
        if self.performing_batch_export:
            self.images_exported += 1
            self.current_active_export_threads -= 1
            self.push_message(f"Exported {self.images_exported} of "
                              f"{self.images_to_export}.")
            if self.images_exported >= self.images_to_export:
                self.performing_batch_export = False
                self.images_to_export = 0
                self.images_exported = 0
                self.push_message("Finished exporting all images!")

    def update_versions_and_filename_display(self, filename: str):
        # display correct filename
        self.current_file_label.setText(filename)
        self.push_message("Loading finished.")

    def push_message(self, message: str = None):
        if message:
            self.message_queue.append(message)
        length = len(self.message_queue)
        if length > 4:
            self.statusbar.setText(f"{self.message_queue[length - 5]}\n"
                                   f"{self.message_queue[length - 4]}\n"
                                   f"{self.message_queue[length - 3]}\n"
                                   f"{self.message_queue[length - 2]}\n"
                                   f"{self.message_queue[length - 1]}")
        elif length > 3:
            self.statusbar.setText(f"{self.message_queue[length - 4]}\n"
                                   f"{self.message_queue[length - 3]}\n"
                                   f"{self.message_queue[length - 2]}\n"
                                   f"{self.message_queue[length - 1]}")
        elif length > 2:
            self.statusbar.setText(f"{self.message_queue[length - 3]}\n"
                                   f"{self.message_queue[length - 2]}\n"
                                   f"{self.message_queue[length - 1]}")
        elif length > 1:
            self.statusbar.setText(f"{self.message_queue[length - 2]}\n"
                                   f"{self.message_queue[length - 1]}")
        elif length == 1:
            self.statusbar.setText(f"{self.message_queue[length - 1]}")


class MainWindow(QMainWindow):
    def __init__(self, parent=None):
        super(MainWindow, self).__init__(parent)
        self.setWindowTitle("Negative Inversion Processor")
        self.editing_display = EditingDisplay()
        self.setCentralWidget(self.editing_display)
        self.resize(1200, 600)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    # what display server? do we support mouse warp?
    GLOBAL_FLAGS["platform"] = app.platformName()
    print(f"Running on {GLOBAL_FLAGS['platform']} platform",
          file=sys.stderr)
    # load custom QSS stylesheet
    with open(get_resource_path("inverter/styles.qss"), "r") as qss:
        _styles = qss.read()
        app.setStyleSheet(_styles)
    # set a global palette (should do this in stylesheet? enh)
    palette = QPalette(QColor(4,   4,   4  ),  # windowText
                       QColor(119, 119, 119),  # window
                       QColor(222, 222, 222),  # light
                       QColor(8,   8,   8  ),  # dark
                       QColor(119, 119, 119),  # mid
                       QColor(4,   4,   4  ),  # text
                       QColor(192, 192, 192))  # base
    app.setPalette(palette)
    window = MainWindow()
    window.show()
    # wait for threads
    exit_code = app.exec()
    print("Waiting for all threads to finish!", file=sys.stderr)
    # shut down any running threads
    PIPELINE.threadpool.shutdown()
    PIPELINE.threadpool.waitForDone()
    print("All threads finished; exiting!", file=sys.stderr)
    sys.exit(exit_code)
