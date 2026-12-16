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

from __future__ import annotations  # allow forward references
import copy
from enum import IntEnum
from dataclasses import dataclass, field
from typing import Optional, Tuple
import numpy.typing as npt


class Stage(IntEnum):
    PRE_INV    = 0
    INV        = 1
    RATIO      = 2
    GRADE      = 3
    GAIN_GRADE = 4
    FINAL      = 5


@dataclass
class EditParams:
    # current profile name
    name: str = "Default"
    current_version: int = 0
    sub_params: list[EditParams] | None = field(default=None)

    # correct the current image
    ffc_image: str = None
    rotation: int = 0
    crop_angle: float = 0.0
    crop_ratio: float = 0.0
    crop_portrait: bool = False
    crop_width: float = 1.0
    crop_height: float = 1.0
    crop_offset_x: float = 0.0
    crop_offset_y: float = 0.0

    # --- inversion parameters
    skip_inversion: bool = False
    bw_mode: bool = False
    # xy coord for sampling base colour of film
    base_color_xy: Optional[Tuple[int, int]] = None
    base_color: Optional[npt.NDArray[Tuple[float, float, float]]] = None
    # inversion points and ratios
    pivot: float = 0.745
    red_ratio: float = 1.36
    blue_ratio: float = 0.86
    green_exponent: float = 1.0

    # --- final user grade
    red_gain: float = 1.0
    green_gain: float = 1.0
    blue_gain: float = 1.0
    # wb picker
    wb_xy: Optional[Tuple[int, int]] = None
    wb_reference: Optional[npt.NDArray[Tuple[float, float, float]]] = None
    # with rgb values for additional fine-tuning
    wb_red: float = 0.0
    wb_green: float = 0.0
    wb_blue: float = 0.0
    # black point compensation
    bpc: float = 0.0

    # --- brightness, look, and tonemapping
    # exposure is measured in stops, so a 0 stop adjustment is default
    final_exposure: float = 0.0
    final_contrast: float = 1.0
    slope: float = 1.0
    offset: float = 0.0
    power: float = 1.0
    lut: bool = False
    lut_name: str = None
    lut_input_cs: str = "sRGB"
    lut_output_cs: str = "sRGB"
    tonemap: bool = False
    tonemap_style: str = "agx"
    agx_contrast: float = 3.0
    agx_shoulder: float = 1.8
    agx_toe: float = 2.4
    noritsu_contrast: float = 1.08
    frontier_contrast: float = 1.34
    minilab_contrast: float = 1.2
    minilab_shoulder: float = 1.0
    minilab_toe: float = 1.0
    minilab_channel_weight: float = 0.0
    sharpening: float = 0.0
    in_saturation: float = 1.0
    out_saturation: float = 1.0
    
    def __post_init__(self) -> None:
        if self.sub_params is None:
            self.sub_params = [EditParams(sub_params=[])]

    def copy(self) -> "EditParams":
        """
        Return a deep copy of the current parameters.
        Helpful for navigating multithreaded situations.
        """
        return copy.deepcopy(self)
