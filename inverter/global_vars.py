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

# evil mutable global variables
GLOBAL_FLAGS = {
    "platform": None
}

REC2020_WEIGHTS = [0.2627, 0.6780, 0.0593]
SAVE_FORMATS = [
    {'data': "u8", 'display': "TIFF (8-bit integer)"},
    {'data': "u16", 'display': "TIFF (16-bit integer)"},
    {'data': "f16", 'display': "TIFF (16-bit floating-point)"},
    {'data': "f32", 'display': "TIFF (32-bit floating-point)"},
    {'data': "ju8", 'display': "JPEG (8-bit integer)"}
]
RAW_EXTENSIONS = [
    "tif", "tiff", "3fr", "ari", "arw", "bay", "bmq", "braw", "cap", "iiq",
    "eip", "cr2", "cr3", "crw", "dcs", "dcr", "drf", "k25", "kdc", "dng", "erf",
    "fff", "gpr", "mdc", "mef", "mos", "mrw", "nef", "nefx", "nrw", "orf", "pef",
    "ptx", "pxn", "r3d", "raf", "raw", "rw2", "rwl", "sr2", "srf", "srw", "x3f",
    "ori"
]
PREVIEW_SIZES = [
    {'data': 128, 'display': "Very Low"},
    {'data': 256, 'display': "Low"},
    {'data': 512, 'display': "Medium"},
    {'data': 1024, 'display': "High"},
    {'data': 1280, 'display': "720p"},
    {'data': 1920, 'display': "1080p"},
    {'data': 2560, 'display': "2k"},
    {'data': 4160, 'display': "4k"}
]
RATIOS = [
    {'data': 1.00000, 'display': "1:1"},
    {'data': 0.80000, 'display': "5:4"},
    {'data': 0.75000, 'display': "4:3"},
    {'data': 0.71429, 'display': "7:5"},
    {'data': 0.66666, 'display': "3:2"},
    {'data': 0.62500, 'display': "16:10"},
    {'data': 0.56250, 'display': "16:9"},
    {'data': 0.00000, 'display': "Freeform"}
]


DEFAULT_VIEWPORT_W = 640
DEFAULT_VIEWPORT_H = 480
MAX_PREVIEW_SIZE = DEFAULT_VIEWPORT_W
MIN_PREVIEW_SIZE = 32

# index of photos that have been loaded
# layout for each entry is:
#   - file_name (index)
#   - edit_params
PHOTO_INDEX = dict()

# cache of LUT files loaded from disk
# use primarily in colour_management.py when applying LUTs in processing loop
LUT_CACHE = dict()
