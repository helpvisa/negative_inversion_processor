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
REC709_WEIGHTS = [0.2126, 0.7152, 0.0722]
SMPTE_C_WEIGHTS = [0.2124, 0.7011, 0.0866]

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
    {'data': 200, 'display': "Very Low"},
    {'data': 400, 'display': "Low"},
    {'data': 600, 'display': "Medium"},
    {'data': 800, 'display': "High"},
    {'data': 1000, 'display': "Very High"},
    {'data': 1280, 'display': "720p"},
    {'data': 1920, 'display': "1080p"},
    {'data': 2560, 'display': "2k"},
    {'data': 4160, 'display': "4k"}
]
RATIOS = [
    {'data': 1 / 1, 'display': "1:1"},
    {'data': 4 / 5, 'display': "5:4"},
    {'data': 3 / 4, 'display': "4:3"},
    {'data': 5 / 7, 'display': "7:5"},
    {'data': 2 / 3, 'display': "3:2"},
    {'data': 10 / 16, 'display': "16:10"},
    {'data': 9 / 16, 'display': "16:9"},
    {'data': 0 / 1, 'display': "Freeform"}
]


DEFAULT_VIEWPORT_W = 600
DEFAULT_VIEWPORT_H = 400
MAX_PREVIEW_SIZE = DEFAULT_VIEWPORT_W
MIN_PREVIEW_SIZE = 32

# index of photos that have been loaded
# layout for each entry is:
#   - file_name+version (index) (i.e. file0)
#   - edit_params
PHOTO_INDEX = dict()

# cache of LUT files loaded from disk
# use primarily in colour_management.py when applying LUTs in processing loop
LUT_CACHE = dict()
