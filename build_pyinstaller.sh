#!/bin/sh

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

pyinstaller --onefile \
            --name "Negative Inversion Processor" \
            --noconsole \
            --icon nip.ico \
            --add-data nip.ico:nip.ico \
            --add-data icc_profiles/Gray-elle-V4-g10.icc:icc_profiles \
            --add-data icc_profiles/Gray-elle-V4-g22.icc:icc_profiles \
            --add-data icc_profiles/Rec2020-elle-V4-g10.icc:icc_profiles \
            --add-data icc_profiles/sRGB-elle-V4-g22.icc:icc_profiles \
            --add-data inverter/styles.qss:inverter \
            --collect-all=imagecodecs \
            inverter/ui.py \
            --name nip
