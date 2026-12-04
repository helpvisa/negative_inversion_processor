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

python3 -m nuitka --mode=onefile \
                  --output-filename=nip \
                  --windows-console-mode=disable \
                  --windows-icon-from-ico=nip.ico \
                  --enable-plugin=pyside6 \
                  --include-package=inverter \
                  --include-package=imagecodecs \
                  --include-package-data=imagecodecs \
                  --include-package=colour \
                  --include-package-data=colour \
                  --include-package=rawpy \
                  --include-data-files=nip.ico=nip.ico \
                  --include-data-dir=icc_profiles=icc_profiles \
                  --include-data-files=inverter/styles.qss=inverter/styles.qss \
                  inverter/ui.py \
