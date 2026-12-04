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

from PySide6.QtCore import (Qt, Slot, Signal, QPoint, QTimer, QEvent)
from PySide6.QtGui import QColor, QBrush, QPainter, QCursor
from PySide6.QtWidgets import (QApplication, QWidget, QGraphicsView,
                               QGraphicsOpacityEffect, QGraphicsColorizeEffect,
                               QHBoxLayout, QVBoxLayout,
                               QLabel, QInputDialog, QPushButton,
                               QSpacerItem, QSizePolicy, QFrame)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
import numpy as np
from colour_management import linear_to_sRGB
from global_vars import GLOBAL_FLAGS
from edit_params import Stage


class ImageView(QGraphicsView):
    """
    Custom QGraphicsView that incorporates color picker and zooming.

    When "pick_mode" is enabled, the pointPicked signal is emitted if the user
    left-clicks anywhere within the view. Pressing any other button exits
    "pick_mode".
    """
    pointPicked = Signal(float, float)
    viewportChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pick_mode = False
        self._auto_fit = True  # fit image until manual zoom
        # one-shot timer to delay ROI re-renders once panning settles
        self._vp_timer = QTimer(self)
        self._vp_timer.setSingleShot(True)
        self._vp_timer.setInterval(40)
        self._vp_timer.timeout.connect(self.viewportChanged.emit)
        # configure view properties
        self.setViewport(QOpenGLWidget())
        self.setBackgroundBrush(QBrush(QColor(128,128,128)))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(self.ViewportAnchor.AnchorUnderMouse)
        # schedule viewport updates on drag
        # hand-dragging actually still updates the interal scrollbars
        self.horizontalScrollBar().valueChanged.connect(self._schedule_viewport_update)
        self.verticalScrollBar().valueChanged.connect(self._schedule_viewport_update)

    def _schedule_viewport_update(self, *_):
        self._vp_timer.start()

    def fit_scene(self):
        self._auto_fit = True
        if not self.sceneRect().isEmpty():
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._schedule_viewport_update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._auto_fit and not self.sceneRect().isEmpty():
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._schedule_viewport_update()

    @Slot()
    def enable_pick_mode(self):
        self.set_pick_mode(True)

    @Slot()
    def disable_pick_mode(self):
        self.set_pick_mode(False)

    def set_pick_mode(self, enabled: bool):
        self._pick_mode = enabled
        if self._pick_mode:
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)

    def mousePressEvent(self, event):
        # intercept clicks if we're in pick mode
        if self._pick_mode:
            if event.button() == Qt.MouseButton.LeftButton:
                self.set_pick_mode(False)
                scene_pos = self.mapToScene(event.pos())
                # clamp to scene boundaries
                scene_bounds = self.sceneRect()
                bounded_x = max(scene_bounds.left(),
                                min(scene_bounds.right(), scene_pos.x()))
                bounded_y = max(scene_bounds.top(),
                                min(scene_bounds.bottom(), scene_pos.y()))
                self.pointPicked.emit(bounded_x, bounded_y)
            else:
                self.set_pick_mode(False)
                self.pointPicked.emit(None, None)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.fit_scene()

    def wheelEvent(self, event):
        self._auto_fit = False
        angle = event.angleDelta().y()
        scale_factor = 1.1 if angle >= 0 else (1.0 / 1.1)
        self.scale(scale_factor, scale_factor)
        self._schedule_viewport_update()


class Scrubber(QWidget):
    """
    Fine-grained scrubber-style slider control for careful colour grading.
    """
    valueChanged = Signal(int)
    rightClicked = Signal()

    def __init__(self, minimum, maximum, value,
                 fill="#C0C0C0", bg="#404040", parent=None):
        super().__init__(parent)
        self.setMinimumHeight(16)
        self.setMaximumHeight(32)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self._min = minimum
        self._max = maximum
        self._value = value
        self._default = value
        self._last_mouse_x = None
        # used to slightly delay position updates to allow mouse to fully move
        self._pending_mouse_x = None
        self._mousewarp_timer = QTimer(self)
        self._mousewarp_timer.setSingleShot(True)
        # color values
        self._fill_color = fill
        self._background_color = bg
        # wire up signals
        self._mousewarp_timer.timeout.connect(self.apply_pending_last_mouse_x)

    def value(self):
        return self._value

    def get_min_value(self):
        return self._min

    def get_max_value(self):
        return self._max

    def setValue(self, value):
        self._value = max(self._min, min(self._max, value))
        self.update()

    def set_last_mouse_x(self, x):
        self._last_mouse_x = x

    def apply_pending_last_mouse_x(self):
        self.set_last_mouse_x(self._pending_mouse_x)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            # hide and teleport mouse to center of widget
            if GLOBAL_FLAGS['platform'] != "wayland":
                self.setCursor(Qt.CursorShape.BlankCursor)
                center_x = self.width() // 2
                center_y = self.height() // 2
                local_center = QPoint(center_x, center_y)
                global_center = self.mapToGlobal(local_center)
                QCursor.setPos(global_center)
                QApplication.processEvents()
                self._pending_mouse_x = global_center.x()
                self._mousewarp_timer.start(1)
            else:
                self.set_last_mouse_x(event.globalPosition().x())
        elif event.button() == Qt.MouseButton.RightButton:
            self.rightClicked.emit()

    def mouseMoveEvent(self, event):
        if self._last_mouse_x is not None:
            delta_x = event.globalPosition().x() - self._last_mouse_x
            # teleport mouse to center of widget
            if GLOBAL_FLAGS['platform'] != 'wayland':
                center_x = self.width() // 2
                center_y = self.height() // 2
                local_center = QPoint(center_x, center_y)
                global_center = self.mapToGlobal(local_center)
                QCursor.setPos(global_center)
                x_pos = event.globalPosition().x()
                self._pending_mouse_x = x_pos
                self._mousewarp_timer.start(50)
            else:
                self.set_last_mouse_x(event.globalPosition().x())

            speed = 1.0
            modifiers = QApplication.keyboardModifiers()
            if modifiers & Qt.KeyboardModifier.ShiftModifier:
                speed = 5.0
            elif modifiers & Qt.KeyboardModifier.ControlModifier:
                speed = 0.2
            new_value = self._value + delta_x * speed
            new_value = max(self._min, min(self._max, new_value))
            if new_value != self._value:
                self._value = new_value
                self.valueChanged.emit(int(self._value))
                self.update()

    def increaseValSteps(self, step_count: int = 1):
        new_value = max(self._min,
                        min(self._value + ((self._max / 100) * step_count),
                            self._max))
        if new_value != self._value:
            self._value = new_value
            self.valueChanged.emit(int(self._value))
            self.update()

    def decreaseValSteps(self, step_count: int = 1):
        new_value = max(self._min,
                        min(self._value - ((self._max / 100) * step_count),
                            self._max))
        if new_value != self._value:
            self._value = new_value
            self.valueChanged.emit(int(self._value))
            self.update()

    def wheelEvent(self, event):
        speed = 10.0
        modifiers = QApplication.keyboardModifiers()
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            speed = 50.0
        elif modifiers & Qt.KeyboardModifier.ControlModifier:
            speed = 1.0
        if event.angleDelta().y() < 0:
            speed *= -1
        new_value = self._value + speed
        new_value = max(self._min, min(self._max, new_value))
        if new_value != self._value:
            self._value = new_value
            self.valueChanged.emit(int(self._value))
            self.update()

    def mouseReleaseEvent(self, event):
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        # delay also required here, to avoid overwrite from move event
        if GLOBAL_FLAGS['platform'] != 'wayland':
            self._pending_mouse_x = None
            self._mousewarp_timer.start(1)
        else:
            self.set_last_mouse_x(None)

    def resetToDefault(self):
        if self._value != self._default:
            self._value = self._default
            self.valueChanged.emit(int(self._value))
            self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.resetToDefault()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.isEnabled():
            bgcol = self._background_color
            fgcol = self._fill_color
        else:
            bgcol = "#444444"
            fgcol = "#555555"
        painter.fillRect(self.rect(), QColor(bgcol))
        fill = 0
        if self._max > self._min:
            fill = (self._value - self._min) / (self._max - self._min)
        painter.fillRect(0, 0,
                         int(self.width() * fill), self.height(),
                         QColor(fgcol))


class LabeledSlider(QWidget):
    """
    Slider with text label and numeric readout.
    """
    valueChanged = Signal(float)

    def __init__(self, label,
                 minimum, maximum, value, precision=100,
                 fill="#C0C0C0", bg="#404040",
                 emit_delay=100, parent=None):
        super().__init__(parent)
        self.precision = precision
        self._emit_delay = emit_delay
        self._opacity_effect = QGraphicsOpacityEffect(self)
        self._target_effect = QGraphicsColorizeEffect(self)
        self._target_effect.setColor(QColor("#ffff88"))

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 8)
        header = QHBoxLayout()
        self.label = QLabel(label)
        self.readout = QLabel(f"{value:.3f}")
        header.addWidget(self.label)
        # adding a stretch ensures label <-> readout are hard left + right
        header.addStretch()
        header.addWidget(self.readout)

        self.slider = Scrubber(int(minimum * precision),
                               int(maximum * precision),
                               int(value * precision),
                               fill, bg)
        self.slider.valueChanged.connect(self._on_slider_changed)
        self.slider.rightClicked.connect(self._on_right_click)

        layout.addLayout(header)
        layout.addWidget(self.slider)
        self.setLayout(layout)

    def _on_right_click(self):
        current_float = self.value()
        min_float = self.get_min_value()
        max_float = self.get_max_value()
        value, ok = QInputDialog.getDouble(self, "Set Value", "New value:",
                                           current_float, min_float, max_float,
                                           decimals=4)
        if ok:
            self.setValue(value)
            self.valueChanged.emit(value)

    def _on_slider_changed(self, raw_value):
        value = raw_value / self.precision
        self.readout.setText(f"{value:.3f}")
        self.valueChanged.emit(value)

    def value(self):
        return self.slider.value() / self.precision

    def get_min_value(self):
        return self.slider.get_min_value() / self.precision

    def get_max_value(self):
        return self.slider.get_max_value() / self.precision

    def resetToDefault(self):
        self.slider.resetToDefault()

    def increaseValSteps(self, step_count: int = 1):
        self.slider.increaseValSteps(step_count)

    def decreaseValSteps(self, step_count: int = 1):
        self.slider.decreaseValSteps(step_count)

    def setValue(self, value):
        self.slider.blockSignals(True)
        self.slider.setValue(int(value * self.precision))
        self.readout.setText(f"{value:.3f}")
        self.slider.blockSignals(False)

    def changeEvent(self, event):
        if event.type() == QEvent.Type.EnabledChange:
            if self.isEnabled():
                self._opacity_effect.setOpacity(1.0)
                self.setGraphicsEffect(self._opacity_effect)
            else:
                self._opacity_effect.setOpacity(0.2)
                self.setGraphicsEffect(self._opacity_effect)

    def target(self):
        self._target_effect.setStrength(0.6)
        self.setGraphicsEffect(self._target_effect)

    def untarget(self):
        self._target_effect.setStrength(0.0)
        self.setGraphicsEffect(self._target_effect)


class ColorPicker(QWidget):
    """
    Pick a color from the preview image.
    """
    pickRequested = Signal()
    valueChanged = Signal(float, float, Stage, QWidget)
    colorChanged = Signal(tuple)

    def __init__(self, label, stage: Stage=Stage.PRE_INV,
                 hide_value=False, parent=None):
        super().__init__(parent)
        self._point: QPoint = QPoint(0, 0)
        self._color: tuple[float, float, float] = None
        self._stage: Stage=stage

        main_layout = QVBoxLayout()
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        v_layout = QVBoxLayout(frame)
        v_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        h_layout = QHBoxLayout()
        h_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.button = QPushButton("Pick")
        self.button.setCheckable(True)
        self.button.clicked.connect(self._on_clicked)
        self.label = QLabel(f"<i>{label}</i>")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value_display = QLabel("None")
        h_layout.addWidget(self.button)
        h_layout.addItem(QSpacerItem(8, 32,
                                   QSizePolicy.Policy.Minimum,
                                   QSizePolicy.Policy.Minimum))
        if not hide_value:
            h_layout.addWidget(self.value_display)
        v_layout.addWidget(self.label)
        v_layout.addLayout(h_layout)
        main_layout.addWidget(frame)
        self.setLayout(main_layout)

    def _on_clicked(self):
        if self.button.isChecked():
            self.button.setText("...")
            self.pickRequested.emit()
        else:
            self.button.setText("Pick")

    def value(self):
        return (self._point.x(), self._point.y())

    def colorValue(self):
        return self._color

    @Slot()
    def finish_pick(self, point_x: float = None, point_y: float = None):
        # should only receive a value if it's waiting for one
        if self.button.isChecked():
            self.button.setChecked(False)
            self.button.setText("Pick")
            # we need != None because 0.0 is a valid value
            if point_x is not None and point_y is not None:
                self._point = QPoint(point_x, point_y)
                self.valueChanged.emit(point_x, point_y, self._stage, self)

    def update_color(self, color: tuple[float, float, float]):
        if color is not None and color[0] and color[1] and color[2]:
            self._color = color
            label_value = "    "
            # get final sRGB colour to use for preview
            sRGB_color = linear_to_sRGB(color)
            color_clipped = np.clip(sRGB_color, max=1.0, min=0.0) * 255
            self.value_display.setStyleSheet(f"background-color: rgb({color_clipped[0]}, {color_clipped[1]}, {color_clipped[2]});")
            self.colorChanged.emit(color)
        else:
            self._color = None
            label_value = None
            self.value_display.setStyleSheet("")
        self.value_display.setText(f"{label_value}")
