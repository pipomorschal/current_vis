"""TEC207L controller settings and sweep diagnostics."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from tec207l.configuration import (BAUD_REGISTERS, CHANNEL_SETTINGS, DEVICE_SETTINGS,
                                    SETTING_CHOICES, SETTINGS, ramp_rate_limits)
from tec207l.protocol import build_general_query, build_query


class Tec207LSettingsWidget(QtWidgets.QWidget):
    read_requested = QtCore.Signal()
    write_requested = QtCore.Signal(int, str, int)
    diagnostics_requested = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._controls = {}
        self._buttons = {}
        self._readbacks = {}
        self._values = {}
        self._ramp_scale = 1000
        self._port = self._firmware = ""
        self._build_ui()
        self.reset_connection()
        self.update_controls(False, False, set())

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        self._link = QtWidgets.QLabel()
        self._link.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        layout.addWidget(self._link)
        settings_layout = QtWidgets.QHBoxLayout()
        left = QtWidgets.QVBoxLayout()
        serial, serial_form = self._group("Controller serial settings")
        for register in (*BAUD_REGISTERS, "ADDRESS"):
            self._add_setting(serial_form, 0, register)
        left.addWidget(serial)
        control, control_form = self._group("Controller output settings")
        for register in ("FPWM", "CONTMODE"):
            self._add_setting(control_form, 0, register)
        left.addWidget(control)
        left.addStretch()
        settings_layout.addLayout(left, 1)

        channels = QtWidgets.QVBoxLayout()
        for ch in (1, 2):
            group, form = self._group(f"CH{ch} temperature control")
            for register in CHANNEL_SETTINGS:
                self._add_setting(form, ch, register)
            channels.addWidget(group)
        channels.addStretch()
        settings_layout.addLayout(channels, 1)
        layout.addLayout(settings_layout)

        buttons = QtWidgets.QHBoxLayout()
        self._read = QtWidgets.QPushButton("Read settings")
        self._read.clicked.connect(self.read_requested)
        self._diagnostics = QtWidgets.QPushButton()
        self.set_diagnostic_channel(1)
        self._diagnostics.clicked.connect(self.diagnostics_requested)
        buttons.addWidget(self._read)
        buttons.addWidget(self._diagnostics)
        buttons.addStretch()
        layout.addLayout(buttons)
        self._status = QtWidgets.QLabel()
        self._status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._status.setWordWrap(True)
        layout.addWidget(self._status)
        self._diagnostic_output = QtWidgets.QPlainTextEdit()
        self._diagnostic_output.setReadOnly(True)
        self._diagnostic_output.setPlaceholderText("Controller faults, temperature, and channel readings")
        layout.addWidget(self._diagnostic_output, 1)

    @staticmethod
    def _group(title):
        group = QtWidgets.QGroupBox(title)
        form = QtWidgets.QFormLayout(group)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        return group, form

    def _add_setting(self, form, channel, register):
        key = (channel, register)
        if register in SETTING_CHOICES:
            control = QtWidgets.QComboBox()
            control.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            control.setMinimumContentsLength(10)
            for code, label in SETTING_CHOICES[register].items():
                control.addItem(label, code)
            control.setCurrentIndex(-1)
            control.currentIndexChanged.connect(lambda: self._update_apply(key))
        elif register == "ADDRESS":
            control = QtWidgets.QSpinBox()
            control.setRange(0, 255)
            control.valueChanged.connect(lambda: self._update_apply(key))
        else:
            control = QtWidgets.QDoubleSpinBox()
            if register == "SPEED":
                control.setSuffix(" °C/s")
            else:
                control.setDecimals(2)
                control.setRange(0.10, 2.50)
                control.setSingleStep(0.01)
            control.valueChanged.connect(lambda: self._update_apply(key))
        query = build_query(channel, register) if channel else build_general_query(register)
        tooltip = query.decode("ascii")
        if register == "SPEED":
            tooltip += "\nA value of zero removes the ramp limit."
        elif register == "CONTMODE":
            tooltip += "\nFollower modes use the sensor on CH2."
        control.setToolTip(tooltip)
        control.setEnabled(False)

        button = QtWidgets.QPushButton("Apply")
        button.clicked.connect(lambda: self.write_requested.emit(channel, register, self._register_value(key)))
        readback = QtWidgets.QLabel("—")
        readback.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._controls[key], self._buttons[key], self._readbacks[key] = control, button, readback
        row = QtWidgets.QHBoxLayout()
        row.addWidget(control, 1)
        row.addWidget(button)
        row.addWidget(readback)
        form.addRow(SETTINGS[register], row)

    def connected_to(self, port: str, baudrate: int, firmware: str):
        self._port, self._firmware = port, firmware
        self.set_link_rate(baudrate)
        try:
            scale, maximum = ramp_rate_limits(firmware)
        except ValueError:
            # Read settings will report the firmware-dependent fields separately.
            return
        self._ramp_scale = scale
        for channel in (1, 2):
            speed = self._controls[channel, "SPEED"]
            speed.setDecimals(2 if scale == 100 else 3)
            speed.setRange(0, maximum / scale)
            speed.setSingleStep(1 / scale)

    def set_link_rate(self, baudrate: int):
        self._link.setText(f"PC link {self._port} at {baudrate} baud   |   Firmware {self._firmware}")

    def set_diagnostic_channel(self, channel: int):
        self._diagnostics.setText(f"Read CH{channel} diagnostics")

    def reset_connection(self):
        self._link.setText("Connect to the TEC207L to read its settings.")
        self._status.clear()
        self._diagnostic_output.clear()
        self._values.clear()
        for key, control in self._controls.items():
            self._readbacks[key].setText("—")
            self._readbacks[key].setToolTip("")
            if isinstance(control, QtWidgets.QComboBox):
                control.setCurrentIndex(-1)

    def _register_value(self, key):
        control = self._controls[key]
        if isinstance(control, QtWidgets.QComboBox):
            return control.currentData()
        if key[1] == "SPEED":
            return round(control.value() * self._ramp_scale)
        if key[1] == "CHRATIO":
            return round(control.value() * 100)
        return control.value()

    def _update_apply(self, key):
        control = self._controls[key]
        self._buttons[key].setEnabled(control.isEnabled() and key in self._values
                                      and self._register_value(key) != self._values[key])

    def update_controls(self, connected: bool, pending: bool, busy_channels: set[int]):
        self._read.setEnabled(connected and not pending)
        self._diagnostics.setEnabled(connected and not pending)
        for key, control in self._controls.items():
            channel, _ = key
            idle = channel not in busy_channels if channel else not busy_channels
            control.setEnabled(connected and not pending and idle and key in self._values)
            self._update_apply(key)

    def set_status(self, message):
        self._status.setText(message)

    def show_settings(self, result):
        self._values.clear()
        for key, value in result["values"].items():
            self._show_value(key, value)
        for key, error in result["errors"].items():
            self._readbacks[key].setText("Unavailable")
            self._readbacks[key].setToolTip(error)
        count = len(result["values"])
        missing = len(result["errors"])
        message = f"Read {count} settings."
        if missing:
            message += f" {missing} unavailable. Hover over the readback field for details."
        self.set_status(message)

    def show_write_result(self, channel, result):
        register = result["register"]
        self._show_value((channel, register), result["value"])
        self.set_link_rate(result["baudrate"])
        prefix = f"CH{channel} " if channel else ""
        self.set_status(f"Verified {prefix}{SETTINGS[register].lower()} on the controller.")

    def _show_value(self, key, value):
        control = self._controls[key]
        self._values[key] = value
        if isinstance(control, QtWidgets.QComboBox):
            control.setCurrentIndex(control.findData(value))
            formatted = control.currentText()
        else:
            scale = {"SPEED": self._ramp_scale, "CHRATIO": 100}.get(key[1], 1)
            control.setValue(value / scale if scale != 1 else value)
            formatted = control.text()
        readback = f"Mode {value}" if key[1] == "CONTMODE" else f"Readback {formatted}"
        self._readbacks[key].setText(readback)
        self._readbacks[key].setToolTip(f"{key[1]}={value}")
        self._update_apply(key)

    def show_diagnostics(self, readings):
        self._diagnostic_output.setPlainText("\n".join(f"{label}    {value}" for label, value in readings))
        self.set_status("Diagnostics updated.")
