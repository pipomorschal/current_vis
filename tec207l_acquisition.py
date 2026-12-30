"""Instrument selection and acquisition for the TEC207L sweep waveform."""
from collections import deque
import csv
from datetime import datetime
import threading
import time

import numpy as np
from PySide6 import QtCore, QtWidgets
from serial.tools import list_ports

from keithley2000 import BAUD_RATES, FUNCTIONS, KeithleySettings
from scope_capture_process import capture_isolated
from signal_data_class import SignalData
from signal_data_import import ScopeCaptureConfig
from tec_sine_widget import KeithleyReadWorker


class ScopeRead(QtCore.QThread):
    def __init__(self, config, path, parent):
        super().__init__(parent)
        self.config, self.path = config, path
        self.cancelled = threading.Event()
        self.data = self.error = None

    def run(self):
        try:
            self.data = capture_isolated(self.config, self.path, cancelled=self.cancelled)
        except Exception as exc:
            self.error = str(exc)

    def cancel(self):
        self.cancelled.set()


def meter_waveform(rows, settings):
    """Keep actual timestamps for display. Only interpolate small timing jitter for filtering."""
    times, values = np.asarray(rows, dtype=float).T
    rate = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0
    return SignalData(times, values, f"Keithley 2000 {settings.port} · {settings.function} · {rate:.3g} samples/s",
                      rate, {"resource": settings.port, "channel": settings.function,
                             "amplitude_unit": settings.unit, "source": "Keithley 2000"})


def uniform_meter_data(data):
    if data.n_samples < 4:
        raise ValueError("Waiting for more meter readings.")
    if data.sampling_rate <= 0 or np.max(np.diff(data.time)) > 2.5 / data.sampling_rate:
        raise ValueError("Gap in meter readings. Waiting for continuous data.")
    t = np.linspace(data.time[0], data.time[-1], data.n_samples)
    return SignalData(t, np.interp(t, data.time, data.amplitude), sampling_rate=data.sampling_rate)


class SweepAcquisition(QtWidgets.QWidget):
    busy_changed = QtCore.Signal(bool)

    def __init__(self, tec, view):
        super().__init__()
        self.tec, self.view = tec, view
        self.window_owner = None
        self.worker = self.file = self.raw = None
        self.pending_capture = self.pending_log = None
        self.active = self.stopping = False
        self.auto_channel = None
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._capture)
        self.rows = deque(maxlen=200000)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        bar = QtWidgets.QHBoxLayout()
        layout.addLayout(bar)
        self.source = QtWidgets.QComboBox()
        self.source.addItems(["Oscilloscope", "DMM"])
        self.settings_button = QtWidgets.QPushButton("Instrument settings…")
        self.auto = QtWidgets.QCheckBox("Log with DC sweep")
        self.button = QtWidgets.QPushButton("Start logging")
        for control in (self.source, self.settings_button, self.auto, self.button):
            bar.addWidget(control)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.status.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.dialog = QtWidgets.QDialog(self)
        self.form = QtWidgets.QFormLayout(self.dialog)
        self.pages = QtWidgets.QStackedWidget()
        self.form.addRow(self.pages)
        self.controls = {"source": self.source, "auto": self.auto}
        for kind in ("scope", "meter"):
            page = QtWidgets.QWidget()
            self.pages.addWidget(page)
            form = QtWidgets.QFormLayout(page)
            def combo(key, label, options=(), editable=False):
                box = QtWidgets.QComboBox()
                box.setEditable(editable)
                box.addItems(list(options))
                form.addRow(label, box)
                self.controls[key] = box
                return box
            def number(key, label, low, high, value, suffix):
                box = QtWidgets.QSpinBox() if isinstance(low, int) else QtWidgets.QDoubleSpinBox()
                box.setRange(low, high)
                box.setValue(value)
                box.setSuffix(suffix)
                form.addRow(label, box)
                self.controls[key] = box
            if kind == "scope":
                self.resource = combo("resource", "VISA resource", editable=True)
                combo("channel", "Channel", ["CH1", "CH2", "CH3", "CH4"])
                number("points", "Points", 2, 1000000000, 10000000, "")
                number("timeout", "VISA timeout", 100, 3600000, 5000, " ms")
                number("pause", "Pause after capture", 0., 86400, 1, " s")
                self.display = QtWidgets.QCheckBox("Match scope display window")
                form.addRow(self.display)
                self.controls["display"] = self.display
                self.fresh = QtWidgets.QCheckBox("Wait for a fresh trigger")
                form.addRow(self.fresh)
                self.controls["fresh"] = self.fresh
                number("trigger_wait", "Trigger timeout", 1., 86400, 30, " s")
                copy = QtWidgets.QPushButton("Copy Time settings")
            else:
                self.port = combo("meter_port", "Keithley 2000 COM port", editable=True)
                scan = QtWidgets.QPushButton("Refresh COM ports")
                scan.clicked.connect(self._ports)
                form.addRow(scan)
                combo("meter_baud", "Baud (8N1)", map(str, BAUD_RATES)).setCurrentText("9600")
                combo("meter_flow", "Flow control", ["None", "XON/XOFF"])
                combo("meter_terminator", "Terminator", ["Auto", "CR", "CRLF", "LF"])
                combo("meter_function", "Function", FUNCTIONS)
                number("meter_interval", "Read interval", .1, 86400, 1, " s")
                number("meter_timeout", "Read timeout", .5, 60, 5, " s")
                copy = QtWidgets.QPushButton("Copy TEC sine meter settings")
            copy.clicked.connect(self.copy_settings)
            form.addRow(copy)
        done = QtWidgets.QPushButton("Done")
        done.clicked.connect(self.dialog.accept)
        self.form.addRow(done)
        self.source.currentIndexChanged.connect(self.source_changed)
        self.settings_button.clicked.connect(self.edit)
        self.button.clicked.connect(self.toggle)
        self.source_changed()

    @property
    def meter(self):
        return self.source.currentIndex() == 1

    def source_changed(self):
        self.view.clear_history()
        self.view.set_data(None)
        if self.meter and not self.port.currentText() and self.window_owner:
            self.copy_settings()
        elif not self.meter and self.window_owner:
            self.view.set_data(self.window_owner.data)
        self.view.refresh()
        self.describe()

    def describe(self):
        if self.meter:
            self.status.setText(f"Keithley 2000 · {self.port.currentText() or 'select COM port'} · "
                                "50 Hz unavailable at ≤10 readings/s. Use the scope for 50 Hz.")
        else:
            self.status.setText(f"{self.resource.currentText() or 'Use Time settings'} · "
                                "Scope captures are saved as HDF5 with a peak CSV.")

    def _ports(self):
        current = self.port.currentText()
        self.port.clear()
        self.port.addItems([p.device for p in list_ports.comports()])
        self.port.setEditText(current)

    def edit(self):
        self.pages.setCurrentIndex(self.source.currentIndex())
        self.dialog.setWindowTitle("Keithley 2000 · RS232" if self.meter else "Oscilloscope")
        if self.meter:
            self._ports()
        elif self.window_owner:
            box = self.window_owner.combo_scope_resource
            current = self.resource.currentText()
            self.resource.clear()
            self.resource.addItems([box.itemText(i) for i in range(box.count())])
            self.resource.setEditText(current)
        self.dialog.exec()
        self.describe()

    def copy_settings(self):
        w = self.window_owner
        if w is None:
            return
        if self.meter:
            for key, box in self.controls.items():
                if key.startswith("meter_"):
                    original = getattr(w.tec_sine_widget, key)
                    if isinstance(box, QtWidgets.QComboBox):
                        box.setCurrentText(original.currentText())
                    else:
                        box.setValue(original.value())
        else:
            self.resource.setEditText(w.combo_scope_resource.currentText())
            self.controls["channel"].setCurrentText(w.combo_scope_channel.currentText())
            self.controls["points"].setValue(w.spin_scope_points.value())
            self.controls["timeout"].setValue(w.spin_scope_timeout_ms.value())
            self.display.setChecked(w.check_scope_display_window.isChecked())

    def configuration(self):
        c, w = self.controls, self.window_owner
        if self.meter:
            port = self.port.currentText().strip()
            if self.tec._connection and self.tec._connection.port.casefold() == port.casefold():
                raise ValueError("Choose a different COM port from the TEC207L.")
            if w and w.tec_sine_widget.meter_worker is not None:
                raise ValueError("Stop the TEC sine meter first.")
            return KeithleySettings(port, int(c["meter_baud"].currentText()), c["meter_function"].currentText(),
                                    c["meter_interval"].value(), c["meter_timeout"].value(),
                                    c["meter_flow"].currentText() == "XON/XOFF", c["meter_terminator"].currentText())
        if not self.resource.currentText().strip():
            self.copy_settings()
        resource = self.resource.currentText().strip()
        if resource in ("", "No VISA resource", "pyvisa not installed"):
            raise ValueError("Choose a VISA resource in Instrument settings.")
        if w and (w._scope_thread or w._scope_logging_active or w.sweep_widget.is_busy or w.rf_capture_widget.is_busy
                  or w.tec_pid_widget.worker or w.tec_sine_widget.worker or w.tec_sine_widget.recording_worker):
            raise ValueError("Another acquisition is running. Stop it first.")
        return ScopeCaptureConfig(resource, c["channel"].currentText(), c["points"].value(),
                                  c["timeout"].value(), match_scope_display=self.display.isChecked(),
                                  fresh_trigger=self.fresh.isChecked(), trigger_wait_seconds=c["trigger_wait"].value())

    def toggle(self):
        if self.active:
            self.stop()
            return
        try:
            self.start(self.tec.channel.currentIndex() + 1)
        except Exception as exc:
            self.status.setText(str(exc))

    def start(self, channel, automatic=False):
        if self.active:
            raise ValueError("Sweep logging is already running.")
        self.config = self.configuration()
        self.channel = channel
        self.frequency = self.tec._value(channel, "frequency_hz")
        if self.frequency <= 0:
            raise ValueError("Select a positive sine frequency.")
        self.path = self.tec._result_path(f"CH{channel}_{'dmm' if self.meter else 'scope'}_peaks")
        try:
            self.file = self.path.open("x", encoding="utf-8", newline="")
            self.writer = csv.writer(self.file)
            self.writer.writerow(["Time", "TEC_channel", "DC_offset_C", "temperature_C", "frequency_Hz",
                                  "AC_peak", "50Hz_peak", "unit", "source", "record", "status"])
            self.file.flush()
            if self.meter:
                self.raw = self.path.with_name(self.path.stem + "_readings.csv").open("x", encoding="utf-8", newline="")
                self.raw_writer = csv.writer(self.raw)
                self.raw_writer.writerow(["Time", "elapsed_s", "reading", "unit", "DC_offset_C", "temperature_C"])
        except Exception:
            self._close_files()
            raise
        self.rows.clear()
        self.error = None
        self.last_display = -1
        self.count = 0
        self.active = True
        self.auto_channel = channel if automatic else None
        self.view.clear_history()
        self.view.set_data(None)
        self.view.set_frequency(self.frequency, channel)
        self.status.setText(f"CH{channel} · {self.path}")
        self.button.setText("Stop logging")
        for control in (self.source, self.settings_button, self.auto):
            control.setEnabled(False)
        self.busy_changed.emit(True)
        if self.meter:
            self.worker = KeithleyReadWorker(self.config, self)
            self.worker.reading.connect(self._reading)
            self.worker.status.connect(self.status.setText)
            self.worker.outcome.connect(self._outcome)
            self.worker.finished.connect(self._finished)
            self.worker.start()
        else:
            self._capture()

    def _capture(self):
        if self.stopping or not self.active:
            return
        self.count += 1
        path = self.path.with_name(f"{self.path.stem}_{self.count:05d}.h5")
        self.worker = ScopeRead(self.config, path, self)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _context(self, now):
        offset = temp = ""
        job = self.tec._jobs.get(self.channel)
        if job and job.program_started is not None:
            elapsed = max(0., now - job.program_started)
            if job.kind == "sine_sweep":
                offset = job.program.offsets.target_at(elapsed)
            elif job.kind == "sine":
                offset = job.program.center
        history = self.tec._history[self.channel]
        if self.tec._connected and history and history[-1]["monotonic"] >= self.tec.connected_since:
            temp = history[-1]["actual"]
        return offset, temp

    @QtCore.Slot(object)
    def _reading(self, row):
        if self.error:
            return
        try:
            context = self._context(row["monotonic"])
            self.raw_writer.writerow([row["timestamp"], row["elapsed_seconds"], row["value"], row["unit"], *context])
            self.raw.flush()
            t = row["elapsed_seconds"]
            if self.rows and (t - self.rows[-1][0] > 2.5 * self.config.interval_seconds or context[0] != self.last_offset):
                self.rows.clear()
            self.last_offset = context[0]
            self.rows.append((t, row["value"]))
            self.last_row = row, context
            if t - self.last_display >= .5 and self.view._worker is None:
                self._display_meter()
        except Exception as exc:
            self.fail(str(exc))

    def _display_meter(self):
        row, context = self.last_row
        self.last_display = row["elapsed_seconds"]
        while len(self.rows) > 4 and self.rows[-1][0] - self.rows[1][0] > max(3 / self.frequency, 30):
            self.rows.popleft()
        data = meter_waveform(self.rows, self.config)
        self._publish(data, row["timestamp"], context, self.last_display)
        self.status.setText(f"CH{self.channel} · {row['value']:.8g} {row['unit']} · 50 Hz unavailable · {self.path.name}")

    def _publish(self, data, stamp, context, record):
        if self.view._worker:
            self.pending_capture = data, stamp, context, record
            return
        if not data.n_samples or data.time.shape != data.amplitude.shape or np.iscomplexobj(data.amplitude):
            self.fail("Instrument returned an invalid waveform.")
            return
        self.view.set_capture(data)
        self.pending_log = [stamp, self.channel, *context, self.frequency], record

    def filtered(self, worker):
        if not self.active:
            return
        if self.pending_capture:
            capture, self.pending_capture = self.pending_capture, None
            self._publish(*capture)
            return
        if not self.pending_log:
            if self.stopping:
                self._finish_if_idle()
            return
        row, record = self.pending_log
        self.pending_log = None
        try:
            self.writer.writerow([*row, worker.peaks.get("ac", ""), worker.peaks.get("line", ""),
                                  worker.data.metadata.get("amplitude_unit", ""), self.source.currentText(),
                                  record, " | ".join(worker.errors.values())])
            self.file.flush()
        except Exception as exc:
            self.fail(str(exc))
            return
        if self.stopping:
            self._finish_if_idle()
        elif not self.meter:
            self.timer.start(round(self.controls["pause"].value() * 1000))

    def _outcome(self, message):
        if "error" in message.lower() or "failed" in message.lower():
            self.fail(message)

    def fail(self, message):
        self.error = message
        if self.auto_channel in self.tec._jobs:
            self.tec._jobs[self.auto_channel].stop_event.set()
            self.tec._message(f"Sweep stopped after logging failure: {message}")
        self.status.setText(message)
        self.stop()

    def stop(self):
        if not self.active:
            return
        self.stopping = True
        self.timer.stop()
        self.button.setEnabled(False)
        if self.worker:
            self.worker.cancel()
        self._finish_if_idle()

    def _finished(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        if self.meter:
            self.stopping = True
        elif worker.data is not None:
            self._publish(worker.data, datetime.now().astimezone().isoformat(),
                          self._context(time.monotonic()), worker.path.name)
            return
        elif worker.error and not self.stopping:
            self.fail(worker.error)
            return
        self._finish_if_idle()

    def _close_files(self):
        for handle in (self.file, self.raw):
            if handle:
                handle.close()
        self.file = self.raw = None

    def _finish_if_idle(self):
        if self.worker or self.view._worker:
            return
        if not self.error and self.meter and self.rows and self.rows[-1][0] != self.last_display:
            self._display_meter()
            return
        try:
            self._close_files()
        except OSError as exc:
            self.error = f"Closing log failed: {exc}"
        self.active = self.stopping = False
        self.auto_channel = None
        for control in (self.source, self.settings_button, self.auto, self.button):
            control.setEnabled(True)
        self.button.setText("Start logging")
        self.status.setText(self.error or f"Stopped · {self.path}")
        self.busy_changed.emit(False)
