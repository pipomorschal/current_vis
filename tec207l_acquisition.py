"""Instrument selection and acquisition for the TEC207L sweep waveform."""
from collections import deque
import csv
from datetime import datetime
import threading
import time
from typing import NamedTuple

import numpy as np
from PySide6 import QtCore, QtWidgets
from serial.tools import list_ports

from keithley2000 import BAUD_RATES, FUNCTIONS, KeithleySettings
from scope_capture_process import capture_isolated
from signal_data_class import SignalData
from signal_analysis_utils import Analysis
from signal_data_import import ScopeCaptureConfig
from tec_sine_widget import KeithleyReadWorker


class Observation(NamedTuple):
    at: float
    stamp: str
    value: float | None
    offset: float | str
    unit: str = ""
    filename: str = ""


class ScopeRead(QtCore.QThread):
    def __init__(self, config, path, parent):
        super().__init__(parent)
        self.config, self.path = config, path
        self.cancelled = threading.Event()
        self.data = self.error = None
        self.measure_line = parent.combined
        self.line_peak = self.line_error = None

    def run(self):
        try:
            self.data = capture_isolated(self.config, self.path, cancelled=self.cancelled)
            self.at = float(self.data.metadata.get("scope_stopped_monotonic", time.monotonic()))
            self.stamp = self.data.metadata.get("scope_stopped_at", datetime.now().astimezone().isoformat())
            if self.measure_line:
                try:
                    self.line_peak = Analysis.bandpass_readback(self.data, 50.)[2]
                except Exception as exc:
                    self.line_error = str(exc)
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
        self.scope_worker = None
        self.meter_samples = deque(maxlen=200000)
        self.ac_samples = deque(maxlen=10000)
        self.scope_samples = deque(maxlen=10000)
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
        self.source.addItems(["Oscilloscope", "DMM", "DMM + Oscilloscope"])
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
        self.pages = QtWidgets.QTabWidget()
        self.form.addRow(self.pages)
        self.controls = {"source": self.source, "auto": self.auto}
        for kind in ("scope", "meter"):
            page = QtWidgets.QWidget()
            self.pages.addTab(page, "Oscilloscope" if kind == "scope" else "Keithley 2000")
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
            copy.clicked.connect(lambda _, meter=kind == "meter": self.copy_settings(meter))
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
        return self.source.currentIndex() in (1, 2)

    @property
    def scope(self):
        return self.source.currentIndex() in (0, 2)

    @property
    def combined(self):
        return self.source.currentIndex() == 2

    def source_changed(self):
        self.scope_samples.clear()
        self.view.clear_history()
        self.view.set_data(None)
        if self.meter and not self.port.currentText() and self.window_owner:
            self.copy_settings()
        elif not self.meter and self.window_owner:
            self.view.set_data(self.window_owner.data)
        self.view.refresh()
        self.describe()

    def describe(self):
        if self.combined:
            self.status.setText("DMM for slow modulation and scope for 50 Hz. Both instruments share one CSV.")
        elif self.meter:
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
        self.pages.setTabVisible(0, self.scope)
        self.pages.setTabVisible(1, self.meter)
        self.pages.setCurrentIndex(1 if self.meter else 0)
        self.dialog.setWindowTitle(self.source.currentText())
        if self.meter:
            self._ports()
        if self.scope and self.window_owner:
            box = self.window_owner.combo_scope_resource
            current = self.resource.currentText()
            self.resource.clear()
            self.resource.addItems([box.itemText(i) for i in range(box.count())])
            self.resource.setEditText(current)
        self.dialog.exec()
        self.describe()

    def copy_settings(self, meter=None):
        w = self.window_owner
        if w is None:
            return
        if meter is None:
            meter = self.meter
        if meter:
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

    def configuration(self, meter=None):
        c, w = self.controls, self.window_owner
        if meter is None:
            meter = self.meter
        if meter:
            port = self.port.currentText().strip()
            if self.tec._connection and self.tec._connection.port.casefold() == port.casefold():
                raise ValueError("Choose a different COM port from the TEC207L.")
            if w and w.tec_sine_widget.meter_worker is not None:
                raise ValueError("Stop the TEC sine meter first.")
            return KeithleySettings(port, int(c["meter_baud"].currentText()), c["meter_function"].currentText(),
                                    c["meter_interval"].value(), c["meter_timeout"].value(),
                                    c["meter_flow"].currentText() == "XON/XOFF", c["meter_terminator"].currentText())
        if not self.resource.currentText().strip():
            self.copy_settings(False)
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
        self.scope_config = self.configuration(False) if self.combined else self.config
        self.channel = channel
        self.frequency = self.tec._value(channel, "frequency_hz")
        if self.frequency <= 0:
            raise ValueError("Select a positive sine frequency.")
        kind = "dmm_scope" if self.combined else ("dmm" if self.meter else "scope")
        self.path = self.tec._result_path(f"CH{channel}_{kind}_peaks")
        try:
            self.file = self.path.open("x", encoding="utf-8", newline="")
            self.writer = csv.writer(self.file)
            columns = ["Time", "TEC_channel", "DC_offset_C", "temperature_C", "frequency_Hz",
                       "AC_peak", "50Hz_peak", "unit", "source", "record", "status"]
            if self.combined:
                columns += ["elapsed_s", "DMM_reading", "DMM_time", "DMM_age_s", "AC_time",
                            "scope_time", "scope_age_s", "scope_unit", "scope_file",
                            "TEC_time", "TEC_target_C", "TEC_current_A", "TEC_resistance_ohm", "TEC_enabled"]
            self.writer.writerow(columns)
            self.file.flush()
            if self.meter:
                self.raw = self.path.with_name(self.path.stem + "_readings.csv").open("x", encoding="utf-8", newline="")
                self.raw_writer = csv.writer(self.raw)
                self.raw_writer.writerow(["Time", "elapsed_s", "reading", "unit", "DC_offset_C", "temperature_C"])
        except Exception:
            self._close_files()
            raise
        self.rows.clear()
        self.meter_samples.clear()
        self.ac_samples.clear()
        self.scope_samples.clear()
        self.started = time.monotonic()
        self.last_program = None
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
        self.scope_worker = ScopeRead(self.scope_config, path, self)
        self.scope_worker.finished.connect(self._scope_finished)
        self.scope_worker.start()

    def remember_program(self, job):
        if self.active and job.channel == self.channel and job.program_started is not None:
            self.last_program = job.program_started, time.monotonic(), job.kind, job.program

    def _temperature(self, now):
        if self.tec._connected:
            return next((s for s in reversed(self.tec._history[self.channel])
                         if self.tec.connected_since <= s["monotonic"] <= now), {})
        return {}

    def _context(self, now):
        offset = ""
        job = self.tec._jobs.get(self.channel)
        program = self.last_program
        if job and job.program_started is not None and job.program_started <= now:
            program = job.program_started, now, job.kind, job.program
        if program and program[0] <= now <= program[1]:
            start, _, kind, plan = program
            if kind == "sine_sweep":
                offset = plan.offsets.target_at(now - start)
            elif kind == "sine":
                offset = plan.center
        return offset, self._temperature(now).get("actual", "")

    def log_temperature(self, channel, sample):
        if not self.active or not self.combined or channel != self.channel or self.stopping:
            return
        at = sample["monotonic"]
        if at >= self.started:
            try:
                self._combined_row("TEC207L", at, sample["timestamp"], self._context(at), "")
            except Exception as exc:
                self.fail(str(exc))

    def _combined_row(self, source, at, stamp, context, record, status=""):
        # Match by measurement time, not the order in which worker threads finish.
        def preceding(samples):
            sample = next((s for s in reversed(samples) if s.at <= at), None)
            return sample if sample and sample.offset == context[0] else None

        meter = preceding(self.meter_samples)
        ac = preceding(self.ac_samples)
        scope = preceding(self.scope_samples)
        offset, temp = context
        tec = self._temperature(at)
        self.writer.writerow([stamp, self.channel, offset, temp, self.frequency,
                              ac.value if ac else "", scope.value if scope else "", self.config.unit,
                              source, record, status, at - self.started,
                              meter.value if meter else "", meter.stamp if meter else "", at - meter.at if meter else "",
                              ac.stamp if ac else "", scope.stamp if scope else "", at - scope.at if scope else "",
                              scope.unit if scope else "", scope.filename if scope else "",
                              *(tec.get(k, "") for k in ("timestamp", "target", "current", "resistance", "enable"))])
        self.file.flush()

    @QtCore.Slot(object)
    def _reading(self, row):
        if self.error:
            return
        try:
            context = self._context(row["monotonic"])
            self.raw_writer.writerow([row["timestamp"], row["elapsed_seconds"], row["value"], row["unit"], *context])
            self.raw.flush()
            t = row["elapsed_seconds"]
            if self.combined:
                t = row["monotonic"] - self.started
                self.meter_samples.append(Observation(row["monotonic"], row["timestamp"], row["value"], context[0]))
                self._combined_row("DMM", row["monotonic"], row["timestamp"], context, t)
                # Ensure even the first scope record has a preceding meter sample.
                if self.count == 0:
                    self._capture()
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
        self.last_display = self.rows[-1][0]
        while len(self.rows) > 4 and self.rows[-1][0] - self.rows[1][0] > max(3 / self.frequency, 30):
            self.rows.popleft()
        data = meter_waveform(self.rows, self.config)
        self._publish(data, row["timestamp"], context, self.last_display)
        line = "scope 50 Hz" if self.combined else "50 Hz unavailable"
        self.status.setText(f"CH{self.channel} · {row['value']:.8g} {row['unit']} · {line} · {self.path.name}")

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
            if self.combined:
                at = self.started + record
                self.ac_samples.append(Observation(at, row[0], worker.peaks.get("ac"), row[2]))
                self._combined_row("DMM fit", at, row[0], row[2:4], record, worker.errors.get("ac", ""))
            else:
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
        if self.scope_worker:
            self.scope_worker.cancel()
        self._finish_if_idle()

    def _finished(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        self.stop()

    def _scope_finished(self):
        worker, self.scope_worker = self.scope_worker, None
        worker.deleteLater()
        if worker.error and not self.stopping:
            if self.combined:
                at, stamp = time.monotonic(), datetime.now().astimezone().isoformat()
                context = self._context(at)
                self.scope_samples.append(Observation(at, stamp, None, context[0]))
                self.line_error = worker.error
                try:
                    self._combined_row("Oscilloscope", at, stamp, context, "", worker.error)
                except OSError as exc:
                    self.fail(str(exc))
                    return
            self.fail(worker.error)
            return
        if worker.data is None:
            self._finish_if_idle()
            return
        context = self._context(worker.at)
        if not self.combined:
            self._publish(worker.data, worker.stamp, context, worker.path.name)
            return
        unit = worker.data.metadata.get("amplitude_unit", "V")
        self.scope_samples.append(Observation(worker.at, worker.stamp, worker.line_peak, context[0], unit, worker.path.name))
        try:
            self._combined_row("Oscilloscope", worker.at, worker.stamp, context, worker.path.name,
                               worker.line_error or "")
        except Exception as exc:
            self.fail(str(exc))
            return
        self.line_error = worker.line_error
        self.view.refresh()
        if self.stopping:
            self._finish_if_idle()
        else:
            self.timer.start(round(self.controls["pause"].value() * 1000))

    def _close_files(self):
        for handle in (self.file, self.raw):
            if handle:
                handle.close()
        self.file = self.raw = None

    def _finish_if_idle(self):
        if self.worker or self.scope_worker or self.view._worker:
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
