from __future__ import annotations

from datetime import datetime
from dataclasses import replace
from pathlib import Path
import time
import logging
from logging.handlers import RotatingFileHandler
import threading

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from data_manager_signal_loader import DataManager
from file_preview_dialog import FilePreviewDialog
from signal_analysis_utils import Analysis
from signal_data_class import SignalData
from signal_data_import import OscilloscopeImporter, ScopeCaptureConfig, ScopeCommunicationError
from plot_panel_widget import PlotPanel
from frequency_sweep_widget import FrequencyInput, FrequencySweepWidget
from rf_capture_widget import RfCaptureWidget
from recording_plot_widget import RecordingPlotWidget
from capture_playback_widget import CapturePlaybackWidget
from mini_game_widget import MiniGameWidget
from scope_capture_process import capture_isolated
from recording_temperatures import read_optional_temperatures, apply_tec_sweep_setpoint
from tec_temperature_sweep import TecTemperatureSweep
from tec_pid_widget import TecPidWidget
from tec207l_widget import Tec207LWidget
from tec_sine_widget import TecSineWidget
from scope_recording_io import next_scope_logging_path
from tec_output_worker import TecShutdownWorker
from gui_configuration import default_config_path, save_configuration, load_configuration
from text_measurements import TextImportCancelled
from channel_math import ChannelMathError, channel_aliases, evaluate_channel_math
from ui_controls import CollapsibleSection, WheelValueGuard


class TextFileImportWorker(QtCore.QThread):
    """Preview/load CSV and HDF5 measurements without blocking Qt."""
    def __init__(self, path, mapping=None, parent=None):
        super().__init__(parent)
        self.path, self.mapping = path, mapping
        self.result, self.error = None, None

    def run(self):
        try:
            if self.mapping is None:
                preview = (DataManager.preview_hdf5 if Path(self.path).suffix.lower() in {".h5", ".hdf5"}
                           else DataManager.preview_csv_or_txt)
                self.result = preview(self.path, cancelled=self.isInterruptionRequested)
            else:
                self.result = DataManager.load_file(self.path, **self.mapping, cancelled=self.isInterruptionRequested)
        except TextImportCancelled:
            pass
        except Exception as exc:
            self.error = str(exc)


class ScopeAcquireWorker(QtCore.QObject):
    finished = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    communication_failed = QtCore.Signal(str)

    def __init__(
        self,
        config: ScopeCaptureConfig,
        output_path: Path | None = None,
        extra_metadata: dict[str, str] | None = None,
        isolated: bool = True,
    ):
        super().__init__()
        self.config = config
        self.output_path = output_path
        self.extra_metadata = dict(extra_metadata or {})
        self.isolated = isolated
        self.cancelled = threading.Event()

    def cancel(self):
        self.cancelled.set()

    @QtCore.Slot()
    def run(self):
        try:
            if self.isolated:
                data = capture_isolated(self.config, self.output_path, self.extra_metadata, self.cancelled)
            else:
                sweep_metadata = apply_tec_sweep_setpoint(self.config, enable_output=self.config.auto_tec_output)
                data = OscilloscopeImporter.capture_channel(self.config)
                if self.extra_metadata:
                    data.metadata.update(self.extra_metadata)
                data.metadata.update(sweep_metadata)
                data.metadata.update(read_optional_temperatures(self.config))
                if self.output_path is not None:
                    if self.output_path.suffix.lower() in {".h5", ".hdf5"}:
                        DataManager.save_scope_hdf5(str(self.output_path), data)
                    else:
                        DataManager.save_scope_csv(str(self.output_path), data)
        except ScopeCommunicationError as exc:
            self.communication_failed.emit(str(exc))
            self.failed.emit(str(exc))
            return
        except Exception as exc:
            logging.getLogger("scope_recording").exception("Capture or file save failed")
            self.failed.emit(str(exc))
            return
        self.finished.emit(data)


class DemodulationWorker(QtCore.QObject):
    finished = QtCore.Signal(int, object)
    failed = QtCore.Signal(int, str)

    def __init__(self, request_id: int, data: SignalData, config: dict):
        super().__init__()
        self.request_id = request_id
        self.data = data
        self.config = config

    @QtCore.Slot()
    def run(self):
        try:
            payload = self._calculate_payload(self.data, self.config)
        except Exception as exc:
            self.failed.emit(self.request_id, str(exc))
            return
        self.finished.emit(self.request_id, payload)

    @staticmethod
    def _calculate_payload(data: SignalData, config: dict) -> dict | None:
        f0 = float(config["reference_frequency"])
        times, amplitude, phase_derivative, reconstructed = Analysis.lock_in_demod(
            data,
            reference_frequency=f0,
            lowpass_cutoff_hz=float(config["lowpass_cutoff_hz"]),
            lowpass_order=int(config["lowpass_order"]),
            use_iq=bool(config["use_iq"]),
        )
        if amplitude.size == 0:
            return None

        if bool(config["skip_transient"]) and amplitude.size > 1:
            fs = float(data.sampling_rate) if data.sampling_rate > 0 else 1.0
            cutoff = float(config["lowpass_cutoff_hz"])
            order = int(config["lowpass_order"])
            tau = 1.0 / (2.0 * np.pi * max(cutoff, 1e-9))
            skip_samples = int(np.ceil(5.0 * order * tau * fs))
            skip_samples = min(skip_samples, amplitude.size - 1)
            times = times[skip_samples:]
            amplitude = amplitude[skip_samples:]
            phase_derivative = phase_derivative[skip_samples:]
            reconstructed = reconstructed[skip_samples:]

        return {
            "mode": "lockin",
            "f0": f0,
            "times": times,
            "amplitude": amplitude,
            "phase_derivative": phase_derivative,
            "reconstructed": reconstructed,
            "show_reconstructed": bool(config["show_reconstructed"]),
            "show_phase_separately": bool(config["show_phase_separately"]),
        }


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, *, config_path=None):
        super().__init__()
        self.config_path = Path(config_path) if config_path is not None else default_config_path()
        self.setWindowTitle("Signal Visualization App")
        self.resize(1500, 900)

        self._selected_fft_frequency: float | None = None
        self.data: SignalData | None = None
        self._sweep_time_source = None
        self.selected_data: SignalData | None = None
        self._text_import_worker = None
        self._current_time_unit_scale = 1.0
        self._range_initialized = False
        self._fft_click_handler_installed = False
        self._debug_enabled = True
        self._scope_thread: QtCore.QThread | None = None
        self._scope_worker: ScopeAcquireWorker | None = None
        self._scope_capture_is_logging = False
        self._scope_logging_active = False
        self._scope_logging_started_monotonic = 0.0
        self._scope_logging_deadline_monotonic = 0.0
        self._scope_logging_capture_started_monotonic = 0.0
        self._scope_logging_capture_count = 0
        self._scope_logging_output_dir: Path | None = None
        self._scope_logging_extension = ".h5"
        self._scope_logging_session_id = ""
        self._scope_logging_config: ScopeCaptureConfig | None = None
        self._scope_logging_finish_message: str | None = None
        self._scope_logging_current_path: Path | None = None
        self._scope_logging_failures = 0
        self._scope_retry_delay = 0.0
        self._scope_failure_is_communication = False
        self._scope_log_handler = None
        self._tec_sweep_plan = None
        self._scope_tec_shutdown = None
        self._tec_shutdown_worker = None
        self._scope_log_timer = QtCore.QTimer(self)
        self._scope_log_timer.setSingleShot(True)
        self._demod_thread: QtCore.QThread | None = None
        self._demod_worker: DemodulationWorker | None = None
        self._demod_request_id = 0
        self._last_scope_data: SignalData | None = None
        self._demod_cache_payload: dict | None = None
        self.action_auto_demod: QtGui.QAction | None = None
        self._scope_controls_before_sweep: list[bool] | None = None

        self._build_ui()
        self._connect_signals()
        self._update_scope_logging_ui()
        self._update_demod_scale_toggle_ui()
        self._update_demod_mode_ui()
        self.refresh_all_views()
        self.tabs.setCurrentWidget(self.time_plot)
        self._update_sidebar_visibility()
        self._wheel_value_guard = WheelValueGuard(self)

    def _debug(self, message: str):
        if self._debug_enabled:
            print(f"[DEBUG] {message}")

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QHBoxLayout(central)

        self.controls = self._build_controls()
        self.tabs = QtWidgets.QTabWidget()
        logo_path = Path(__file__).resolve().parent / "Logo_png.png"
        logo = QtGui.QPixmap(str(logo_path))
        if not logo.isNull():
            icon = QtGui.QIcon(logo)
            self.setWindowIcon(icon)
            app = QtWidgets.QApplication.instance()
            if app is not None:
                app.setWindowIcon(icon)
            self.logo_label = QtWidgets.QLabel()
            self.logo_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.logo_label.setFixedSize(130, 60)
            self.logo_label.setStyleSheet("background: white; border-radius: 4px;")
            self.logo_label.setPixmap(logo.scaled(
                120, 52, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation))
            self.tabs.setCornerWidget(self.logo_label, QtCore.Qt.Corner.TopRightCorner)

        self.time_plot = PlotPanel("Time Domain")
        self.time_plot.layout().insertWidget(0, self.time_channels_group)
        self.time_plot.layout().insertWidget(1, self._time_math_section)
        self.time_plot.layout().setStretch(2, 1)
        self.freq_plot = PlotPanel("Frequency Domain")
        self.demo_plot = PlotPanel("Demodulation")
        self.sweep_widget = FrequencySweepWidget()
        self.rf_capture_widget = RfCaptureWidget()
        self.recording_widget = RecordingPlotWidget()
        self.tec_pid_widget = TecPidWidget()
        self.tec_sine_widget = TecSineWidget()
        self.tec207l_widget = Tec207LWidget()
        self.tec207l_widget.acquisition.window_owner = self
        self.tec207l_widget.acquisition.busy_changed.connect(self._sweep_acquisition_busy)
        self.playback_widget = CapturePlaybackWidget()
        self.mini_game_widget = MiniGameWidget()

        self.sidebar_stack = QtWidgets.QStackedWidget()
        self.sidebar_stack.addWidget(self.controls)
        self.sidebar_stack.addWidget(self.sweep_widget.control_panel)
        self.sidebar_stack.addWidget(self.rf_capture_widget.control_panel)
        self.sidebar_stack.addWidget(self.recording_widget.control_panel)
        self.sidebar_stack.addWidget(self.tec_pid_widget.control_panel)
        self.sidebar_stack.addWidget(self.tec_sine_widget.control_panel)
        self.sidebar_stack.addWidget(self.tec207l_widget.control_panel)
        self.sidebar_stack.addWidget(self.playback_widget.control_panel)
        self.sidebar_stack.addWidget(self.mini_game_widget.control_panel)
        self.sidebar_stack.setMinimumWidth(340)
        self.sidebar_stack.setMaximumWidth(340)
        self.sidebar_stack.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Fixed,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        main_layout.addWidget(self.sidebar_stack, 0)
        main_layout.addWidget(self.tabs, 1)

        self.tabs.addTab(self.time_plot, "Time")
        self.tabs.addTab(self.freq_plot, "Frequency")
        self.tabs.addTab(self.demo_plot, "Demodulation")
        self.tabs.addTab(self.sweep_widget, "Frequency Sweep")
        self.tabs.addTab(self.rf_capture_widget, "RF Capture")
        self.tabs.addTab(self.recording_widget, "Recordings")
        self.tabs.addTab(self.tec_sine_widget, "TEC Sine")
        self.tabs.addTab(self.tec_pid_widget, "TEC PID")
        self.tabs.addTab(self.tec207l_widget, "TEC207L")
        self.tabs.addTab(self.playback_widget, "Capture Playback")
        self.tabs.addTab(self.mini_game_widget, " ")

        self.statusBar().showMessage("Ready")
        self._build_menu()

        self.setStyleSheet("""
            QPushButton {
                background-color: #d9d9d9;
                border: 1px solid #a6a6a6;
                border-radius: 5px;
                padding: 3px 8px;
                min-height: 22px;
            }
            QPushButton:hover {
                background-color: #e6e6e6;
            }
            QPushButton:pressed {
                background-color: #bfbfbf;
            }
            QGroupBox {
                font-weight: bold;
                border: 1px solid #cccccc;
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 8px;
            }
        """)

    def _build_controls(self):
        content = QtWidgets.QWidget()
        content.setMinimumWidth(0)
        content.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        layout = QtWidgets.QVBoxLayout(content)

        def _button_grid(*buttons: QtWidgets.QPushButton) -> QtWidgets.QWidget:
            # A single column keeps labels readable in the compact sidebar.
            container = QtWidgets.QWidget()
            grid = QtWidgets.QGridLayout(container)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(6)
            grid.setVerticalSpacing(4)
            for idx, btn in enumerate(buttons):
                row = idx
                col = 0
                btn.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
                grid.addWidget(btn, row, col)
            return container

        self.group_data = QtWidgets.QGroupBox("Data")
        form_data = QtWidgets.QFormLayout(self.group_data)
        self.path_edit = QtWidgets.QLineEdit()
        self.path_edit.setReadOnly(True)
        self.btn_browse = QtWidgets.QPushButton("Select File...")
        self.btn_load = QtWidgets.QPushButton("Load Selected File")
        self.btn_demo = QtWidgets.QPushButton("Load Demo Signal")
        self.btn_save_loaded = QtWidgets.QPushButton("Save Last Loaded Data")
        self.btn_save_loaded.setEnabled(False)
        self.combo_scope_resource = QtWidgets.QComboBox()
        self.btn_scope_refresh = QtWidgets.QPushButton("Refresh VISA Resources")
        self.combo_scope_channel = QtWidgets.QComboBox()
        self.combo_scope_channel.addItems(["CH1", "CH2", "CH3", "CH4"])
        self.scope_channels_group = QtWidgets.QGroupBox("Capture channels")
        channel_layout = QtWidgets.QHBoxLayout(self.scope_channels_group)
        self.scope_channel_checks = {}
        for channel in ("CH1", "CH2", "CH3", "CH4"):
            check = QtWidgets.QCheckBox(channel)
            check.setChecked(channel == "CH1")
            channel_layout.addWidget(check)
            self.scope_channel_checks[channel] = check
        self.combo_scope_channel.currentTextChanged.connect(self._update_capture_channels)
        self._update_capture_channels()
        self.spin_scope_points = QtWidgets.QSpinBox()
        self.spin_scope_points.setRange(100, 10000000)
        self.spin_scope_points.setValue(10000000)
        self.spin_scope_points.setToolTip(
            "Maximum samples to transfer. Matching the scope window requires enough points "
            "for that entire window; it is never silently truncated or resampled. "
            "This does not change the scope sample rate, timebase or record length."
        )
        self.check_scope_display_window = QtWidgets.QCheckBox("Capture displayed scope window")
        self.check_scope_display_window.setChecked(True)
        self.check_scope_display_window.setToolTip(
            "Capture the time interval displayed on the oscilloscope, including an active zoom window. "
            "Uses the original samples and sample interval. Uncheck to transfer the acquisition record "
            "from its beginning, up to Sample Points."
        )
        self.spin_scope_timeout_ms = QtWidgets.QSpinBox()
        self.spin_scope_timeout_ms.setRange(1000, 120000)
        self.spin_scope_timeout_ms.setValue(5000)
        self.spin_scope_timeout_ms.setSuffix(" ms")
        self.btn_scope_acquire = QtWidgets.QPushButton("Acquire Oscilloscope")
        self.btn_scope_save = QtWidgets.QPushButton("Save Last Scope Capture")
        self.btn_scope_save.setEnabled(False)

        self.group_scope_logging = QtWidgets.QGroupBox("Enable logging")
        self.group_scope_logging.setCheckable(True)
        self.group_scope_logging.setChecked(False)
        scope_log_form = QtWidgets.QFormLayout(self.group_scope_logging)
        self.spin_scope_log_interval_s = QtWidgets.QDoubleSpinBox()
        self.spin_scope_log_interval_s.setRange(0.0, 86400.0)
        self.spin_scope_log_interval_s.setDecimals(3)
        self.spin_scope_log_interval_s.setSingleStep(0.5)
        self.spin_scope_log_interval_s.setValue(1.0)
        self.spin_scope_log_interval_s.setSuffix(" s")
        self.spin_scope_log_interval_s.setToolTip(
            "Minimum interval between acquisition start times. If capture and save "
            "take longer, the next acquisition starts as soon as they finish."
        )
        self.spin_scope_log_max_minutes = QtWidgets.QDoubleSpinBox()
        self.spin_scope_log_max_minutes.setRange(0.01, 10080.0)
        self.spin_scope_log_max_minutes.setDecimals(2)
        self.spin_scope_log_max_minutes.setSingleStep(1.0)
        self.spin_scope_log_max_minutes.setValue(10.0)
        self.spin_scope_log_max_minutes.setSuffix(" min")
        self.spin_scope_log_max_minutes.setToolTip(
            "No new acquisition is started after this total logging time has elapsed."
        )
        self.combo_scope_log_format = QtWidgets.QComboBox()
        self.combo_scope_log_format.addItem("HDF5 (.h5)", ".h5")
        self.combo_scope_log_format.addItem("CSV (.csv)", ".csv")
        self.edit_scope_log_folder = QtWidgets.QLineEdit()
        self.edit_scope_log_folder.setReadOnly(True)
        self.edit_scope_log_folder.setPlaceholderText("Select an output folder")
        self.btn_scope_log_folder = QtWidgets.QPushButton("Browse...")
        scope_log_folder = QtWidgets.QWidget()
        scope_log_folder_layout = QtWidgets.QHBoxLayout(scope_log_folder)
        scope_log_folder_layout.setContentsMargins(0, 0, 0, 0)
        scope_log_folder_layout.setSpacing(6)
        scope_log_folder_layout.addWidget(self.edit_scope_log_folder, 1)
        scope_log_folder_layout.addWidget(self.btn_scope_log_folder, 0)
        self.lbl_scope_logging_status = QtWidgets.QLabel("Logging is off.")
        self.lbl_scope_logging_status.setWordWrap(True)
        self.check_scope_log_update_plots = QtWidgets.QCheckBox("Update plots during recording")
        self.check_scope_log_update_plots.setToolTip(
            "Off by default to avoid full-resolution FFT and filtering blocking the GUI. "
            "All recordings are still saved at full resolution.")
        scope_log_form.addRow(self.check_scope_log_update_plots)
        scope_log_form.addRow("Interval", self.spin_scope_log_interval_s)
        scope_log_form.addRow("Maximum Time", self.spin_scope_log_max_minutes)
        scope_log_form.addRow("File Format", self.combo_scope_log_format)
        scope_log_form.addRow("Folder", scope_log_folder)
        self.check_scope_reference = QtWidgets.QCheckBox("Record reference channel")
        self.combo_scope_reference = QtWidgets.QComboBox()
        self.combo_scope_reference.addItems(["CH1", "CH2", "CH3", "CH4"])
        self.combo_scope_reference.setCurrentText("CH2")
        self.combo_scope_reference.setEnabled(False)
        self.check_scope_reference.toggled.connect(self.combo_scope_reference.setEnabled)
        scope_log_form.addRow(self.check_scope_reference)
        scope_log_form.addRow("Reference channel", self.combo_scope_reference)
        self.check_itc_temperature = QtWidgets.QCheckBox("Read ITC4005 TEC temperature")
        self.combo_itc_resource = QtWidgets.QComboBox()
        self.combo_itc_resource.setEditable(True)
        self.combo_itc_resource.setEnabled(False)
        self.combo_itc_resource.lineEdit().setPlaceholderText("USB VISA resource")
        self.check_itc_temperature.toggled.connect(self._update_tec_sweep_ui)
        scope_log_form.addRow(self.check_itc_temperature)
        scope_log_form.addRow("ITC4005 VISA", self.combo_itc_resource)
        self.group_tec_sweep = QtWidgets.QGroupBox("Enable TEC sweep")
        self.group_tec_sweep.setCheckable(True)
        self.group_tec_sweep.setChecked(False)
        tec_form = QtWidgets.QFormLayout(self.group_tec_sweep)
        self.spin_tec_sweep_min = QtWidgets.QDoubleSpinBox()
        self.spin_tec_sweep_max = QtWidgets.QDoubleSpinBox()
        for spin in (self.spin_tec_sweep_min, self.spin_tec_sweep_max):
            spin.setRange(-273.15, 1000)
            spin.setDecimals(3)
            spin.setSuffix(" °C")
        self.spin_tec_sweep_min.setValue(20)
        self.spin_tec_sweep_max.setValue(30)
        self.spin_tec_sweep_increment = QtWidgets.QDoubleSpinBox()
        self.spin_tec_sweep_increment.setRange(0.001, 1000)
        self.spin_tec_sweep_increment.setDecimals(3)
        self.spin_tec_sweep_increment.setValue(1)
        self.spin_tec_sweep_increment.setSuffix(" °C")
        self.spin_tec_sweep_minutes = QtWidgets.QDoubleSpinBox()
        self.spin_tec_sweep_minutes.setRange(0.001, 10080)
        self.spin_tec_sweep_minutes.setDecimals(3)
        self.spin_tec_sweep_minutes.setValue(60)
        self.spin_tec_sweep_minutes.setSuffix(" min")
        self.spin_tec_sweep_repeats = QtWidgets.QSpinBox()
        self.spin_tec_sweep_repeats.setRange(1, 100000)
        self.spin_tec_sweep_repeats.setValue(1)
        self.spin_tec_sweep_repeats.setToolTip("Number of complete minimum-to-maximum sweeps, including a full dwell at each maximum.")
        tec_form.addRow("Minimum", self.spin_tec_sweep_min)
        tec_form.addRow("Maximum", self.spin_tec_sweep_max)
        tec_form.addRow("Increment", self.spin_tec_sweep_increment)
        tec_form.addRow("Time per step", self.spin_tec_sweep_minutes)
        tec_form.addRow("Repeat count (N)", self.spin_tec_sweep_repeats)
        self.check_auto_tec_output = QtWidgets.QCheckBox("TEC output ON at start / OFF after run")
        self.check_auto_tec_output.setChecked(True)
        self.lbl_tec_sweep_summary = QtWidgets.QLabel()
        self.lbl_tec_sweep_summary.setWordWrap(True)
        tec_form.addRow(self.lbl_tec_sweep_summary)
        self._tec_sweep_section = CollapsibleSection("TEC temperature sweep", self.group_tec_sweep)
        scope_log_form.addRow(self._tec_sweep_section)
        scope_log_form.addRow(self.check_auto_tec_output)
        self.group_tec_sweep.toggled.connect(self._update_tec_sweep_ui)
        for spin in (self.spin_tec_sweep_min, self.spin_tec_sweep_max,
                     self.spin_tec_sweep_increment, self.spin_tec_sweep_minutes, self.spin_tec_sweep_repeats):
            spin.valueChanged.connect(self._update_tec_sweep_ui)
        self._update_tec_sweep_ui()
        self.check_ambient_temperature = QtWidgets.QCheckBox("Read T4200 ambient temperature")
        self.edit_t4200_port = QtWidgets.QLineEdit()
        self.edit_t4200_port.setPlaceholderText("e.g. COM4")
        self.combo_t4200_channel = QtWidgets.QComboBox()
        self.combo_t4200_channel.addItems(["A (1)", "B (2)"])
        self.spin_t4200_float_offset = QtWidgets.QSpinBox()
        self.spin_t4200_float_offset.setRange(0, 5)
        self.spin_t4200_float_offset.setValue(1)
        self.spin_t4200_float_offset.setToolTip(
            "Position of the 4-byte little-endian float in the response. "
            "Default 1 reads the observed five-byte response: one prefix byte and four float bytes. "
            "The raw response is saved as ambient_response_hex.")
        for widget in (self.edit_t4200_port, self.combo_t4200_channel, self.spin_t4200_float_offset):
            widget.setEnabled(False)
            self.check_ambient_temperature.toggled.connect(widget.setEnabled)
        scope_log_form.addRow(self.check_ambient_temperature)
        scope_log_form.addRow("T4200 serial port", self.edit_t4200_port)
        scope_log_form.addRow("T4200 channel", self.combo_t4200_channel)
        scope_log_form.addRow("T4200 float offset", self.spin_t4200_float_offset)
        self.lbl_recording_temperatures = QtWidgets.QLabel("")
        self.lbl_recording_temperatures.setWordWrap(True)
        scope_log_form.addRow(self.lbl_recording_temperatures)
        scope_log_form.addRow(self.lbl_scope_logging_status)

        self.combo_time_column = QtWidgets.QComboBox()
        self.combo_amplitude_column = QtWidgets.QComboBox()
        advanced_capture = QtWidgets.QGroupBox()
        advanced_capture_form = QtWidgets.QFormLayout(advanced_capture)
        advanced_capture_form.addRow(self.check_scope_display_window)
        advanced_capture_form.addRow("Sample Points", self.spin_scope_points)
        advanced_capture_form.addRow("Timeout", self.spin_scope_timeout_ms)
        self._capture_options_section = CollapsibleSection("Advanced capture settings", advanced_capture)
        file_options = QtWidgets.QGroupBox()
        file_options_form = QtWidgets.QFormLayout(file_options)
        file_options_form.addRow(_button_grid(self.btn_demo, self.btn_save_loaded))
        file_options_form.addRow("Time Column", self.combo_time_column)
        file_options_form.addRow("Amplitude Column", self.combo_amplitude_column)
        self._file_options_section = CollapsibleSection("File / data options", file_options)
        self._logging_section = CollapsibleSection("Logging Mode", self.group_scope_logging)
        form_data.addRow(self.path_edit)
        form_data.addRow(_button_grid(self.btn_browse, self.btn_load))
        form_data.addRow(QtWidgets.QLabel("Oscilloscope Input"))
        form_data.addRow("Resource", self.combo_scope_resource)
        form_data.addRow("Channel (optical)", self.combo_scope_channel)
        form_data.addRow(self.scope_channels_group)
        form_data.addRow(self._capture_options_section)
        form_data.addRow(self._logging_section)
        form_data.addRow(_button_grid(self.btn_scope_refresh, self.btn_scope_acquire, self.btn_scope_save))
        form_data.addRow(self._file_options_section)

        group_range = QtWidgets.QGroupBox("Time Range")
        form_range = QtWidgets.QFormLayout(group_range)
        self.spin_start = QtWidgets.QDoubleSpinBox()
        self.spin_end = QtWidgets.QDoubleSpinBox()
        for s in (self.spin_start, self.spin_end):
            s.setDecimals(12)
            s.setRange(-1e12, 1e12)
            s.setSingleStep(0.1)

        self.combo_time_unit = QtWidgets.QComboBox()
        self.combo_time_unit.addItems(["s", "ms", "us"])
        self.combo_time_unit.setCurrentText("s")

        self.btn_apply_range = QtWidgets.QPushButton("Apply Range")
        self.check_time_auto_range = QtWidgets.QCheckBox("Use full capture range")
        self.check_time_auto_range.setChecked(True)
        self.check_time_auto_range.setToolTip(
            "Follow the full time range of each new capture. Editing Start or End "
            "switches this off and preserves your range for subsequent captures."
        )
        form_range.addRow(self.check_time_auto_range)
        form_range.addRow("Start", self.spin_start)
        form_range.addRow("End", self.spin_end)
        form_range.addRow("Unit", self.combo_time_unit)
        form_range.addRow(self.btn_apply_range)

        self.group_time = QtWidgets.QGroupBox("Time Domain Settings")
        form_time = QtWidgets.QFormLayout(self.group_time)
        self.time_lowpass_input = FrequencyInput(0.0, "Hz", minimum=0.0)
        self.spin_time_lowpass_cutoff = self.time_lowpass_input.value_spin
        self.combo_time_lowpass_unit = self.time_lowpass_input.unit_combo
        self.spin_time_lowpass_cutoff.setSpecialValueText("Off")
        self.time_lowpass_input.setToolTip(
            "Zero disables the time-domain display filter. FFT and demodulation continue to use raw data."
        )
        form_time.addRow("Low-pass Cutoff", self.time_lowpass_input)
        self.time_channels_group = QtWidgets.QGroupBox("Display captured channels")
        self.time_channels_group.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        time_channel_outer = QtWidgets.QVBoxLayout(self.time_channels_group)
        time_channel_outer.setContentsMargins(6, 2, 6, 2)
        self._time_channel_scroll = QtWidgets.QScrollArea()
        self._time_channel_scroll.setWidgetResizable(True)
        self._time_channel_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self._time_channel_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._time_channel_scroll.setFixedHeight(45)
        self._time_channel_row = QtWidgets.QWidget()
        self._time_channel_layout = QtWidgets.QHBoxLayout(self._time_channel_row)
        self._time_channel_layout.setContentsMargins(0, 0, 0, 0)
        self._time_channel_scroll.setWidget(self._time_channel_row)
        time_channel_outer.addWidget(self._time_channel_scroll)
        self._time_channel_layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)
        self.time_channel_checks = {}
        for channel, color in zip(("CH1", "CH2", "CH3", "CH4"),
                                  ("#2563eb", "#dc2626", "#15803d", "#9333ea")):
            check = QtWidgets.QCheckBox(channel)
            check.setChecked(True)
            check.setStyleSheet(f"color: {color};")
            check.toggled.connect(self._update_time_plot)
            self.time_channel_checks[channel] = check
            self._time_channel_layout.addWidget(check)
        self.time_channels_group.hide()

        self.time_math_group = QtWidgets.QGroupBox("Enable channel math")
        self.time_math_group.setCheckable(True)
        self.time_math_group.setChecked(False)
        self.time_math_group.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        math_layout = QtWidgets.QVBoxLayout(self.time_math_group)
        math_layout.setContentsMargins(6, 2, 6, 4)
        math_row = QtWidgets.QHBoxLayout()
        self.time_math_expression = QtWidgets.QLineEdit()
        self.time_math_expression.setMaxLength(4096)
        self.time_math_expression.setPlaceholderText("CH1 + CH2 / CH3   ;   CH1 / max(CH1)")
        self.time_math_expression.setToolTip(
            "Use +, -, *, /, **, parentheses, min(expression) and max(expression). "
            "Normalize with S1/max(S1) or (S1-min(S1))/(max(S1)-min(S1)). "
            "Min/max use finite samples in the selected common time range, after filtering and alignment; "
            "zooming does not change them. Division/multiplication come before addition/subtraction. "
            "Separate multiple expressions with semicolons (up to 8). "
            "Calculations use the displayed low-pass filter and selected time range. "
            "Channels with different timestamps are interpolated within their common time range."
        )
        self.btn_apply_time_math = QtWidgets.QPushButton("Apply")
        math_row.addWidget(self.time_math_expression, 1)
        math_row.addWidget(self.btn_apply_time_math)
        math_layout.addLayout(math_row)
        self._time_math_channels = QtWidgets.QLabel("Load data to see available channel names.")
        self._time_math_channels.setWordWrap(True)
        self._time_math_channels.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._time_math_channels.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        math_layout.addWidget(self._time_math_channels)
        self._time_math_status = QtWidgets.QLabel()
        self._time_math_status.setWordWrap(True)
        self._time_math_status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._time_math_status.hide()
        math_layout.addWidget(self._time_math_status)
        self.time_math_group.toggled.connect(self._update_time_plot)
        self.time_math_expression.returnPressed.connect(self._update_time_plot)
        self.btn_apply_time_math.clicked.connect(self._update_time_plot)
        self._time_math_section = CollapsibleSection("Channel math", self.time_math_group)

        self.group_fft = QtWidgets.QGroupBox("FFT Settings")
        form_fft = QtWidgets.QFormLayout(self.group_fft)
        self.combo_fft_window = QtWidgets.QComboBox()
        self.combo_fft_window.addItems(["hann", "hamming", "blackman", "rectangular"])
        self.check_fft_remove_mean = QtWidgets.QCheckBox("Remove Mean")
        self.check_fft_remove_mean.setChecked(True)
        self.btn_update_fft = QtWidgets.QPushButton("Update FFT")
        form_fft.addRow("Window", self.combo_fft_window)
        form_fft.addRow(self.check_fft_remove_mean)
        form_fft.addRow(self.btn_update_fft)

        self.group_demod = QtWidgets.QGroupBox("Lock-in Demodulation")
        form_demod = QtWidgets.QFormLayout(self.group_demod)

        self.demod_frequency_input = FrequencyInput(0.0, "Hz", minimum=-1e12)
        self.spin_demod_frequency = self.demod_frequency_input.value_spin
        self.combo_demod_frequency_unit = self.demod_frequency_input.unit_combo

        self.combo_demod_voltage_unit = QtWidgets.QComboBox()
        self.combo_demod_voltage_unit.addItems(["V", "mV"])
        self.combo_demod_voltage_unit.setCurrentText("V")
        self.combo_demod_voltage_unit.setToolTip(
            "Unit already used by the input amplitude samples. Raw lock-in output preserves this unit."
        )

        self.spin_demod_target_max_amplitude = QtWidgets.QDoubleSpinBox()
        self.spin_demod_target_max_amplitude.setRange(1e-12, 1e12)
        self.spin_demod_target_max_amplitude.setDecimals(6)
        self.spin_demod_target_max_amplitude.setSingleStep(0.1)
        self.spin_demod_target_max_amplitude.setValue(1.0)
        self.spin_demod_target_max_amplitude.setToolTip("Target peak amplitude for demodulated magnitude")

        self.btn_demod_scale_toggle = QtWidgets.QPushButton("Raw Output")
        self.btn_demod_scale_toggle.setCheckable(True)
        self.btn_demod_scale_toggle.setChecked(False)
        self.btn_demod_scale_toggle.setToolTip("Toggle between scaled demodulation output and raw output")

        self.btn_use_fft_frequency = QtWidgets.QPushButton("Use FFT Frequency")
        self.btn_update_demod = QtWidgets.QPushButton("Run Demodulation")
        self.lbl_selected_freq = QtWidgets.QLabel("No frequency selected")

        self.group_lockin = QtWidgets.QGroupBox("Lock-in Settings")
        form_lockin = QtWidgets.QFormLayout(self.group_lockin)
        self.lockin_lowpass_input = FrequencyInput(1.0, "kHz", minimum=1e-9)
        self.spin_lockin_lowpass_cutoff = self.lockin_lowpass_input.value_spin
        self.combo_lockin_lowpass_unit = self.lockin_lowpass_input.unit_combo
        self.spin_lockin_lowpass_order = QtWidgets.QSpinBox()
        self.spin_lockin_lowpass_order.setRange(1, 10)
        self.spin_lockin_lowpass_order.setValue(2)
        self.check_lockin_use_iq = QtWidgets.QCheckBox("Use I/Q Magnitude")
        self.check_lockin_use_iq.setChecked(True)
        self.check_lockin_reconstruct_phase = QtWidgets.QCheckBox("Phase Reconstruction")
        self.check_lockin_reconstruct_phase.setChecked(False)
        self.check_lockin_show_phase_separately = QtWidgets.QCheckBox("Separate Mag / Phase")
        self.check_lockin_show_phase_separately.setChecked(False)
        self.check_lockin_skip_transient = QtWidgets.QCheckBox("Skip Transient")
        self.check_lockin_skip_transient.setChecked(True)
        form_lockin.addRow("Lowpass Cutoff", self.lockin_lowpass_input)
        form_lockin.addRow("Lowpass Order", self.spin_lockin_lowpass_order)
        form_lockin.addRow(self.check_lockin_use_iq)
        form_lockin.addRow(self.check_lockin_reconstruct_phase)
        form_lockin.addRow(self.check_lockin_show_phase_separately)
        form_lockin.addRow(self.check_lockin_skip_transient)

        form_demod.addRow("Frequency", self.demod_frequency_input)
        form_demod.addRow("Raw Data Unit", self.combo_demod_voltage_unit)
        form_demod.addRow("Max Amplitude", self.spin_demod_target_max_amplitude)
        form_demod.addRow("Mode", self.btn_demod_scale_toggle)
        form_demod.addRow(_button_grid(self.btn_use_fft_frequency, self.btn_update_demod))
        form_demod.addRow(self.group_lockin)
        form_demod.addRow(self.lbl_selected_freq)
        self.lbl_selected_freq.setWordWrap(True)

        self.group_lockin.setVisible(True)

        self.group_info = QtWidgets.QGroupBox("Source / Metadata")
        info_layout = QtWidgets.QVBoxLayout(self.group_info)
        self.lbl_info = QtWidgets.QLabel("No data loaded.")
        self.lbl_info.setWordWrap(True)
        info_layout.addWidget(self.lbl_info)
        self._time_settings_section = CollapsibleSection("Time Domain Settings", self.group_time)
        self._metadata_section = CollapsibleSection("Source / Metadata", self.group_info)

        layout.addWidget(self.group_data)
        layout.addWidget(group_range)
        layout.addWidget(self._time_settings_section)
        layout.addWidget(self.group_fft)
        layout.addWidget(self.group_demod)
        layout.addWidget(self._metadata_section)
        layout.addStretch(1)

        sidebar_forms = (
            form_data,
            advanced_capture_form,
            file_options_form,
            scope_log_form,
            form_range,
            form_time,
            form_fft,
            form_demod,
            form_lockin,
        )
        for form in sidebar_forms:
            form.setRowWrapPolicy(
                QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows
            )
            form.setFieldGrowthPolicy(
                QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
            )
            form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)

        for group in content.findChildren(QtWidgets.QGroupBox):
            group.setMinimumWidth(0)
            group.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Ignored,
                QtWidgets.QSizePolicy.Policy.Preferred,
            )
        for editor in content.findChildren(QtWidgets.QWidget):
            if isinstance(editor.parentWidget(), FrequencyInput) and isinstance(
                editor, QtWidgets.QComboBox
            ):
                continue
            if isinstance(
                editor,
                (
                    QtWidgets.QAbstractSpinBox,
                    QtWidgets.QComboBox,
                    QtWidgets.QLineEdit,
                    QtWidgets.QPushButton,
                ),
            ):
                editor.setMinimumWidth(0)
                editor.setSizePolicy(
                    QtWidgets.QSizePolicy.Policy.Ignored,
                    QtWidgets.QSizePolicy.Policy.Fixed,
                )

        # A scrollable sidebar keeps changing tab contents from increasing the
        # main-window minimum height and clipping plots in maximized/fullscreen mode.
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setMinimumWidth(340)
        scroll.setMaximumWidth(340)
        scroll.setMinimumHeight(0)
        scroll.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Expanding)
        return scroll

    def _build_menu(self):
        file_menu = self.menuBar().addMenu("&File")

        action_open = QtGui.QAction("Open...", self)
        action_open.triggered.connect(self.browse_file)
        file_menu.addAction(action_open)

        action_export_data = QtGui.QAction("Export Data...", self)
        action_export_data.triggered.connect(self.export_data)
        file_menu.addAction(action_export_data)

        action_export_graph = QtGui.QAction("Export Graph...", self)
        action_export_graph.triggered.connect(self.export_graph)
        file_menu.addAction(action_export_graph)

        file_menu.addSeparator()

        load_last = file_menu.addAction("Load last configuration")
        load_last.triggered.connect(lambda: self._load_gui_configuration(self.config_path))
        load_config = file_menu.addAction("Load configuration…")
        load_config.triggered.connect(self._choose_gui_configuration)
        save_config = file_menu.addAction("Save configuration as…")
        save_config.triggered.connect(self._save_gui_configuration_as)
        save_config.setToolTip(f"Settings also save automatically on close to {self.config_path}")
        file_menu.addSeparator()

        action_exit = QtGui.QAction("Exit", self)
        action_exit.triggered.connect(self.close)
        file_menu.addAction(action_exit)

        processing_menu = self.menuBar().addMenu("&Processing")
        self.action_auto_demod = QtGui.QAction("Auto Run Lock-in Demodulation", self)
        self.action_auto_demod.setCheckable(True)
        self.action_auto_demod.setChecked(False)
        self.action_auto_demod.setToolTip("Run lock-in demodulation automatically after data or range changes.")
        self.action_auto_demod.toggled.connect(self._on_auto_demod_toggled)
        processing_menu.addAction(self.action_auto_demod)

    def _configuration_busy(self):
        return (self._text_import_worker is not None or self._scope_logging_active or self._scope_thread is not None or self._tec_shutdown_worker is not None
                or self.sweep_widget.is_busy or self.rf_capture_widget.is_busy or self.tec_pid_widget.worker is not None
                or self.tec_sine_widget.worker is not None or self.tec_sine_widget.recording_worker is not None
                or self.tec_sine_widget._shutdown_worker is not None or self.tec_sine_widget.meter_worker is not None
                or self.tec_sine_widget._temperature_worker is not None
                or self.tec207l_widget.configuration_busy()
                or self.playback_widget.is_busy or self.playback_widget.is_playing
                or self.recording_widget._thread is not None or self._demod_thread is not None)

    def _choose_gui_configuration(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load GUI configuration", str(self.config_path.parent),
                                                      "JSON configuration (*.json)")
        if path:
            self._load_gui_configuration(Path(path))

    def _load_gui_configuration(self, path):
        if self._configuration_busy():
            self.statusBar().showMessage("Stop active acquisition, meter readings and analysis before loading settings.", 8000)
            return False
        try:
            count = load_configuration(self, path)
            for section in self.findChildren(CollapsibleSection):
                section._update_title()
            self._update_tec_sweep_ui()
            self._update_scope_logging_ui()
            self.combo_scope_reference.setEnabled(self.check_scope_reference.isChecked())
            self._update_capture_channels()
            for control in (self.edit_t4200_port, self.combo_t4200_channel, self.spin_t4200_float_offset):
                control.setEnabled(self.check_ambient_temperature.isChecked())
            scope_available = (OscilloscopeImporter.pyvisa_available() and bool(self.combo_scope_resource.currentText())
                               and self.combo_scope_resource.currentText() not in {"No VISA resource", "pyvisa not installed"})
            self.combo_scope_resource.setEnabled(scope_available)
            self.btn_scope_acquire.setEnabled(scope_available)
            self._current_time_unit_scale = self._time_unit_scale()
            self._update_demod_scale_toggle_ui()
            self._update_demod_mode_ui()
            sweep = self.sweep_widget
            sweep._update_mode_controls()
            sweep._update_rectangular_ramp_preview()
            sweep._update_serrodyne_dither_preview()
            sweep._update_waveform_controls()
            sine = self.tec_sine_widget
            sine._update_preview()
            self.tec_pid_widget._update_timing()
            self.tec_pid_widget.set_external_hardware_busy(False)
            recordings = self.recording_widget
            recordings.optical_frequency_2.setEnabled(recordings.evaluate_second_frequency.isChecked())
            recordings.thd_harmonics.setEnabled(recordings.show_thd.isChecked())
            recordings._refresh_normalization()
            self.playback_widget._metadata_visibility()
            self.rf_capture_widget._update_controls()
            self.tec207l_widget.refresh_configuration()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Configuration", f"Could not load configuration: {exc}")
            return False
        self.statusBar().showMessage(f"Loaded {count} settings from {path}. Hardware remains idle.", 10000)
        return True

    def _save_gui_configuration_as(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save GUI configuration", str(self.config_path),
                                                      "JSON configuration (*.json)")
        if path:
            try:
                save_configuration(self, Path(path))
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, "Configuration", f"Could not save configuration: {exc}")
                return
            self.statusBar().showMessage(f"Configuration saved to {path}", 8000)

    def _connect_signals(self):
        self.btn_browse.clicked.connect(self.browse_file)
        self.btn_load.clicked.connect(self.load_selected_file)
        self.btn_demo.clicked.connect(self._load_demo_data)
        self.btn_save_loaded.clicked.connect(self._save_loaded_data)
        self.btn_scope_refresh.clicked.connect(self._refresh_scope_resources)
        self.btn_scope_acquire.clicked.connect(self._acquire_scope_data)
        self.btn_scope_save.clicked.connect(self._save_scope_capture)
        self.btn_scope_log_folder.clicked.connect(self._select_scope_logging_folder)
        self.group_scope_logging.toggled.connect(self._update_scope_logging_ui)
        self._scope_log_timer.timeout.connect(self._start_next_scope_log_capture)
        self.btn_apply_range.clicked.connect(self.refresh_all_views)
        self.spin_start.valueChanged.connect(self._on_time_range_edited)
        self.spin_end.valueChanged.connect(self._on_time_range_edited)
        self.check_time_auto_range.toggled.connect(self._on_time_auto_range_changed)
        self.spin_time_lowpass_cutoff.valueChanged.connect(self._on_time_lowpass_changed)
        self.combo_time_lowpass_unit.currentTextChanged.connect(self._on_time_lowpass_changed)

        self.btn_update_fft.clicked.connect(self._update_frequency_plot)
        self.btn_use_fft_frequency.clicked.connect(self._use_selected_fft_frequency)
        self.btn_update_demod.clicked.connect(self._update_demodulation_plot)
        self.btn_demod_scale_toggle.toggled.connect(self._on_demod_scale_toggled)
        self.combo_demod_voltage_unit.currentIndexChanged.connect(self._on_demod_voltage_unit_changed)
        self.spin_demod_frequency.valueChanged.connect(self._on_demod_settings_changed)
        self.combo_demod_frequency_unit.currentTextChanged.connect(self._on_demod_settings_changed)
        self.spin_demod_target_max_amplitude.valueChanged.connect(self._on_demod_target_max_changed)
        self.check_lockin_reconstruct_phase.stateChanged.connect(self._on_lockin_reconstruct_mode_changed)
        self.check_lockin_show_phase_separately.stateChanged.connect(self._on_lockin_reconstruct_mode_changed)
        self.spin_lockin_lowpass_cutoff.valueChanged.connect(self._on_demod_settings_changed)
        self.combo_lockin_lowpass_unit.currentTextChanged.connect(self._on_demod_settings_changed)
        self.spin_lockin_lowpass_order.valueChanged.connect(self._on_demod_settings_changed)
        self.check_lockin_use_iq.stateChanged.connect(self._on_demod_settings_changed)
        self.check_lockin_skip_transient.stateChanged.connect(self._on_demod_settings_changed)

        self.combo_time_column.currentIndexChanged.connect(self.refresh_all_views)
        self.combo_amplitude_column.currentIndexChanged.connect(self.refresh_all_views)
        self.combo_time_unit.currentIndexChanged.connect(self._on_time_unit_changed)

        self.sweep_widget.frequency_selected.connect(self._on_sweep_frequency_selected)
        self.sweep_widget.status_message.connect(self.statusBar().showMessage)
        self.sweep_widget.hardware_busy_changed.connect(self._on_sweep_hardware_busy_changed)
        self.recording_widget.open_in_time_requested.connect(self._open_recording_in_time)
        self.rf_capture_widget.hardware_busy_changed.connect(self._on_pid_hardware_busy_changed)
        self.rf_capture_widget.use_time_inputs.connect(self._copy_rf_time_inputs)
        self.tec_pid_widget.hardware_busy_changed.connect(self._on_pid_hardware_busy_changed)
        self.tec_pid_widget.use_time_inputs.connect(self._copy_pid_time_inputs)
        self.tec_sine_widget.hardware_busy_changed.connect(self._on_pid_hardware_busy_changed)
        self.tec_sine_widget.use_time_input.connect(self._copy_sine_time_input)
        self.combo_scope_resource.textActivated.connect(self.sweep_widget.set_scope_resource)

        self.tabs.currentChanged.connect(self._on_tab_changed)

    def _on_tab_changed(self, _: int):
        if self.isMaximized() or self.isFullScreen():
            self._update_sidebar_visibility()
            return

        # Keep the main window geometry stable even if tab contents have different size hints.
        old_geometry = self.geometry()
        self._update_sidebar_visibility()

        def _restore_geometry():
            if not self.isMaximized() and not self.isFullScreen():
                self.setGeometry(old_geometry)

        QtCore.QTimer.singleShot(0, _restore_geometry)

    def _set_scope_controls_enabled(self, enabled: bool):
        for control in self._scope_controls():
            control.setEnabled(enabled)
        self._update_scope_logging_ui()

    def _scope_controls(self) -> list[QtWidgets.QWidget]:
        return [
            self.combo_scope_resource,
            self.btn_scope_refresh,
            self.combo_scope_channel,
            self.scope_channels_group,
            self.spin_scope_points,
            self.check_scope_display_window,
            self.spin_scope_timeout_ms,
            self.group_scope_logging,
            self.btn_scope_acquire,
        ]

    @QtCore.Slot()
    def _select_scope_logging_folder(self) -> bool:
        start_folder = self.edit_scope_log_folder.text().strip()
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select oscilloscope logging folder",
            start_folder,
        )
        if not folder:
            return False
        self.edit_scope_log_folder.setText(folder)
        return True

    @QtCore.Slot()
    def _update_scope_logging_ui(self, _checked: bool | None = None):
        if self._tec_shutdown_worker is not None:
            self.btn_scope_acquire.setText("Switching TEC OFF…")
            self.btn_scope_acquire.setEnabled(False)
            return
        logging_selected = self.group_scope_logging.isChecked()
        if self._scope_logging_active:
            self.btn_scope_acquire.setText("Stop Logging")
            self.btn_scope_acquire.setEnabled(True)
            return
        if self._scope_capture_is_logging and self._scope_thread is not None:
            self.btn_scope_acquire.setText("Stopping Logging...")
            self.btn_scope_acquire.setEnabled(False)
            return

        self.btn_scope_acquire.setText(
            "Start Logging" if logging_selected else "Acquire Oscilloscope"
        )
        if not logging_selected:
            self.lbl_scope_logging_status.setText("Logging is off.")
        elif self.lbl_scope_logging_status.text() == "Logging is off.":
            self.lbl_scope_logging_status.setText(
                "Ready. Select a folder, then start logging."
            )

    @QtCore.Slot(bool)
    def _on_sweep_hardware_busy_changed(self, busy: bool):
        self.tec_pid_widget.set_external_hardware_busy(busy)
        self.tec_sine_widget.set_external_hardware_busy(busy)
        self.rf_capture_widget.set_external_hardware_busy(busy)
        controls = self._scope_controls()
        if busy:
            self._scope_controls_before_sweep = [control.isEnabled() for control in controls]
            for control in controls:
                control.setEnabled(False)
            return

        previous = self._scope_controls_before_sweep
        self._scope_controls_before_sweep = None
        if previous is not None:
            for control, enabled in zip(controls, previous):
                control.setEnabled(enabled)

    def _sweep_acquisition_busy(self, busy):
        acquisition = self.tec207l_widget.acquisition
        if acquisition.meter:
            self.tec_sine_widget.external_meter_busy = busy
            self.tec_sine_widget.meter_start_button.setEnabled(not busy)
        if acquisition.scope:
            self._on_pid_hardware_busy_changed(busy)

    def _on_pid_hardware_busy_changed(self, busy: bool):
        self._on_sweep_hardware_busy_changed(busy)
        self.sweep_widget.set_external_hardware_busy(busy)

    def _copy_pid_time_inputs(self):
        self.tec_pid_widget.scope_resource.setEditText(self.combo_scope_resource.currentText())
        self.tec_pid_widget.tec_resource.setEditText(self.combo_itc_resource.currentText())
        self.tec_pid_widget.channel.setCurrentText(self.combo_scope_channel.currentText())
        self.tec_pid_widget.points.setValue(self.spin_scope_points.value())
        self.tec_pid_widget.timeout.setValue(self.spin_scope_timeout_ms.value())

    def _copy_rf_time_inputs(self):
        self.rf_capture_widget.resource.setEditText(self.combo_scope_resource.currentText())
        self.rf_capture_widget.timeout.setValue(self.spin_scope_timeout_ms.value())

    def _copy_sine_time_input(self):
        self.tec_sine_widget.resource.setEditText(self.combo_itc_resource.currentText())
        self.tec_sine_widget.scope_resource.setEditText(self.combo_scope_resource.currentText())
        self.tec_sine_widget.scope_channel.setCurrentText(self.combo_scope_channel.currentText())
        self.tec_sine_widget.scope_points.setValue(self.spin_scope_points.value())
        self.tec_sine_widget.scope_timeout.setValue(self.spin_scope_timeout_ms.value())

    def _update_sidebar_visibility(self):
        current = self.tabs.currentWidget()
        self.sidebar_stack.setCurrentWidget(
            self.rf_capture_widget.control_panel if current == self.rf_capture_widget else
            self.tec_sine_widget.control_panel if current == self.tec_sine_widget else
            self.tec_pid_widget.control_panel if current == self.tec_pid_widget else
            self.tec207l_widget.control_panel if current == self.tec207l_widget else
            self.playback_widget.control_panel if current == self.playback_widget else
            self.mini_game_widget.control_panel if current == self.mini_game_widget else
            self.recording_widget.control_panel if current == self.recording_widget else
            self.sweep_widget.control_panel if current == self.sweep_widget else self.controls
        )
        self.group_data.setVisible(current == self.time_plot)
        self._metadata_section.setVisible(current == self.time_plot)
        self._time_settings_section.setVisible(current == self.time_plot)
        self.group_fft.setVisible(current == self.freq_plot)
        self.group_demod.setVisible(current == self.demo_plot)

    @QtCore.Slot(float)
    def _on_sweep_frequency_selected(self, frequency_hz: float):
        self._selected_fft_frequency = frequency_hz
        self.demod_frequency_input.set_value_hz(frequency_hz)
        self.lbl_selected_freq.setText(f"Selected sweep frequency: {frequency_hz:.6f} Hz")
        self.tabs.setCurrentWidget(self.demo_plot)
        self.statusBar().showMessage(
            f"Sweep peak {frequency_hz:.6f} Hz selected for lock-in demodulation",
            5000,
        )

    def _on_time_lowpass_changed(self, _value: float):
        self._update_time_plot()

    def _on_demod_voltage_unit_changed(self, _index: int):
        if self._demod_cache_payload:
            self._render_demodulation_from_cache()

    def _auto_demod_enabled(self) -> bool:
        return bool(self.action_auto_demod is not None and self.action_auto_demod.isChecked())

    def _on_auto_demod_toggled(self, checked: bool):
        if checked and self.data is not None and self.selected_data is not None and self.selected_data.n_samples > 1:
            self._update_demodulation_plot()

    def _on_demod_settings_changed(self):
        if self.data is None or self.selected_data is None or self.selected_data.n_samples < 2:
            self._clear_demodulation(invalidate_running=True)
            return
        if self._auto_demod_enabled():
            self._update_demodulation_plot()
        else:
            self._clear_demodulation(invalidate_running=True)

    def _on_demod_target_max_changed(self):
        if not self.btn_demod_scale_toggle.isChecked():
            return
        if self.data is not None and self.selected_data is not None and self.selected_data.n_samples > 1:
            if not self._render_demodulation_from_cache():
                self._update_demodulation_plot()

    def _on_demod_scale_toggled(self, checked: bool):
        self._update_demod_scale_toggle_ui()
        if self.data is not None and self.selected_data is not None and self.selected_data.n_samples > 1:
            if not self._render_demodulation_from_cache():
                self._update_demodulation_plot()

    def _update_demod_scale_toggle_ui(self):
        scaling_enabled = self.btn_demod_scale_toggle.isChecked()
        self.btn_demod_scale_toggle.setText("Scale Output" if scaling_enabled else "Raw Output")
        self.spin_demod_target_max_amplitude.setEnabled(scaling_enabled)

    def _update_demod_mode_ui(self):
        self.group_lockin.setVisible(True)
        self._update_lockin_reconstruction_ui()

    def _on_lockin_reconstruct_mode_changed(self):
        self._update_lockin_reconstruction_ui()
        if self.data is not None and self.selected_data is not None and self.selected_data.n_samples > 1:
            if self._auto_demod_enabled():
                self._update_demodulation_plot()
            elif self._demod_cache_payload:
                self._demod_cache_payload["show_reconstructed"] = self.check_lockin_reconstruct_phase.isChecked()
                self._demod_cache_payload["show_phase_separately"] = self.check_lockin_show_phase_separately.isChecked()
                self._render_demodulation_from_cache()

    def _update_lockin_reconstruction_ui(self):
        needs_iq_reconstruct = self.check_lockin_reconstruct_phase.isChecked()
        needs_iq_phase_sep = self.check_lockin_show_phase_separately.isChecked()
        
        # If either reconstruction option is active, I/Q must be enabled
        if needs_iq_reconstruct or needs_iq_phase_sep:
            self.check_lockin_use_iq.setChecked(True)
        
        # Disable if I/Q is not available
        self.check_lockin_use_iq.setEnabled(not (needs_iq_reconstruct or needs_iq_phase_sep))

    def browse_file(self):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select data file",
            "",
            "HDF5 Files (*.h5 *.hdf5);;Tektronix Waveform (*.wfm);;Data Files (*.h5 *.hdf5 *.wfm *.csv *.txt *.npy *.npz);;All Files (*)",
        )
        if file_path:
            self.path_edit.setText(file_path)

    def _refresh_scope_resources(self):
        self.combo_scope_resource.clear()

        if not OscilloscopeImporter.pyvisa_available():
            self.combo_scope_resource.addItem("pyvisa not installed")
            self.combo_scope_resource.setEnabled(False)
            self.btn_scope_acquire.setEnabled(False)
            self.statusBar().showMessage("pyvisa fehlt - Oszilloskopfunktion deaktiviert", 5000)
            return

        try:
            resources = OscilloscopeImporter.list_resources()
        except Exception as exc:
            self.combo_scope_resource.addItem("No VISA resource")
            self.combo_scope_resource.setEnabled(False)
            self.btn_scope_acquire.setEnabled(False)
            QtWidgets.QMessageBox.warning(self, "VISA", f"VISA-Ressourcen konnten nicht gelesen werden:\n{exc}")
            return

        if not resources:
            self.combo_scope_resource.addItem("No VISA resource")
            self.combo_scope_resource.setEnabled(False)
            self.btn_scope_acquire.setEnabled(False)
            self.statusBar().showMessage("Keine VISA-Ressourcen gefunden", 5000)
            return

        self.combo_scope_resource.addItems(list(resources))
        selected_itc = self.combo_itc_resource.currentText()
        self.combo_itc_resource.clear()
        self.combo_itc_resource.addItems([r for r in resources if r.upper().startswith("USB")])
        if selected_itc:
            self.combo_itc_resource.setEditText(selected_itc)
        self.combo_scope_resource.setEnabled(True)
        self.btn_scope_acquire.setEnabled(True)
        self.statusBar().showMessage(f"{len(resources)} VISA-Ressource(n) gefunden", 4000)

    def _acquire_scope_data(self):
        acquisition = self.tec207l_widget.acquisition
        if acquisition.active and acquisition.scope:
            self.statusBar().showMessage("Stop TEC207L scope logging first.")
            return
        if self._tec_shutdown_worker is not None:
            return
        if self._scope_logging_active:
            self._stop_scope_logging()
        if self._tec_shutdown_worker is not None:
            self.statusBar().showMessage("Waiting for TEC output OFF verification before closing.")
            event.ignore()
            return
            return

        if self._scope_thread is not None:
            QtWidgets.QMessageBox.information(self, "Oszilloskop", "Akquise laeuft bereits.")
            return

        config = self._scope_config_from_controls()
        if config is None:
            return

        if self.group_scope_logging.isChecked():
            self._start_scope_logging(config)
            return

        self._begin_scope_capture(config)

    def _tec_sweep_from_controls(self):
        return TecTemperatureSweep(self.spin_tec_sweep_min.value(), self.spin_tec_sweep_max.value(),
                                   self.spin_tec_sweep_increment.value(), self.spin_tec_sweep_minutes.value() * 60,
                                   repeat_count=self.spin_tec_sweep_repeats.value())

    def _update_tec_sweep_ui(self, *_args):
        enabled = self.group_tec_sweep.isChecked()
        if enabled and not self.check_itc_temperature.isChecked():
            self.check_itc_temperature.setChecked(True)
        self.check_itc_temperature.setEnabled(not enabled)
        self.combo_itc_resource.setEnabled(enabled or self.check_itc_temperature.isChecked())
        self.spin_scope_log_max_minutes.setEnabled(not enabled)
        try:
            plan = self._tec_sweep_from_controls()
            self.lbl_tec_sweep_summary.setText(
                f"{plan.steps_per_sweep} setpoints per sweep × {plan.repeat_count} sweep(s); "
                f"total {plan.duration_seconds / 60:g} min, including a full dwell at each maximum.")
        except ValueError as exc:
            self.lbl_tec_sweep_summary.setText(str(exc))

    def _scope_config_from_controls(self) -> ScopeCaptureConfig | None:
        resource = self.combo_scope_resource.currentText().strip()
        if not resource or resource in {"No VISA resource", "pyvisa not installed"}:
            QtWidgets.QMessageBox.warning(self, "Oszilloskop", "Bitte zuerst eine gueltige VISA-Ressource waehlen.")
            return None

        reference = None
        itc_resource = None
        ambient_port = None
        if self.group_scope_logging.isChecked():
            if self.check_scope_reference.isChecked():
                reference = self.combo_scope_reference.currentText()
                if reference == self.combo_scope_channel.currentText():
                    QtWidgets.QMessageBox.warning(self, "Recording", "Optical and reference channels must be different.")
                    return None
            if self.check_itc_temperature.isChecked() or self.group_tec_sweep.isChecked():
                itc_resource = self.combo_itc_resource.currentText().strip()
                if not itc_resource or itc_resource == resource:
                    QtWidgets.QMessageBox.warning(self, "Recording", "Select a separate ITC4005 VISA resource.")
                    return None
                if self.group_tec_sweep.isChecked():
                    try:
                        self._tec_sweep_from_controls()
                    except ValueError as exc:
                        QtWidgets.QMessageBox.warning(self, "TEC Sweep", str(exc))
                        return None
            if self.check_ambient_temperature.isChecked():
                ambient_port = self.edit_t4200_port.text().strip()
                if not ambient_port:
                    QtWidgets.QMessageBox.warning(self, "Recording", "Enter the T4200 serial port.")
                    return None
        return ScopeCaptureConfig(
            resource_name=resource,
            channel=self.combo_scope_channel.currentText().strip(),
            point_count=int(self.spin_scope_points.value()),
            match_scope_display=self.check_scope_display_window.isChecked(),
            timeout_ms=int(self.spin_scope_timeout_ms.value()),
            reference_channel=reference,
            additional_channels=tuple(channel for channel, check in self.scope_channel_checks.items()
                                       if check.isChecked() and channel != self.combo_scope_channel.currentText()),
            itc4005_resource=itc_resource,
            t4200_port=ambient_port,
            t4200_channel=self.combo_t4200_channel.currentIndex() + 1,
            t4200_float_offset=self.spin_t4200_float_offset.value(),
            auto_tec_output=(self.group_scope_logging.isChecked() and bool(itc_resource)
                             and self.check_auto_tec_output.isChecked()),
        )

    def _start_scope_logging(self, config: ScopeCaptureConfig):
        if not self.edit_scope_log_folder.text().strip():
            if not self._select_scope_logging_folder():
                return

        output_dir = Path(self.edit_scope_log_folder.text().strip())
        if not output_dir.is_dir():
            QtWidgets.QMessageBox.warning(
                self,
                "Oscilloscope Logging",
                "Please select an existing output folder.",
            )
            return

        started_at = datetime.now().astimezone()
        self._tec_sweep_plan = self._tec_sweep_from_controls() if self.group_tec_sweep.isChecked() else None
        self._scope_logging_active = True
        self._scope_logging_started_monotonic = time.monotonic()
        self._scope_logging_deadline_monotonic = (
            self._scope_logging_started_monotonic
            + (self._tec_sweep_plan.duration_seconds if self._tec_sweep_plan is not None else
               float(self.spin_scope_log_max_minutes.value()) * 60.0)
        )
        self._scope_logging_capture_count = 0
        self._scope_logging_capture_started_monotonic = 0.0
        self._scope_logging_output_dir = output_dir
        self._scope_logging_extension = str(
            self.combo_scope_log_format.currentData() or ".h5"
        )
        self._scope_logging_session_id = started_at.isoformat(timespec="milliseconds")
        self._scope_logging_config = config
        self._scope_tec_shutdown = ((config.itc4005_resource, config.timeout_ms)
                                    if config.auto_tec_output and config.itc4005_resource else None)
        self._scope_logging_finish_message = None
        self._scope_logging_current_path = None

        self._scope_logging_failures = 0
        self._scope_retry_delay = 0.0
        logger = logging.getLogger("scope_recording")
        logger.setLevel(logging.INFO)
        try:
            self._scope_log_handler = RotatingFileHandler(
                output_dir / "scope_recording.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
            self._scope_log_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger.addHandler(self._scope_log_handler)
        except OSError as exc:
            self._scope_logging_active = False
            QtWidgets.QMessageBox.warning(self, "Oscilloscope Logging", f"Cannot create diagnostic log: {exc}")
            return
        logger.info("Recording started: resource=%s channel=%s points=%s timeout_ms=%s interval_s=%s",
                    config.resource_name, config.channel, config.point_count, config.timeout_ms,
                    self.spin_scope_log_interval_s.value())
        logger.info("Optional inputs: reference=%s ITC4005=%s T4200=%s channel=%s float_offset=%s",
                    config.reference_channel, config.itc4005_resource, config.t4200_port,
                    config.t4200_channel, config.t4200_float_offset)
        if self._tec_sweep_plan is not None:
            logger.info("TEC sweep: %s", self._tec_sweep_plan)
        self.lbl_recording_temperatures.clear()

        self._set_scope_controls_enabled(False)
        self.sweep_widget.set_external_hardware_busy(True)
        self.tec_pid_widget.set_external_hardware_busy(True)
        self.tec_sine_widget.set_external_hardware_busy(True)
        self.rf_capture_widget.set_external_hardware_busy(True)
        self.lbl_scope_logging_status.setText("Logging started; acquiring first capture...")
        self.statusBar().showMessage("Oscilloscope logging started.", 3000)
        self._start_next_scope_log_capture()

    @QtCore.Slot()
    def _start_next_scope_log_capture(self):
        if not self._scope_logging_active or self._scope_thread is not None:
            return
        if time.monotonic() >= self._scope_logging_deadline_monotonic:
            self._finish_scope_logging(self._scope_logging_complete_message())
            return
        if self._scope_logging_config is None or self._scope_logging_output_dir is None:
            self._finish_scope_logging("Logging stopped because its configuration was lost.")
            return

        capture_index = self._scope_logging_capture_count + 1
        captured_at = datetime.now().astimezone()
        self._scope_logging_capture_started_monotonic = time.monotonic()
        output_path = self._next_scope_logging_path(
            self._scope_logging_output_dir,
            captured_at,
            self._scope_logging_config.channel,
            capture_index,
            self._scope_logging_extension,
        )
        metadata = {
            "logging_mode": "true",
            "logging_session_started_at": self._scope_logging_session_id,
            "logging_capture_started_at": captured_at.isoformat(timespec="milliseconds"),
            "logging_capture_index": str(capture_index),
            "logging_interval_seconds": f"{self.spin_scope_log_interval_s.value():.9g}",
            "logging_maximum_minutes": f"{self.spin_scope_log_max_minutes.value():.9g}",
            "logging_output_file": output_path.name,
        }
        capture_config = self._scope_logging_config
        if self._tec_sweep_plan is not None:
            plan = self._tec_sweep_plan
            elapsed = self._scope_logging_capture_started_monotonic - self._scope_logging_started_monotonic
            target = plan.target_at(elapsed)
            capture_config = replace(capture_config, tec_setpoint_deg_c=target)
            metadata.update(tec_sweep_step=str(plan.step_at(elapsed) + 1), tec_sweep_steps=str(plan.step_count),
                            tec_sweep_repeat=str(plan.repeat_at(elapsed) + 1), tec_sweep_repeats=str(plan.repeat_count),
                            tec_sweep_min_deg_c=str(plan.minimum), tec_sweep_max_deg_c=str(plan.maximum),
                            tec_sweep_increment_deg_c=str(plan.increment), tec_sweep_step_seconds=str(plan.step_seconds),
                            logging_maximum_minutes=str(plan.duration_seconds / 60))
        self._scope_logging_current_path = output_path
        self.lbl_scope_logging_status.setText(
            f"Acquiring capture {capture_index}..."
        )
        self._begin_scope_capture(
            capture_config,
            output_path=output_path,
            extra_metadata=metadata,
            is_logging=True,
        )

    @staticmethod
    def _next_scope_logging_path(
        output_dir: Path,
        captured_at: datetime,
        channel: str,
        capture_index: int,
        extension: str,
    ) -> Path:
        return next_scope_logging_path(output_dir, captured_at, channel, capture_index, extension)

    def _begin_scope_capture(
        self,
        config: ScopeCaptureConfig,
        *,
        output_path: Path | None = None,
        extra_metadata: dict[str, str] | None = None,
        is_logging: bool = False,
    ):
        self._scope_capture_is_logging = is_logging
        self._scope_failure_is_communication = False
        logging.getLogger("scope_recording").info("Starting capture: %s", output_path or "manual acquisition")
        self._scope_worker = ScopeAcquireWorker(config, output_path, extra_metadata)
        self._scope_thread = QtCore.QThread(self)
        self._scope_worker.moveToThread(self._scope_thread)

        self._scope_thread.started.connect(self._scope_worker.run)
        self._scope_worker.finished.connect(self._on_scope_capture_finished)
        self._scope_worker.failed.connect(self._on_scope_capture_failed)
        self._scope_worker.communication_failed.connect(self._on_scope_communication_failed)
        self._scope_worker.finished.connect(self._scope_thread.quit)
        self._scope_worker.failed.connect(self._scope_thread.quit)
        self._scope_worker.finished.connect(self._scope_worker.deleteLater)
        self._scope_worker.failed.connect(self._scope_worker.deleteLater)
        self._scope_thread.finished.connect(self._scope_thread.deleteLater)
        self._scope_thread.finished.connect(self._on_scope_thread_finished)

        self._set_scope_controls_enabled(False)
        self.sweep_widget.set_external_hardware_busy(True)
        self.tec_pid_widget.set_external_hardware_busy(True)
        self.tec_sine_widget.set_external_hardware_busy(True)
        self.rf_capture_widget.set_external_hardware_busy(True)
        if not is_logging:
            self.statusBar().showMessage("Oszilloskop-Akquise gestartet...", 3000)
        self._scope_thread.start()

    def _stop_scope_logging(self):
        if not self._scope_logging_active:
            return
        self._scope_logging_active = False
        self._scope_log_timer.stop()
        if self._scope_thread is not None:
            if self._scope_worker is not None:
                self._scope_worker.cancel()
            self.lbl_scope_logging_status.setText(
                "Stopping the current acquisition..."
            )
            self.statusBar().showMessage(
                "Oscilloscope logging is stopping.", 4000
            )
            self._update_scope_logging_ui()
            return
        self._finish_scope_logging(self._scope_logging_stopped_message())

    def _scope_logging_complete_message(self) -> str:
        folder = str(self._scope_logging_output_dir or "")
        return (
            f"Logging finished: {self._scope_logging_capture_count} capture(s) "
            f"saved in {folder}."
        )

    def _scope_logging_stopped_message(self) -> str:
        folder = str(self._scope_logging_output_dir or "")
        return (
            f"Logging stopped: {self._scope_logging_capture_count} capture(s) "
            f"saved in {folder}."
        )

    def _finish_scope_logging(self, message: str):
        if self._tec_shutdown_worker is not None:
            return
        if self._scope_tec_shutdown is not None:
            resource, timeout = self._scope_tec_shutdown
            self._scope_tec_shutdown = None
            self._scope_log_timer.stop()
            self._scope_logging_active = False
            self._tec_shutdown_worker = TecShutdownWorker(resource, timeout, self)
            self._tec_shutdown_worker.finished.connect(lambda: self._scope_output_shutdown_finished(message))
            self.lbl_scope_logging_status.setText(message + " Switching TEC output OFF…")
            self._update_scope_logging_ui()
            self._tec_shutdown_worker.start()
            return
        self._complete_scope_logging(message)

    def _scope_output_shutdown_finished(self, message):
        worker = self._tec_shutdown_worker
        self._tec_shutdown_worker = None
        self._complete_scope_logging(message + " " + worker.result_text())
        worker.deleteLater()

    def _complete_scope_logging(self, message: str):
        logger = logging.getLogger("scope_recording")
        logger.info(message)
        if self._scope_log_handler is not None:
            logger.removeHandler(self._scope_log_handler)
            self._scope_log_handler.close()
            self._scope_log_handler = None
        self._scope_log_timer.stop()
        self._scope_logging_active = False
        self._scope_capture_is_logging = False
        self._scope_logging_config = None
        self._tec_sweep_plan = None
        self._scope_logging_current_path = None
        self._scope_logging_finish_message = None
        self._set_scope_controls_enabled(True)
        self.sweep_widget.set_external_hardware_busy(False)
        self.tec_pid_widget.set_external_hardware_busy(False)
        self.tec_sine_widget.set_external_hardware_busy(False)
        self.rf_capture_widget.set_external_hardware_busy(False)
        self.lbl_scope_logging_status.setText(message)
        self.statusBar().showMessage(message, 8000)

    @QtCore.Slot(object)
    def _on_scope_capture_finished(self, data: SignalData):
        self._last_scope_data = data
        self.btn_scope_save.setEnabled(True)
        self.btn_save_loaded.setEnabled(True)

        show_sweep_waveform = self.tec207l_widget.sweep_waveform.isVisible()
        acquisition = self.tec207l_widget.acquisition
        if not acquisition.active and not acquisition.meter:
            self.tec207l_widget.sweep_waveform.set_capture(data)
        if not self._scope_capture_is_logging or self.check_scope_log_update_plots.isChecked():
            self.data = data
            self._sync_column_choices_from_data()
            self._range_initialized = False
            self.refresh_all_views()
            if not (self._scope_capture_is_logging and show_sweep_waveform):
                self.tabs.setCurrentWidget(self.time_plot)
                self._update_sidebar_visibility()
        if self._scope_capture_is_logging:
            self._scope_logging_failures = 0
            self._scope_retry_delay = 0.0
            self._scope_logging_capture_count += 1
            saved_path = self._scope_logging_current_path
            saved_name = saved_path.name if saved_path is not None else "capture"
            readings = []
            if "tec_sweep_setpoint_deg_c" in data.metadata:
                readings.append(f"TEC target: {float(data.metadata['tec_sweep_setpoint_deg_c']):g} °C "
                                f"(step {data.metadata.get('tec_sweep_step', '?')}/{data.metadata.get('tec_sweep_steps', '?')})")
            for prefix, label in (("tec", "TEC"), ("ambient", "Ambient")):
                if data.metadata.get(f"{prefix}_temperature_status") == "ok":
                    readings.append(f"{label}: {float(data.metadata[f'{prefix}_temperature']):.3f} °C")
                elif data.metadata.get(f"{prefix}_temperature_status") == "error":
                    readings.append(f"{label}: reading failed (see log)")
            self.lbl_recording_temperatures.setText(" | ".join(readings))
            logging.getLogger("scope_recording").info("Saved %s (%s samples)", saved_name, data.n_samples)
            self.lbl_scope_logging_status.setText(
                f"Saved capture {self._scope_logging_capture_count}: {saved_name}"
            )
            self.statusBar().showMessage(
                f"Oscilloscope logging saved {saved_name}", 5000
            )
        else:
            self.statusBar().showMessage("Oszilloskop-Daten eingelesen", 5000)

    @QtCore.Slot(str)
    def _on_scope_communication_failed(self, message: str):
        self._scope_failure_is_communication = True

    @QtCore.Slot(str)
    def _on_scope_capture_failed(self, message: str):
        if self._scope_capture_is_logging:
            self._scope_logging_failures += 1
            if self._scope_logging_active and self._scope_failure_is_communication and self._scope_logging_failures <= 3:
                self._scope_retry_delay = min(30.0, 5.0 * 2 ** (self._scope_logging_failures - 1))
                text = (f"Communication failed: {message}. Reconnecting in {self._scope_retry_delay:g} s "
                        f"(retry {self._scope_logging_failures}/3).")
                logging.getLogger("scope_recording").warning(text)
                self.lbl_scope_logging_status.setText(text)
                self.statusBar().showMessage(text)
                return
            self._scope_logging_active = False
            self._scope_log_timer.stop()
            self._scope_logging_finish_message = (
                f"Logging stopped after {self._scope_logging_capture_count} saved "
                f"capture(s): {message}"
            )
            logging.getLogger("scope_recording").error(self._scope_logging_finish_message)
            self.lbl_scope_logging_status.setText(self._scope_logging_finish_message)
            self.statusBar().showMessage(self._scope_logging_finish_message)
            return
        QtWidgets.QMessageBox.critical(self, "Oszilloskop Fehler", message)
        self.statusBar().showMessage("Oszilloskop-Akquise fehlgeschlagen", 5000)

    @QtCore.Slot()
    def _on_scope_thread_finished(self):
        was_logging = self._scope_capture_is_logging
        self._scope_thread = None
        self._scope_worker = None
        self._scope_logging_current_path = None

        if not was_logging:
            self._set_scope_controls_enabled(True)
            self.sweep_widget.set_external_hardware_busy(False)
            self.tec_pid_widget.set_external_hardware_busy(False)
            self.tec_sine_widget.set_external_hardware_busy(False)
            self.rf_capture_widget.set_external_hardware_busy(False)
            return

        self._scope_capture_is_logging = False
        if not self._scope_logging_active:
            message = (
                self._scope_logging_finish_message
                or self._scope_logging_stopped_message()
            )
            self._finish_scope_logging(message)
            return

        now = time.monotonic()
        interval_seconds = float(self.spin_scope_log_interval_s.value())
        capture_elapsed = max(
            0.0, now - self._scope_logging_capture_started_monotonic
        )
        delay_seconds = max(self._scope_retry_delay, interval_seconds - capture_elapsed, 0.0)
        if self._tec_sweep_plan is not None and not self._scope_retry_delay:
            plan = self._tec_sweep_plan
            elapsed = now - self._scope_logging_started_monotonic
            next_step = (plan.step_at(elapsed) + 1) * plan.step_seconds
            delay_seconds = min(delay_seconds, max(0.0, next_step - elapsed))
        if now + delay_seconds >= self._scope_logging_deadline_monotonic:
            if self._tec_sweep_plan is not None and now < self._scope_logging_deadline_monotonic:
                remaining = self._scope_logging_deadline_monotonic - now
                self.lbl_scope_logging_status.setText(f"Final TEC dwell; recording finishes in {remaining / 60:.3g} min.")
                self._scope_log_timer.start(max(1, int(np.ceil(remaining * 1000))))
                return
            self._finish_scope_logging(self._scope_logging_complete_message())
            return

        delay_ms = max(0, int(round(delay_seconds * 1000.0)))
        self.lbl_scope_logging_status.setText(
            f"{self._scope_logging_capture_count} capture(s) saved. "
            f"Next acquisition in {delay_seconds:.3g} s."
        )
        self._scope_log_timer.start(delay_ms)
        self._update_scope_logging_ui()

    def _save_scope_capture(self):
        if self._last_scope_data is None or self._last_scope_data.n_samples == 0:
            QtWidgets.QMessageBox.information(self, "Oszilloskop", "Keine Oszilloskop-Daten zum Speichern vorhanden.")
            return

        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save oscilloscope capture",
            "",
            "HDF5 (*.h5 *.hdf5);;CSV (*.csv)",
        )
        if not file_path:
            return

        ext = Path(file_path).suffix.lower()
        if not ext:
            file_path += ".h5"
            ext = ".h5"

        try:
            if ext in {".h5", ".hdf5"}:
                DataManager.save_scope_hdf5(file_path, self._last_scope_data)
            else:
                DataManager.save_scope_csv(file_path, self._last_scope_data)
            self.statusBar().showMessage(f"Oszilloskop-Daten gespeichert: {file_path}", 5000)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Save Error", str(exc))

    def _save_loaded_data(self):
        if self.data is None or self.data.n_samples == 0:
            QtWidgets.QMessageBox.information(self, "Data", "Keine geladenen Daten zum Speichern vorhanden.")
            return

        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save loaded data",
            "",
            "HDF5 (*.h5 *.hdf5);;CSV (*.csv)",
        )
        if not file_path:
            return

        ext = Path(file_path).suffix.lower()
        if not ext:
            file_path += ".h5"
            ext = ".h5"

        try:
            if ext in {".h5", ".hdf5"}:
                DataManager.save_hdf5(file_path, self.data)
            else:
                DataManager.save_csv(file_path, self.data)
            self.statusBar().showMessage(f"Geladene Daten gespeichert: {file_path}", 5000)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Save Error", str(exc))

    @QtCore.Slot(str)
    def _open_recording_in_time(self, file_path: str):
        if self._text_import_worker is not None:
            self.statusBar().showMessage("A file import is already in progress.", 5000)
            return
        self.tabs.setCurrentWidget(self.time_plot)
        self._start_text_import(file_path)

    def load_selected_file(self):
        if self._text_import_worker is not None:
            return
        file_path = self.path_edit.text().strip()
        if not file_path:
            return
        try:
            suffix = Path(file_path).suffix.lower()
            if suffix in {".csv", ".txt", ".h5", ".hdf5"}:
                self._start_text_import(file_path)
                return
            else:
                self.data = DataManager.load_file(file_path)
                self._sync_column_choices_from_data()
                self.btn_save_loaded.setEnabled(True)

            self._range_initialized = False
            self.refresh_all_views()
            self._debug(f"Loaded data: {self.data is not None}, samples={self.data.n_samples if self.data else 'n/a'}")
            self.tabs.setCurrentWidget(self.time_plot)
            self._update_sidebar_visibility()
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Load Error", str(exc))

    def _start_text_import(self, path, mapping=None):
        worker = TextFileImportWorker(path, mapping, self)
        self._text_import_worker = worker
        self.btn_load.setEnabled(False)
        self.btn_browse.setEnabled(False)
        self.btn_load.setText("Reading file…")
        self.statusBar().showMessage("Reading selected measurements…" if mapping is not None else "Inspecting file columns…")
        worker.finished.connect(self._text_import_finished)
        worker.start()

    def _text_import_finished(self):
        worker, self._text_import_worker = self._text_import_worker, None
        self.btn_load.setEnabled(True)
        self.btn_browse.setEnabled(True)
        self.btn_load.setText("Load Selected File")
        worker.deleteLater()
        if worker.isInterruptionRequested():
            self.statusBar().showMessage("File import cancelled.")
            return
        if worker.error:
            QtWidgets.QMessageBox.critical(self, "Load Error", worker.error)
            return
        if worker.mapping is None:
            dialog = FilePreviewDialog(worker.result, self)
            if dialog.exec() == QtWidgets.QDialog.Accepted:
                if Path(worker.path).suffix.lower() in {".h5", ".hdf5"}:
                    mapping = dict(time_dataset=dialog.selected_time_column, amplitude_dataset=dialog.selected_amplitude_column,
                                   additional_datasets=dialog.selected_additional_columns)
                else:
                    mapping = dict(time_column=dialog.selected_time_column, amplitude_column=dialog.selected_amplitude_column,
                                   additional_columns=dialog.selected_additional_columns)
                self._start_text_import(worker.path, mapping)
            else:
                self.statusBar().showMessage("File import cancelled.", 5000)
            dialog.deleteLater()
            return
        self.data = worker.result
        self.path_edit.setText(worker.path)
        self._sync_column_choices_from_data()
        self.btn_save_loaded.setEnabled(True)
        self._range_initialized = False
        self.refresh_all_views()
        self.tabs.setCurrentWidget(self.time_plot)
        self._update_sidebar_visibility()
        self.statusBar().showMessage(f"Loaded {len(self.data.channel_traces())} measurement(s) from {Path(worker.path).name}", 5000)

    def _sync_column_choices_from_data(self):
        self.combo_time_column.blockSignals(True)
        self.combo_amplitude_column.blockSignals(True)

        current_time = self.combo_time_column.currentText().strip()
        current_amp = self.combo_amplitude_column.currentText().strip()

        self.combo_time_column.clear()
        self.combo_amplitude_column.clear()

        if self.data is not None:
            available_columns = []

            if getattr(self.data, "column_names", None):
                tcol, acol = self.data.column_names
                for col in (tcol, acol):
                    if col and col not in available_columns:
                        available_columns.append(col)

            if not available_columns:
                available_columns = ["TIME", "AMPLITUDE"]

            self.combo_time_column.addItems(available_columns)
            self.combo_amplitude_column.addItems(available_columns)

            if current_time in available_columns:
                self.combo_time_column.setCurrentText(current_time)
            else:
                self.combo_time_column.setCurrentIndex(0)

            if current_amp in available_columns:
                self.combo_amplitude_column.setCurrentText(current_amp)
            else:
                self.combo_amplitude_column.setCurrentIndex(1 if len(available_columns) > 1 else 0)

        self.combo_time_column.blockSignals(False)
        self.combo_amplitude_column.blockSignals(False)

    def _time_unit_scale(self) -> float:
        unit = self.combo_time_unit.currentText().strip().lower()
        if unit == "ms":
            return 1e-3
        if unit == "us":
            return 1e-6
        return 1.0

    def _time_unit_label(self) -> str:
        unit = self.combo_time_unit.currentText().strip().lower()
        if unit == "ms":
            return "ms"
        if unit == "us":
            return "us"
        return "s"

    def _convert_time_range_to_unit(self, old_scale: float, new_scale: float):
        if old_scale <= 0 or new_scale <= 0:
            return

        self.spin_start.blockSignals(True)
        self.spin_end.blockSignals(True)
        self.spin_start.setValue(self.spin_start.value() * old_scale / new_scale)
        self.spin_end.setValue(self.spin_end.value() * old_scale / new_scale)
        self.spin_start.blockSignals(False)
        self.spin_end.blockSignals(False)

    def _on_time_unit_changed(self):
        old_scale = getattr(self, "_current_time_unit_scale", 1.0)
        new_scale = self._time_unit_scale()
        self._current_time_unit_scale = new_scale
        self._convert_time_range_to_unit(old_scale, new_scale)
        self.refresh_all_views()

    def _on_time_range_edited(self, *_):
        # Auto-fill and unit conversions block spinbox signals. A user edit
        # explicitly opts out of replacing Start/End on the next capture.
        blocker = QtCore.QSignalBlocker(self.check_time_auto_range)
        self.check_time_auto_range.setChecked(False)
        del blocker

    def _on_time_auto_range_changed(self, enabled):
        if enabled:
            self._range_initialized = False
            self.refresh_all_views()

    def _selected_data(self) -> SignalData | None:
        if self.data is None:
            return None

        scale = self._time_unit_scale()
        start_seconds = self.spin_start.value() * scale
        end_seconds = self.spin_end.value() * scale
        return Analysis.select_range(self.data, start_seconds, end_seconds)

    def _update_capture_channels(self, *_):
        primary = self.combo_scope_channel.currentText()
        for channel, check in self.scope_channel_checks.items():
            check.setEnabled(channel != primary)
            if channel == primary:
                check.setChecked(True)

    def _update_time_channels(self):
        available = self.data.channel_traces() if self.data is not None else {}
        scope_channels = any(label in {"CH1", "CH2", "CH3", "CH4"} for label in available)
        self.time_channels_group.setTitle("Display captured channels" if scope_channels else "Display measurements")
        for label in available:
            if label not in self.time_channel_checks:
                check = QtWidgets.QCheckBox(label)
                check.setChecked(True)
                check.toggled.connect(self._update_time_plot)
                self.time_channel_checks[label] = check
                self._time_channel_layout.addWidget(check)
        for label, check in self.time_channel_checks.items():
            check.setEnabled(label in available)
            check.setVisible((scope_channels and label in {"CH1", "CH2", "CH3", "CH4"}) or label in available)
        self.time_channels_group.setVisible(len(available) > 1 or any(label.startswith("CH") for label in available))
        aliases = channel_aliases(available)
        names = ";  ".join(alias if alias == label else f"{alias} = {label}" for alias, label in aliases.items())
        self._time_math_channels.setText(f"Available: {names}" if names else "Load data to see available channel names.")

    def _load_demo_data(self):
        fs = 1000.0
        t = np.arange(0, 5, 1 / fs)
        y = (
            0.9 * np.sin(2 * np.pi * 12 * t)
            + 0.4 * np.sin(2 * np.pi * 55 * t)
            + 0.2 * np.sin(2 * np.pi * 180 * t)
            + 0.05 * np.random.default_rng(42).normal(size=len(t))
        )
        self.data = SignalData(
            t,
            y,
            source_name="Demo Signal",
            sampling_rate=fs,
            metadata={"amplitude_unit": "V"},
            column_names=("TIME", "Voltage"),
        )
        self._sync_column_choices_from_data()
        self.btn_save_loaded.setEnabled(True)
        self._range_initialized = False
        self.refresh_all_views()
        self.tabs.setCurrentWidget(self.time_plot)
        self.statusBar().showMessage("Demo data loaded.", 3000)

    def refresh_all_views(self):
        self._update_time_channels()
        if self.data is not self._sweep_time_source:
            self._sweep_time_source = self.data
            acquisition = self.tec207l_widget.acquisition
            if not acquisition.active and not acquisition.meter:
                self.tec207l_widget.sweep_waveform.set_data(self.data)
        if self.data is None:
            self.btn_save_loaded.setEnabled(False)
            self.time_plot.clear()
            self.freq_plot.clear()
            self._clear_demodulation(invalidate_running=True)
            return

        scale = self._time_unit_scale()
        self._current_time_unit_scale = scale

        if not self._range_initialized and self.check_time_auto_range.isChecked() and self.data.n_samples > 0:
            recorded = [trace for trace in self.data.channel_traces().values() if trace.n_samples]
            self.spin_start.blockSignals(True)
            self.spin_end.blockSignals(True)
            self.spin_start.setValue(min(float(trace.time[0]) for trace in recorded) / scale)
            self.spin_end.setValue(max(float(trace.time[-1]) for trace in recorded) / scale)
            self.spin_start.blockSignals(False)
            self.spin_end.blockSignals(False)
            self._range_initialized = True

        self.selected_data = self._selected_data()

        meta_lines = ""
        if self.data.metadata:
            shown = list(self.data.metadata.items())[:8]
            meta_lines = "\n".join(f"{k}: {v}" for k, v in shown)

        self.lbl_info.setText(
            f"Source: {self.data.source_name}\n"
            f"Samples: {self.data.n_samples}\n"
            f"Sampling rate: {self.data.sampling_rate:.9g} Hz\n"
            f"Duration: {self.data.duration:.9g} s\n"
            + (f"Captured time: {self.data.time[0]:.9g} to {self.data.time[-1]:.9g} s\n" if self.data.n_samples else "")
            + (f"\n\nMetadata:\n{meta_lines}" if meta_lines else "")
        )

        if self.selected_data is None:
            self.time_plot.clear()
            self.freq_plot.clear()
            self._clear_demodulation(invalidate_running=True)
            return

        self._update_time_plot()
        self._update_frequency_plot()
        self._install_fft_click_handler()
        if self._auto_demod_enabled():
            self._update_demodulation_plot()
        else:
            self._clear_demodulation(invalidate_running=True)
        self.statusBar().showMessage("Views updated", 2500)

    def _update_time_plot(self):
        self._time_math_status.hide()
        if self.selected_data is None:
            self.time_plot.clear()
            return

        scale = self._time_unit_scale()
        cutoff_hz = self.time_lowpass_input.value_hz()
        sources = self.selected_data.channel_traces()
        filtered = {}

        def filtered_trace(label):
            if label not in filtered:
                trace = sources[label]
                filtered[label] = (trace.time / scale, Analysis.lowpass_filter(trace, cutoff_hz=cutoff_hz))
            return filtered[label]

        traces = {label: filtered_trace(label)
                  for label, trace in sources.items()
                  if trace.n_samples and self.time_channel_checks.get(label) is not None
                  and self.time_channel_checks[label].isChecked()}

        axis_labels = {}
        for label, trace in self.selected_data.channel_traces().items():
            unit = trace.metadata.get("amplitude_unit") or trace.metadata.get("units") or trace.metadata.get("unit")
            axis_labels[label] = f"{label} ({unit})" if unit else label
        if self.time_math_group.isChecked():
            expressions = [expression.strip() for expression in self.time_math_expression.text().split(";")
                           if expression.strip()]
            messages = []
            if not expressions:
                messages.append("Enter an expression, for example CH1 + CH2 / CH3.")
            elif len(expressions) > 8:
                messages.append("Use at most 8 expressions, separated by semicolons.")
            else:
                aliases = channel_aliases(sources)
                # Resolve operands lazily, so hidden/unreferenced channels need no filtering.
                class MathInputs(dict):
                    def __contains__(self, alias):
                        return alias in aliases

                    def __getitem__(self, alias):
                        return filtered_trace(aliases[alias])

                for expression in dict.fromkeys(expressions):
                    try:
                        time_values, values = evaluate_channel_math(expression, MathInputs())
                        valid = np.isfinite(values)
                        if not valid.any():
                            raise ChannelMathError("No finite result; check for division by zero or invalid powers.")
                        label = f"Math: {expression}"
                        while label in traces:
                            label = "Math: " + label
                        traces[label] = (time_values, values)
                        axis_labels[label] = label
                        if not valid.all():
                            messages.append(f"{expression}: {np.count_nonzero(~valid)} undefined samples shown as gaps.")
                    except ChannelMathError as exc:
                        messages.append(f"{expression}: {exc}")
            if messages:
                self._time_math_status.setText("\n".join(messages))
                self._time_math_status.show()
        self.time_plot.set_axis_labels(
            bottom="Elapsed time" if self.data.metadata.get("source_time_format") == "ISO8601" else "Time",
            left=axis_labels.get(next(iter(traces), ""), "Measurement value"),
            bottom_units=self._time_unit_label(),
        )

        # Adaptive plot: initial draw uses full data, zoom redraws use visible range
        self.time_plot.set_traces(traces, auto_range=True, axis_labels=axis_labels)
        if cutoff_hz > 0:
            self.time_plot.plot.setTitle(f"Time Domain (Low-pass: {cutoff_hz:g} Hz)")
        else:
            self.time_plot.plot.setTitle("Time Domain")

    def _update_frequency_plot(self):
        self._debug("FFT update requested")
        self.freq_plot.clear()

        if self.data is None:
            self._debug("No data loaded")
            return

        self.selected_data = self._selected_data()
        if self.selected_data is None or self.selected_data.n_samples < 2:
            self._debug("selected_data is None or too short")
            return

        xf, mag = Analysis.fft_spectrum(
            self.selected_data,
            window_name=self.combo_fft_window.currentText(),
            remove_mean=self.check_fft_remove_mean.isChecked(),
        )

        self._debug(f"FFT result sizes: xf={xf.size}, mag={mag.size}")

        if xf.size == 0 or mag.size == 0:
            self._debug("FFT returned empty arrays")
            return

        # Adaptive plot: initial draw uses full data, zoom redraws use visible range
        self.freq_plot.set_pen(pg.mkPen("r", width=1.5))
        self.freq_plot.set_axis_labels(
            bottom="Frequency",
            left="Magnitude",
            bottom_units="Hz",
        )
        self.freq_plot.set_data(xf, mag, auto_range=True)

        self._debug("FFT plot updated successfully")

    def _install_fft_click_handler(self):
        if self._fft_click_handler_installed:
            return
        self.freq_plot.plot.scene().sigMouseClicked.connect(self._on_fft_plot_clicked)
        self._fft_click_handler_installed = True

    def _on_fft_plot_clicked(self, event):
        if self.tabs.currentWidget() != self.freq_plot:
            return

        vb = self.freq_plot.plot.getViewBox()
        if not vb.sceneBoundingRect().contains(event.scenePos()):
            return

        mouse_point = vb.mapSceneToView(event.scenePos())
        clicked_x = float(mouse_point.x())

        if self.freq_plot._full_data is None:
            self._debug("FFT plot has no stored data")
            return

        xf = self.freq_plot._full_data.x
        if xf.size == 0:
            self._debug("FFT stored data is empty")
            return

        idx = int(np.argmin(np.abs(xf - clicked_x)))
        selected_freq = float(xf[idx])

        self._selected_fft_frequency = selected_freq
        self.demod_frequency_input.set_value_hz(selected_freq)
        self.lbl_selected_freq.setText(f"Selected FFT frequency: {selected_freq:.6f} Hz")
        self.statusBar().showMessage(f"Selected frequency: {selected_freq:.6f} Hz", 3000)
        self._debug(f"Clicked FFT frequency selected: {selected_freq:.6f} Hz")

    def _use_selected_fft_frequency(self):
        if self._selected_fft_frequency is None:
            QtWidgets.QMessageBox.information(self, "Frequency", "No FFT frequency selected yet.")
            return

        self.demod_frequency_input.set_value_hz(self._selected_fft_frequency)
        self.lbl_selected_freq.setText(f"Selected FFT frequency: {self._selected_fft_frequency:.6f} Hz")
        self.tabs.setCurrentWidget(self.demo_plot)

    def _demod_magnitude_axis_label(self, default_label: str) -> str:
        if not self.btn_demod_scale_toggle.isChecked():
            return default_label
        target_max = float(self.spin_demod_target_max_amplitude.value())
        return "Current (A)" if not np.isclose(target_max, 1.0, rtol=0.0, atol=1e-12) else default_label

    def _scale_to_target_max(self, signal: np.ndarray) -> np.ndarray:
        if not self.btn_demod_scale_toggle.isChecked():
            return np.asarray(signal, dtype=float)

        target_max = float(self.spin_demod_target_max_amplitude.value())
        arr = np.asarray(signal, dtype=float)
        finite = np.isfinite(arr)
        if not np.any(finite):
            return signal

        current_max = float(np.max(np.abs(arr[finite])))
        if current_max <= 0:
            return signal

        return arr * (target_max / current_max)

    @staticmethod
    def _wrap_phase_to_pi(phase_rad: np.ndarray) -> np.ndarray:
        phase = np.asarray(phase_rad, dtype=float)
        return (phase + np.pi) % (2.0 * np.pi) - np.pi

    def _render_demodulation_from_cache(self) -> bool:
        payload = self._demod_cache_payload
        if not payload:
            return False

        mode = payload.get("mode")
        f0 = float(payload.get("f0", 0.0))
        scale = self._time_unit_scale()

        if mode == "lockin":
            times = np.asarray(payload.get("times", []), dtype=float)
            amplitude_raw = np.asarray(payload.get("amplitude", []), dtype=float)
            phase_derivative = np.asarray(
                payload.get("phase_derivative", payload.get("phase_rad", [])),
                dtype=float,
            )
            reconstructed_raw = np.asarray(payload.get("reconstructed", []), dtype=float)
            show_reconstructed = bool(payload.get("show_reconstructed", False))
            show_phase_separately = bool(payload.get("show_phase_separately", False))

            if amplitude_raw.size == 0:
                return False

            times_scaled = times / scale

            if show_phase_separately:
                amplitude = self._scale_to_target_max(amplitude_raw)
                self.demo_plot.set_pen(pg.mkPen("m", width=1.5))
                self.demo_plot.set_axis_labels(
                    bottom="Time",
                    left=self._demod_magnitude_axis_label("Magnitude"),
                    bottom_units=self._time_unit_label(),
                )
                self.demo_plot.set_dual_axis_data(
                    times_scaled,
                    amplitude,
                    phase_derivative,
                    right_label="Phase Derivative",
                    right_units="rad/s",
                    right_pen=pg.mkPen("g", width=1.4),
                    auto_range=True,
                )
                self.demo_plot.plot.setTitle(f"Lock-in Magnitude & Phase Derivative at {f0:.3f} Hz")
            elif show_reconstructed:
                reconstructed = self._scale_to_target_max(reconstructed_raw)
                self.demo_plot.set_pen(pg.mkPen("m", width=1.5))
                self.demo_plot.set_axis_labels(
                    bottom="Time",
                    left="Reconstructed Signal",
                    bottom_units=self._time_unit_label(),
                )
                self.demo_plot.set_data(times_scaled, reconstructed, auto_range=True)
                self.demo_plot.plot.setTitle(f"Lock-in Reconstructed Signal at {f0:.3f} Hz")
            else:
                amplitude = self._scale_to_target_max(amplitude_raw)
                self.demo_plot.set_pen(pg.mkPen("m", width=1.5))
                self.demo_plot.set_axis_labels(
                    bottom="Time",
                    left=self._demod_magnitude_axis_label("Amplitude"),
                    bottom_units=self._time_unit_label(),
                )
                self.demo_plot.set_data(times_scaled, amplitude, auto_range=True)
                self.demo_plot.plot.setTitle(f"Lock-in Demodulated Amplitude at {f0:.3f} Hz")

            return True

        return False

    def _clear_demodulation(self, invalidate_running: bool = False):
        if invalidate_running:
            self._demod_request_id += 1
        self._demod_cache_payload = None
        self.demo_plot.clear()
        self.demo_plot.plot.setTitle("Demodulation")

    def _demodulation_config(self) -> dict:
        return {
            "reference_frequency": self.demod_frequency_input.value_hz(),
            "lowpass_cutoff_hz": self.lockin_lowpass_input.value_hz(),
            "lowpass_order": int(self.spin_lockin_lowpass_order.value()),
            "use_iq": self.check_lockin_use_iq.isChecked(),
            "skip_transient": self.check_lockin_skip_transient.isChecked(),
            "show_reconstructed": self.check_lockin_reconstruct_phase.isChecked(),
            "show_phase_separately": self.check_lockin_show_phase_separately.isChecked(),
        }

    def _set_demod_controls_enabled(self, enabled: bool):
        controls = [
            self.demod_frequency_input,
            self.btn_demod_scale_toggle,
            self.spin_demod_target_max_amplitude,
            self.btn_use_fft_frequency,
            self.btn_update_demod,
            self.lockin_lowpass_input,
            self.spin_lockin_lowpass_order,
            self.check_lockin_use_iq,
            self.check_lockin_reconstruct_phase,
            self.check_lockin_show_phase_separately,
            self.check_lockin_skip_transient,
        ]
        for control in controls:
            control.setEnabled(enabled)
        if enabled:
            self._update_demod_scale_toggle_ui()
            self._update_lockin_reconstruction_ui()

    def _update_demodulation_plot(self):
        if self.data is None:
            self._clear_demodulation(invalidate_running=True)
            return

        if self._demod_thread is not None:
            self._demod_request_id += 1
            self.statusBar().showMessage("Lock-in demodulation is already running.", 2500)
            return

        self.selected_data = self._selected_data()
        if self.selected_data is None or self.selected_data.n_samples < 2:
            self._clear_demodulation(invalidate_running=True)
            return

        self._clear_demodulation()
        self._debug(f"Lock-in demodulation calculation on {self.selected_data.n_samples} full-resolution samples.")

        worker_data = SignalData(
            self.selected_data.time.copy(),
            self.selected_data.amplitude.copy(),
            sampling_rate=self.selected_data.sampling_rate,
        )
        self._demod_request_id += 1
        request_id = self._demod_request_id
        self._demod_worker = DemodulationWorker(request_id, worker_data, self._demodulation_config())
        self._demod_thread = QtCore.QThread(self)
        self._demod_worker.moveToThread(self._demod_thread)

        self._demod_thread.started.connect(self._demod_worker.run)
        self._demod_worker.finished.connect(self._on_demodulation_finished)
        self._demod_worker.failed.connect(self._on_demodulation_failed)
        self._demod_worker.finished.connect(self._demod_thread.quit)
        self._demod_worker.failed.connect(self._demod_thread.quit)
        self._demod_worker.finished.connect(self._demod_worker.deleteLater)
        self._demod_worker.failed.connect(self._demod_worker.deleteLater)
        self._demod_thread.finished.connect(self._demod_thread.deleteLater)
        self._demod_thread.finished.connect(self._on_demod_thread_finished)

        self._set_demod_controls_enabled(False)
        self.statusBar().showMessage("Lock-in demodulation running...", 3000)
        self._demod_thread.start()

    @QtCore.Slot(int, object)
    def _on_demodulation_finished(self, request_id: int, payload: dict | None):
        if request_id != self._demod_request_id:
            return
        if not payload:
            self._clear_demodulation()
            self.statusBar().showMessage("Lock-in demodulation returned no data.", 3000)
            return
        self._demod_cache_payload = payload
        self._render_demodulation_from_cache()
        self.statusBar().showMessage("Lock-in demodulation finished.", 3000)

    @QtCore.Slot(int, str)
    def _on_demodulation_failed(self, request_id: int, message: str):
        if request_id != self._demod_request_id:
            return
        self._clear_demodulation()
        QtWidgets.QMessageBox.critical(self, "Demodulation Error", message)
        self.statusBar().showMessage("Lock-in demodulation failed.", 5000)

    @QtCore.Slot()
    def _on_demod_thread_finished(self):
        self._demod_thread = None
        self._demod_worker = None
        self._set_demod_controls_enabled(True)

    def export_data(self):
        if self.tabs.currentWidget() == self.sweep_widget:
            self.sweep_widget.export_csv()
            return

        if self.selected_data is None or self.selected_data.n_samples == 0:
            QtWidgets.QMessageBox.information(self, "Export", "No selected data to export.")
            return

        file_path, selected_filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export processed data",
            "",
            "HDF5 (*.h5 *.hdf5);;CSV (*.csv);;JSON (*.json);;NumPy NPZ (*.npz)",
        )
        if not file_path:
            return

        try:
            ext = Path(file_path).suffix.lower()
            if not ext:
                if "hdf5" in selected_filter.lower() or "h5" in selected_filter.lower():
                    file_path += ".h5"
                elif "csv" in selected_filter.lower():
                    file_path += ".csv"
                elif "json" in selected_filter.lower():
                    file_path += ".json"
                elif "npz" in selected_filter.lower():
                    file_path += ".npz"

            ext = Path(file_path).suffix.lower()
            if ext in {".h5", ".hdf5"}:
                DataManager.save_hdf5(file_path, self.selected_data)
            elif ext == ".csv":
                DataManager.save_csv(file_path, self.selected_data)
            elif ext == ".json":
                DataManager.save_json(file_path, self.selected_data)
            elif ext == ".npz":
                DataManager.save_npz(file_path, self.selected_data)
            else:
                raise ValueError("Unsupported export format.")

            self.statusBar().showMessage(f"Exported data to {file_path}", 5000)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Export Error", str(exc))

    def export_graph(self):
        current = self.tabs.currentWidget()
        if current == self.sweep_widget:
            self.sweep_widget.export_graph()
            return

        if not isinstance(current, PlotPanel):
            return

        file_path, selected_filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export graph",
            "",
            "PNG Image (*.png);;SVG Image (*.svg)",
        )
        if not file_path:
            return

        try:
            ext = Path(file_path).suffix.lower()
            if not ext:
                if "png" in selected_filter.lower():
                    file_path += ".png"
                elif "svg" in selected_filter.lower():
                    file_path += ".svg"

            ext = Path(file_path).suffix.lower()
            if ext == ".png":
                exporter = pg.exporters.ImageExporter(current.plot.plotItem)
                exporter.export(file_path)
            elif ext == ".svg":
                exporter = pg.exporters.SVGExporter(current.plot.plotItem)
                exporter.export(file_path)
            else:
                raise ValueError("Unsupported graph export format.")

            self.statusBar().showMessage(f"Exported graph to {file_path}", 5000)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Export Error", str(exc))

    def showEvent(self, event: QtGui.QShowEvent):
        self._wheel_value_guard.install()
        super().showEvent(event)
        if self.combo_scope_resource.count() == 0:
            self._refresh_scope_resources()

    def closeEvent(self, event: QtGui.QCloseEvent):
        if self._text_import_worker is not None:
            self._text_import_worker.requestInterruption()
            self.statusBar().showMessage("File import is stopping. Close again after it has stopped.")
            event.ignore()
            return
        if not self.rf_capture_widget.shutdown():
            self.statusBar().showMessage("RF acquisition is stopping. Close again after it has stopped.")
            event.ignore()
            return
        playback_stopped = self.playback_widget.shutdown()
        if self._tec_shutdown_worker is not None:
            self.statusBar().showMessage("Waiting for TEC output OFF verification before closing.")
            event.ignore()
            return
        if not self.tec_sine_widget.shutdown():
            self.statusBar().showMessage("TEC sine / meter is stopping. Close again after instrument communication has stopped.")
            event.ignore()
            return
        if not self.tec_pid_widget.shutdown():
            self.statusBar().showMessage("TEC PID is stopping. Close again after the acquisition has stopped.")
            event.ignore()
            return
        if not self.tec207l_widget.shutdown():
            self.statusBar().showMessage("TEC207L tasks are stopping. Close again when they have finished.")
            event.ignore()
            return
        if not self.recording_widget.shutdown():
            self.statusBar().showMessage("Recording analysis is stopping. Close again when it has finished.")
            event.ignore()
            return
        if not playback_stopped:
            self.statusBar().showMessage("Capture playback is finishing a file read. Close again once it finishes.")
            event.ignore()
            return
        if self._scope_logging_active:
            self._stop_scope_logging()
        if self._scope_thread is not None:
            if self._scope_worker is not None:
                self._scope_worker.cancel()
            QtWidgets.QMessageBox.information(
                self,
                "Oscilloscope Acquisition",
                "The current oscilloscope capture is stopping. Close the "
                "application again after it has stopped.",
            )
            event.ignore()
            return
        if not self.sweep_widget.shutdown():
            QtWidgets.QMessageBox.information(
                self,
                "Instrument Operation",
                "The active sweep is stopping, or an AFG upload is still finishing. "
                "Close the application again after the instrument operation has ended.",
            )
            event.ignore()
            return
        try:
            save_configuration(self, self.config_path)
        except Exception as exc:
            logging.getLogger("scope_recording").exception("Could not save GUI configuration")
            QtWidgets.QMessageBox.warning(self, "Configuration", f"Could not save settings to {self.config_path}: {exc}")
        super().closeEvent(event)
        if event.isAccepted():
            self._wheel_value_guard.uninstall()
