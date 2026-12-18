import sys
import os
import getpass
import pickle
import copy
import shutil
import time
import tempfile
import cv2
import numpy as np

from PyQt6 import QtWidgets, QtCore, QtGui
from PyQt6.QtWidgets import (
    QMainWindow, QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QSlider, QMessageBox, QSizePolicy,
    QCheckBox, QRadioButton, QButtonGroup, QProgressBar, QDoubleSpinBox,
    QInputDialog, QDialog, QDialogButtonBox, QPlainTextEdit, QScrollArea,
    QComboBox, QTabWidget,
)
from PyQt6.QtCore import Qt, QTimer

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt import NavigationToolbar2QT as NavigationToolbar
from matplotlib.widgets import SpanSelector, Slider
from scipy import signal
from scipy.interpolate import interp1d

from pathlib import Path

try:
    from preprocess_pipeline.shared import paths
except ModuleNotFoundError:
    # Allow direct execution from this standalone checkout.
    _lab_pipeline_src = Path(__file__).resolve().parents[1] / "lab_pipeline" / "src"
    if _lab_pipeline_src.is_dir() and str(_lab_pipeline_src) not in sys.path:
        sys.path.insert(0, str(_lab_pipeline_src))
    from preprocess_pipeline.shared import paths
from sleep_score import (
    run_sleep_scoring,
    score_from_epoch_features,
    build_epoch_feature_dict,
    build_locomotion_epoch_mask,
    detect_broadband_artifact_epoch_mask,
    DEFAULT_DELTA_BAND,
    DEFAULT_THETA_BAND,
    DEFAULT_LOW_FREQ_MAX_HZ,
    DEFAULT_LOCOMOTION_THRESHOLD,
    DEFAULT_MIN_SLEEP_STATE_SEC,
    DEFAULT_USER_ID,
    DEFAULT_EXP_ID,
    compute_shared_low_freq_pca_group,
    estimate_thresholds_from_epoch_features,
    STATE_ACTIVE_WAKE,
    STATE_QUIET_WAKE,
    STATE_NREM,
    STATE_REM,
    STATE_UNASSIGNED,
)
from pupil_sleep_classifier import (
    build_pupil_calibration,
    classify_pupil_sleep,
    classify_pupil_only,
    combine_pupil_radius,
    assign_radius_bands,
    apply_radius_cutoffs,
    apply_rem_threshold,
    apply_state_cutoffs,
    combine_epoch_states,
    apply_epoch_review_decisions,
    PUPIL_ACTIVE_WAKE,
    PUPIL_QUIET_WAKE,
    PUPIL_NREM,
    PUPIL_REM,
)


# -----------------------------
# Robust draggable threshold line
# -----------------------------
class DraggableHLine:
    """
    Robust draggable horizontal line using explicit proximity detection.
    - Creates axhline internally.
    - Binds to a single figure canvas.
    - No picking, no widgetlock, no toolbar logic.
    """

    def __init__(
        self,
        ax,
        y0,
        color="r",
        linestyle="--",
        linewidth=1.5,
        tolerance_px=6,
        on_changed=None,
        is_enabled_fn=None,
    ):
        self.ax = ax
        self.canvas = ax.figure.canvas
        self.on_changed = on_changed
        self.tolerance_px = tolerance_px
        self.is_enabled_fn = is_enabled_fn

        self.line = ax.axhline(
            y0,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            zorder=10,
        )

        self._dragging = False

        self.cid_press = self.canvas.mpl_connect("button_press_event", self._on_press)
        self.cid_motion = self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.cid_release = self.canvas.mpl_connect("button_release_event", self._on_release)

    def disconnect(self):
        for cid in [self.cid_press, self.cid_motion, self.cid_release]:
            try:
                self.canvas.mpl_disconnect(cid)
            except Exception:
                pass
        try:
            self.line.remove()
        except Exception:
            pass

    def get_y(self):
        return float(self.line.get_ydata()[0])

    def set_y(self, y, trigger_callback=True):
        self.line.set_ydata([y, y])
        if trigger_callback and self.on_changed is not None:
            self.on_changed(float(y))
        self.canvas.draw_idle()

    def _enabled(self):
        if self.is_enabled_fn is None:
            return True
        try:
            return bool(self.is_enabled_fn())
        except Exception:
            return True

    def _is_near_line(self, event):
        if event.inaxes is not self.ax:
            return False
        if event.ydata is None:
            return False

        y_line = self.get_y()
        x_dummy = 0.0

        p_event = self.ax.transData.transform((x_dummy, event.ydata))
        p_line = self.ax.transData.transform((x_dummy, y_line))
        dy = abs(p_event[1] - p_line[1])

        return dy <= self.tolerance_px

    def _on_press(self, event):
        if not self._enabled():
            return
        if event.button != 1:
            return
        if self._is_near_line(event):
            self._dragging = True

    def _on_motion(self, event):
        if not self._enabled():
            return
        if not self._dragging:
            return
        if event.inaxes is not self.ax:
            return
        if event.ydata is None:
            return
        self.set_y(event.ydata, trigger_callback=True)

    def _on_release(self, event):
        self._dragging = False


class DraggableVLine:
    """
    Robust draggable vertical line using explicit proximity detection.
    - Creates axvline internally for every supplied axis.
    - Binds to the shared figure canvas.
    - No picking, no widgetlock, no toolbar logic.
    """

    def __init__(
        self,
        axes,
        x0,
        color="r",
        linestyle="--",
        linewidth=1.5,
        tolerance_px=6,
        on_changed=None,
        is_enabled_fn=None,
    ):
        self.axes = list(axes) if axes else []
        self.canvas = None
        if self.axes:
            self.canvas = self.axes[0].figure.canvas
        self.on_changed = on_changed
        self.tolerance_px = tolerance_px
        self.is_enabled_fn = is_enabled_fn

        self.lines = []
        for ax in self.axes:
            line = ax.axvline(
                x0,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                zorder=10,
            )
            self.lines.append(line)

        self._dragging = False

        self.cid_press = None
        self.cid_motion = None
        self.cid_release = None
        if self.canvas is not None:
            self.cid_press = self.canvas.mpl_connect("button_press_event", self._on_press)
            self.cid_motion = self.canvas.mpl_connect("motion_notify_event", self._on_motion)
            self.cid_release = self.canvas.mpl_connect("button_release_event", self._on_release)

    def disconnect(self):
        for cid in [self.cid_press, self.cid_motion, self.cid_release]:
            try:
                if cid is not None:
                    self.canvas.mpl_disconnect(cid)
            except Exception:
                pass
        for line in self.lines:
            try:
                line.remove()
            except Exception:
                pass
        self.lines = []

    def get_x(self):
        if not self.lines:
            return 0.0
        return float(self.lines[0].get_xdata()[0])

    def set_x(self, x, trigger_callback=True):
        for line in self.lines:
            line.set_xdata([x, x])
        if trigger_callback and self.on_changed is not None:
            self.on_changed(float(x))
        if self.canvas is not None:
            self.canvas.draw_idle()

    def _enabled(self):
        if self.is_enabled_fn is None:
            return True
        try:
            return bool(self.is_enabled_fn())
        except Exception:
            return True

    def _is_near_line(self, event):
        if event.inaxes not in self.axes:
            return False
        if event.xdata is None:
            return False

        x_line = self.get_x()
        trans = event.inaxes.transData
        p_event = trans.transform((event.xdata, 0.0))
        p_line = trans.transform((x_line, 0.0))
        dx = abs(p_event[0] - p_line[0])
        return dx <= self.tolerance_px

    def _on_press(self, event):
        if not self._enabled():
            return
        if event.button != 1:
            return
        if self._is_near_line(event):
            self._dragging = True

    def _on_motion(self, event):
        if not self._enabled():
            return
        if not self._dragging:
            return
        if event.inaxes not in self.axes:
            return
        if event.xdata is None:
            return
        self.set_x(event.xdata, trigger_callback=True)

    def _on_release(self, event):
        self._dragging = False


class VideoDisplayLabel(QLabel):
    def __init__(self, eye_key, on_double_click=None, parent=None):
        super().__init__(parent)
        self.eye_key = eye_key
        self.on_double_click = on_double_click

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and callable(self.on_double_click):
            self.on_double_click(self.eye_key)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class CropSelectLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setMouseTracking(True)
        self._origin = None
        self._rubber_band = QtWidgets.QRubberBand(QtWidgets.QRubberBand.Shape.Rectangle, self)
        self._selection = QtCore.QRect()

    def _update_selection(self, position):
        if self._origin is None:
            return
        selection = QtCore.QRect(self._origin, position).normalized()
        self._selection = selection
        if selection.width() > 0 and selection.height() > 0:
            self._rubber_band.setGeometry(selection)
            self._rubber_band.show()
        else:
            self._rubber_band.hide()

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        self._origin = event.position().toPoint()
        self._selection = QtCore.QRect()
        self._rubber_band.hide()
        event.accept()

    def mouseMoveEvent(self, event):
        if self._origin is None:
            return super().mouseMoveEvent(event)
        self._update_selection(event.position().toPoint())
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._origin is not None:
            self._update_selection(event.position().toPoint())
            self._origin = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def selected_rect(self):
        return self._selection.normalized()


class VideoCropDialog(QDialog):
    def __init__(self, frame_rgb, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select Eye Zoom Region")
        self._selected_rect = None

        h, w, _ = frame_rgb.shape
        qimg = QtGui.QImage(frame_rgb.data, w, h, frame_rgb.strides[0], QtGui.QImage.Format.Format_RGB888)
        pixmap = QtGui.QPixmap.fromImage(qimg.copy())

        layout = QVBoxLayout(self)
        self.image_label = CropSelectLabel(self)
        self.image_label.setPixmap(pixmap)
        self.image_label.setFixedSize(pixmap.size())
        layout.addWidget(self.image_label)

        hint = QLabel("Drag a rectangle, then press OK.")
        layout.addWidget(hint)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_accept(self):
        rect = self.image_label.selected_rect()
        if rect.width() < 2 or rect.height() < 2:
            QMessageBox.warning(self, "Selection required", "Select a non-empty zoom region.")
            return
        self._selected_rect = rect
        self.accept()

    def selected_rect(self):
        if self._selected_rect is None:
            return None
        return (
            int(self._selected_rect.x()),
            int(self._selected_rect.y()),
            int(self._selected_rect.width()),
            int(self._selected_rect.height()),
        )


class ScoringProgressDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Sleep scoring")
        self.setModal(True)
        layout = QVBoxLayout()
        self.statusLabel = QLabel("Starting…")
        self.progressBar = QProgressBar()
        self.progressBar.setRange(0, 100)
        layout.addWidget(self.statusLabel)
        layout.addWidget(self.progressBar)
        self.setLayout(layout)
        self.resize(360, 120)

    def update_progress(self, fraction, message):
        try:
            frac = float(fraction)
        except Exception:
            frac = 0.0
        frac = min(max(frac, 0.0), 1.0)
        self.statusLabel.setText(str(message))
        self.progressBar.setValue(int(round(frac * 100)))
        QApplication.processEvents()


class ClipboardSafeLineEdit(QLineEdit):
    """
    Prevent deleted/replaced text from lingering in X11 PRIMARY selection.
    """

    def _clear_primary_selection(self):
        clipboard = QApplication.clipboard()
        if clipboard is None:
            return
        try:
            clipboard.clear(mode=QtGui.QClipboard.Mode.Selection)
        except Exception:
            pass

    def keyPressEvent(self, event):
        had_selection = self.hasSelectedText()
        key = event.key()
        replacing_selection = bool(had_selection and event.text())
        deleting = key in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete)
        cutting = event.matches(QtGui.QKeySequence.StandardKey.Cut)
        super().keyPressEvent(event)
        if deleting or cutting or replacing_selection:
            self._clear_primary_selection()


class ThresholdHistogramDialog(QtWidgets.QDialog):
    METRIC_CONFIG = [
        ("emg", "EMG RMS mean", "emg_rms_mean_by_epoch", "emg_rms_threshold", "tab:blue"),
        ("low_freq", "Low-frequency power", "low_freq_power_smoothed", "low_freq_threshold", "tab:orange"),
        ("ratio", "Smoothed θ ratio", "theta_delta_ratio_smoothed", "theta_delta_ratio_threshold", "tab:green"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.app = parent
        self.setWindowTitle("Threshold distributions")
        self.setMinimumSize(580, 720)
        layout = QVBoxLayout()
        layout.setContentsMargins(8, 8, 8, 8)
        self.setLayout(layout)
        group_label = QLabel("Distribution Exp IDs (comma or newline separated):")
        layout.addWidget(group_label)
        self.group_ids_edit = QPlainTextEdit()
        self.group_ids_edit.setPlaceholderText("2025-06-12_01_MOUSE, 2025-06-12_02_MOUSE")
        self.group_ids_edit.setFixedHeight(52)
        layout.addWidget(self.group_ids_edit)
        group_controls = QHBoxLayout()
        self.calculate_group_button = QPushButton("Calculate shared group features")
        self.calculate_group_button.clicked.connect(self.calculate_group_features)
        group_controls.addWidget(self.calculate_group_button)
        self.use_group_check = QCheckBox("Use grouped distributions")
        self.use_group_check.setEnabled(False)
        self.use_group_check.toggled.connect(self._on_group_toggled)
        group_controls.addWidget(self.use_group_check)
        self.estimate_group_button = QPushButton("Estimate group thresholds")
        self.estimate_group_button.setEnabled(False)
        self.estimate_group_button.clicked.connect(self.estimate_group_thresholds)
        group_controls.addWidget(self.estimate_group_button)
        self.apply_group_button = QPushButton("Apply and save to all selected")
        self.apply_group_button.setEnabled(False)
        self.apply_group_button.clicked.connect(self.apply_group_features)
        group_controls.addWidget(self.apply_group_button)
        layout.addLayout(group_controls)
        self.group_status = QLabel("Current experiment only")
        self.group_status.setStyleSheet("color: gray;")
        layout.addWidget(self.group_status)
        self.exclude_locomotion_check = QCheckBox("Exclude locomotion epochs")
        self.exclude_locomotion_check.toggled.connect(
            self._on_distribution_locomotion_toggled
        )
        layout.addWidget(self.exclude_locomotion_check)
        self.exclude_broadband_check = QCheckBox("Exclude broadband artifact epochs")
        self.exclude_broadband_check.toggled.connect(self._on_distribution_broadband_toggled)
        layout.addWidget(self.exclude_broadband_check)
        self.figure = Figure(figsize=(6, 8))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)
        self._threshold_lines = {}
        self._threshold_texts = {}
        self._group_result = None
        self._group_ids = []
        self._last_refreshed_exp_id = ""
        if hasattr(self.app, "excludeLocomotionCheck"):
            self.app.excludeLocomotionCheck.toggled.connect(self._on_external_mask_changed)
        self._config_by_metric = {
            metric: (label, data_attr, thr_attr, color)
            for metric, label, data_attr, thr_attr, color in self.METRIC_CONFIG
        }

    def refresh(self):
        if not getattr(self.app, "loaded", False):
            return
        current_id = str(getattr(self.app, "expID", "")).strip()
        current_text = self.group_ids_edit.toPlainText().strip()
        experiment_changed = bool(
            current_id
            and self._last_refreshed_exp_id
            and current_id != self._last_refreshed_exp_id
        )
        if experiment_changed:
            # Group IDs/results belong to the previously loaded experiment.
            # Do not carry them into a new load in the same GUI session.
            self._group_result = None
            self._group_ids = []
            self.use_group_check.blockSignals(True)
            self.use_group_check.setChecked(False)
            self.use_group_check.blockSignals(False)
            self.use_group_check.setEnabled(False)
            self.estimate_group_button.setEnabled(False)
            self.apply_group_button.setEnabled(False)
            self.group_status.setText("Current experiment only")
            self.group_ids_edit.setPlainText(current_id)
        elif current_id and (not current_text or current_text == self._last_refreshed_exp_id):
            self.group_ids_edit.setPlainText(current_id)
        self._last_refreshed_exp_id = current_id
        self.sync_locomotion_checkbox()
        self._disconnect_lines()
        self.figure.clf()
        axes = self.figure.subplots(len(self.METRIC_CONFIG), 1, sharex=False)
        if isinstance(axes, np.ndarray):
            axes = axes.flatten().tolist()
        elif not isinstance(axes, list):
            axes = [axes]

        for ax, (metric, label, data_attr, thr_attr, color) in zip(axes, self.METRIC_CONFIG):
            ax.clear()
            arr = self._distribution_values(metric, data_attr)
            finite = arr[np.isfinite(arr)]
            if finite.size > 0:
                bins = self._choose_bins(finite.size)
                ax.hist(
                    finite,
                    bins=bins,
                    color=color,
                    edgecolor="k",
                    linewidth=0.4,
                    alpha=0.65,
                )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No finite data",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="gray",
                )

            threshold = self._current_threshold_value(metric)
            line = DraggableVLine(
                [ax],
                threshold,
                color=color,
                linestyle="--",
                linewidth=1.5,
                tolerance_px=8,
                on_changed=lambda val, mk=metric: self._on_line_changed(mk, val),
            )
            self._threshold_lines[metric] = line
            txt = ax.text(
                0.98,
                0.95,
                f"thr={threshold:.2f}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8,
            )
            self._threshold_texts[metric] = txt
            ax.set_title(label, fontsize=10)
            ax.set_ylabel("Count", fontsize=8)
            ax.grid(True, linestyle=":", alpha=0.4)
            self._extend_xlim(ax, finite, threshold)

        self.figure.tight_layout(pad=1.0)
        # Draw synchronously because this dialog is refreshed before it is
        # shown; relying only on draw_idle can leave the new contents blank
        # until another window event (such as moving the dialog) occurs.
        self.canvas.draw()

    def sync_locomotion_checkbox(self):
        checked = bool(getattr(self.app, "exclude_locomotion_epochs", False))
        self.exclude_locomotion_check.blockSignals(True)
        self.exclude_locomotion_check.setChecked(checked)
        self.exclude_locomotion_check.blockSignals(False)
        self.exclude_broadband_check.blockSignals(True)
        self.exclude_broadband_check.setChecked(bool(getattr(self.app, "exclude_broadband_artifacts", False)))
        self.exclude_broadband_check.blockSignals(False)

    def _on_distribution_locomotion_toggled(self, checked):
        main_check = getattr(self.app, "excludeLocomotionCheck", None)
        if main_check is not None and main_check.isChecked() != bool(checked):
            main_check.setChecked(bool(checked))
            return
        handler = getattr(self.app, "_on_locomotion_mask_toggled", None)
        if handler is not None:
            handler(bool(checked))

    def _on_distribution_broadband_toggled(self, checked):
        main_check = getattr(self.app, "excludeBroadbandArtifactCheck", None)
        if main_check is not None and main_check.isChecked() != bool(checked):
            main_check.setChecked(bool(checked))
            return
        handler = getattr(self.app, "_on_broadband_artifact_toggled", None)
        if handler is not None:
            handler(bool(checked))

    def _distribution_values(self, metric_key, data_attr):
        if self.use_group_check.isChecked() and self._group_result is not None:
            if metric_key == "low_freq":
                return np.asarray(self._group_result["pooled_low_freq_power_smoothed"], dtype=float)
            feature_key = {
                "emg": "emg_rms_mean",
                "ratio": "theta_delta_ratio_smoothed",
            }.get(metric_key)
            if feature_key is not None:
                values = []
                for item in self._group_result["source_states"]:
                    features = item.get("epoch_features", {})
                    current = np.asarray(features.get(feature_key, []), dtype=float).copy()
                    if self.app.exclude_locomotion_epochs or self.app.exclude_broadband_artifacts:
                        moving = (build_locomotion_epoch_mask(features, self.app.locomotion_threshold)
                                  if self.app.exclude_locomotion_epochs else
                                  np.asarray(features.get("broadband_artifact_mask", []), dtype=bool))
                        if moving.size == current.size:
                            current[moving] = np.nan
                    values.append(current)
                if values:
                    return np.concatenate(values)
        return self.app._threshold_distribution_values(data_attr)

    def _parse_group_ids(self):
        raw = self.group_ids_edit.toPlainText().replace(",", "\n")
        ids = []
        duplicates = []
        for value in raw.splitlines():
            exp_id = value.strip()
            if not exp_id:
                continue
            if exp_id in ids and exp_id not in duplicates:
                duplicates.append(exp_id)
            elif exp_id not in ids:
                ids.append(exp_id)
        if duplicates:
            raise ValueError(
                "The following ExpID(s) were entered more than once: "
                + ", ".join(duplicates)
            )
        current_id = str(getattr(self.app, "expID", "")).strip()
        if current_id and current_id not in ids:
            ids.insert(0, current_id)
        if not ids:
            raise ValueError("enter at least one ExpID")
        date_groups = {}
        for exp_id in ids:
            date_prefix = exp_id.split("_", 1)[0]
            date_groups.setdefault(date_prefix, []).append(exp_id)
        if len(date_groups) != 1:
            details = "; ".join(
                f"{date}: {', '.join(group)}"
                for date, group in sorted(date_groups.items())
            )
            raise ValueError(
                "ExpIDs from different days cannot be combined. " + details
            )
        return ids

    def _load_group_states(self, exp_ids):
        states = []
        reference = self.app.loaded_sleep_state
        for exp_id in exp_ids:
            _, _, _, processed, _ = paths.find_paths(self.app.userID, exp_id)
            path = os.path.join(processed, "sleep_score", self.app._sleep_state_basename())
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{exp_id}: {os.path.basename(path)} not found")
            with open(path, "rb") as handle:
                state = pickle.load(handle)
            ok, error = self.app._validate_sleep_state_dict(state, path)
            if not ok:
                raise ValueError(error)
            for field in ("delta_band", "theta_band", "low_freq_max_hz"):
                if field in reference and field in state:
                    left = np.asarray(reference[field], dtype=float)
                    right = np.asarray(state[field], dtype=float)
                    if left.shape != right.shape or not np.allclose(left, right):
                        raise ValueError(f"{exp_id}: incompatible {field}")
            states.append({"exp_id": exp_id, "path": path, "state": state})
        return states

    def calculate_group_features(self):
        try:
            exp_ids = self._parse_group_ids()
            source_states = self._load_group_states(exp_ids)
            result = compute_shared_low_freq_pca_group(
                self.app.userID,
                exp_ids,
                low_freq_max_hz=float(self.app.low_freq_max_hz),
                locomotion_threshold=float(self.app.locomotion_threshold),
                exclude_locomotion_epochs=bool(self.app.exclude_locomotion_epochs),
                exclude_broadband_artifacts=bool(self.app.exclude_broadband_artifacts),
                simulated_npz=self.app._simulation_npz_path(),
                progress_callback=self._group_progress,
            )
            result["source_states"] = [item["state"] for item in source_states]
            result["source_paths"] = [item["path"] for item in source_states]
            self._group_result = result
            self._group_ids = exp_ids
            self.use_group_check.setEnabled(True)
            self.use_group_check.setChecked(True)
            self.estimate_group_button.setEnabled(True)
            self.apply_group_button.setEnabled(True)
            self.estimate_group_thresholds()
            self.group_status.setText(f"Shared PCA ready for {len(exp_ids)} ExpIDs")
            self.refresh()
        except Exception as exc:
            self._group_result = None
            self.use_group_check.setChecked(False)
            self.use_group_check.setEnabled(False)
            self.estimate_group_button.setEnabled(False)
            self.apply_group_button.setEnabled(False)
            self.group_status.setText(f"Group error: {exc}")

    def _group_progress(self, _fraction, message):
        self.group_status.setText(str(message))
        QApplication.processEvents()

    def _on_group_toggled(self, checked):
        if checked and self._group_result is None:
            self.use_group_check.setChecked(False)
            return
        self.refresh()

    def _on_external_mask_changed(self, _checked):
        if self._group_result is not None and self.isVisible():
            self.calculate_group_features()

    def estimate_group_thresholds(self):
        if self._group_result is None:
            return
        emg_values = []
        ratio_values = []
        for source in self._group_result["source_states"]:
            features = source.get("epoch_features", {})
            emg = np.asarray(features.get("emg_rms_mean", []), dtype=float).copy()
            ratio = np.asarray(features.get("theta_delta_ratio_smoothed", []), dtype=float).copy()
            if self.app.exclude_locomotion_epochs or self.app.exclude_broadband_artifacts:
                moving = (build_locomotion_epoch_mask(features, self.app.locomotion_threshold)
                          if self.app.exclude_locomotion_epochs else
                          np.asarray(features.get("broadband_artifact_mask", []), dtype=bool))
                if moving.size == emg.size:
                    emg[moving] = np.nan
                if moving.size == ratio.size:
                    ratio[moving] = np.nan
            emg_values.append(emg)
            ratio_values.append(ratio)
        pooled = {
            "emg_rms_mean": np.concatenate(emg_values) if emg_values else np.array([]),
            "theta_delta_ratio_smoothed": np.concatenate(ratio_values) if ratio_values else np.array([]),
            "low_freq_power_smoothed": np.asarray(
                self._group_result["pooled_low_freq_power_smoothed"], dtype=float
            ),
        }
        estimated = estimate_thresholds_from_epoch_features(
            pooled,
            default_locomotion_threshold=float(self.app.locomotion_threshold),
            exclude_locomotion_epochs=False,
        )
        for attr, key in (
            ("emg_rms_threshold", "emg_rms_threshold"),
            ("low_freq_threshold", "low_freq_threshold"),
            ("theta_delta_ratio_threshold", "theta_ratio_threshold"),
        ):
            value = estimated.get(key, np.nan)
            if np.isfinite(value):
                setattr(self.app, attr, float(value))
        self.app.delta_power_threshold = float(self.app.low_freq_threshold)
        self.app._rebuild_threshold_widgets_for_current_values()
        self.app._sync_threshold_widgets_to_values()
        self.app.rerun_classification()
        self.group_status.setText("Estimated thresholds from the grouped distribution")
        self.refresh()

    def apply_group_features(self):
        if self._group_result is None:
            return
        try:
            self.app.apply_group_result(self._group_result, self._group_ids)
            self.group_status.setText(f"Applied and saved to {len(self._group_ids)} ExpIDs")
        except Exception as exc:
            QMessageBox.critical(self, "Group save error", str(exc))

    def sync_thresholds(self):
        if not self._threshold_lines:
            return
        for metric, line in self._threshold_lines.items():
            if line is None:
                continue
            value = self._current_threshold_value(metric)
            line.set_x(value, trigger_callback=False)
            text = self._threshold_texts.get(metric)
            if text is not None:
                text.set_text(f"thr={value:.2f}")
        self.canvas.draw_idle()

    def update_metric_text(self, metric_key, value):
        text = self._threshold_texts.get(metric_key)
        if text is not None:
            text.set_text(f"thr={value:.2f}")
            self.canvas.draw_idle()

    def _on_line_changed(self, metric_key, value):
        if not hasattr(self.app, "_apply_threshold_from_histogram"):
            return
        self.app._apply_threshold_from_histogram(metric_key, value)

    def _disconnect_lines(self):
        for line in self._threshold_lines.values():
            try:
                line.disconnect()
            except Exception:
                pass
        self._threshold_lines.clear()
        self._threshold_texts.clear()

    def _choose_bins(self, count):
        return max(12, min(80, int(np.sqrt(count) * 2)))

    def _current_threshold_value(self, metric_key):
        config = self._config_by_metric.get(metric_key)
        if config is None:
            return 0.0
        _, data_attr, thr_attr, _ = config
        threshold = getattr(self.app, thr_attr, np.nan)
        if np.isfinite(threshold):
            return float(threshold)
        arr = self.app._threshold_distribution_values(data_attr)
        finite = arr[np.isfinite(arr)]
        if finite.size > 0:
            return float(np.nanmedian(finite))
        return 0.0

    def _extend_xlim(self, ax, data, threshold):
        if data.size == 0:
            return
        lo, hi = ax.get_xlim()
        span = max(hi - lo, 1e-6)
        if threshold < lo:
            lo = threshold - 0.05 * span
        elif threshold > hi:
            hi = threshold + 0.05 * span
        ax.set_xlim(lo, hi)



class PupilVideoReviewWindow(QtWidgets.QDialog):
    """Detached left/right eye-video viewer for pupil-bout review."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.app = parent
        self.setWindowTitle("Pupil video review")
        self.setMinimumSize(1000, 620)
        self.exp_id = ""
        self.eye_times = np.array([], dtype=float)
        self.left = {}
        self.right = {}
        self.left_cap = None
        self.right_cap = None
        self.selection_start = 0.0
        self.selection_end = 0.0
        self.current_time = 0.0
        self.playing = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._advance)
        layout = QVBoxLayout(self)
        self.status = QLabel("Select a pupil bout to inspect it here.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        video_row = QHBoxLayout()
        self.left_label = QLabel("Left eye")
        self.right_label = QLabel("Right eye")
        for label in (self.left_label, self.right_label):
            label.setMinimumSize(450, 400)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet("background: black; color: white;")
            video_row.addWidget(label)
        layout.addLayout(video_row)
        controls = QHBoxLayout()
        for text, callback in (("−5 s", lambda: self._seek(-5.0)), ("Play selection", self._toggle_play), ("Pause", self._stop), ("+5 s", lambda: self._seek(5.0))):
            button = QPushButton(text)
            button.clicked.connect(callback)
            controls.addWidget(button)
        controls.addStretch(1)
        layout.addLayout(controls)

    def closeEvent(self, event):
        self._stop()
        for cap in (self.left_cap, self.right_cap):
            if cap is not None:
                cap.release()
        self.left_cap = self.right_cap = None
        super().closeEvent(event)

    def _load(self, exp_id):
        if str(exp_id) == self.exp_id and self.left_cap is not None:
            return True
        for cap in (self.left_cap, self.right_cap):
            if cap is not None:
                cap.release()
        self.left_cap = self.right_cap = None
        try:
            assets = self.app._load_pupil_video_assets(exp_id)
            self.exp_id = str(exp_id)
            self.eye_times = assets["eye_times"]
            self.left = assets["left"]
            self.right = assets["right"]
            self.left_cap = cv2.VideoCapture(assets["left_video"])
            self.right_cap = cv2.VideoCapture(assets["right_video"])
            if not self.left_cap.isOpened() or not self.right_cap.isOpened():
                raise IOError("one or both eye videos could not be opened")
            return True
        except Exception as exc:
            self.status.setText(f"Could not load {exp_id}: {exc}")
            self.show()
            self.raise_()
            self.activateWindow()
            return False

    @staticmethod
    def _frame(cap, index, eyedat):
        if cap is None or not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)[:, :, 0]
        p70 = np.percentile(frame, 70)
        frame[frame >= p70] = p70
        lo, hi = float(np.min(frame)), float(np.max(frame))
        if hi > lo:
            frame = (frame - lo) / (hi - lo) * 255.0
        frame = np.stack((frame,) * 3, axis=-1).astype(np.uint8)
        try:
            x = float(np.asarray(eyedat.get("x", []))[index])
            y = float(np.asarray(eyedat.get("y", []))[index])
            radius = float(np.asarray(eyedat.get("radius", []))[index])
            if np.isfinite(x) and np.isfinite(y) and np.isfinite(radius):
                cv2.circle(frame, (int(x), int(y)), max(1, int(radius)), (255, 0, 0), 2)
        except Exception:
            pass
        return frame

    def _show_frame(self):
        if self.eye_times.size == 0:
            return
        index = int(np.argmin(np.abs(self.eye_times - self.current_time)))
        for label, cap, eyedat in ((self.left_label, self.left_cap, self.left), (self.right_label, self.right_cap, self.right)):
            frame = self._frame(cap, index, eyedat)
            if frame is None:
                label.setText("Video frame unavailable")
                continue
            height, width = frame.shape[:2]
            image = QtGui.QImage(frame.data, width, height, frame.strides[0], QtGui.QImage.Format.Format_RGB888).copy()
            label.setPixmap(QtGui.QPixmap.fromImage(image).scaled(label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        self.status.setText(f"ExpID: {self.exp_id} | Time: {self.current_time:.2f} s | Selection: {self.selection_start:.2f}–{self.selection_end:.2f} s")

    def select_bout(self, exp_id, start_time, end_time):
        if not self._load(exp_id):
            return
        self.selection_start = float(start_time)
        self.selection_end = max(float(end_time), self.selection_start + 0.1)
        self.current_time = self.selection_start
        self._stop()
        self._show_frame()
        self.show()
        self.raise_()
        self.activateWindow()

    def _seek(self, delta):
        if self.eye_times.size:
            self.current_time = float(np.clip(self.current_time + delta, self.eye_times[0], self.eye_times[-1]))
            self._show_frame()

    def _toggle_play(self):
        if self.playing:
            self._stop()
        else:
            self.playing = True
            self.timer.start(100)

    def _stop(self):
        self.playing = False
        self.timer.stop()

    def _advance(self):
        if not self.eye_times.size:
            self._stop()
            return
        self.current_time += 0.1
        if self.current_time > self.selection_end:
            self._stop()
            self.current_time = self.selection_start
        self._show_frame()

class PupilAddonReviewDialog(QtWidgets.QDialog):
    """Compact pooled pupil-threshold calibration window."""

    BAND_LABELS = ("small", "medium", "large", "extra-large")
    BAND_COLORS = ("#355CDE", "#F0A202", "#E56B1F", "#C62828")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.app = parent
        self.setWindowTitle("Pupil calibration")
        self.setMinimumSize(0, 0)
        self._updating = False
        self._drag_kind = None
        self._selected_cutoff_index = 0
        self._records = []
        self._current_record = None
        self._preview_cutoffs = np.array([], dtype=float)
        self._applied_cutoffs = np.array([], dtype=float)
        self._example_cache = {}

        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Selected ExpID:"))
        self.exp_combo = QComboBox()
        # Changing ExpID updates the trace/examples without resetting the
        # currently previewed pooled cut-offs.
        self.exp_combo.currentIndexChanged.connect(lambda: self.refresh(update_thresholds=False))
        top.addWidget(self.exp_combo, 1)
        self.previous_exp_button = QPushButton("Previous")
        self.previous_exp_button.clicked.connect(lambda: self._move_exp(-1))
        top.addWidget(self.previous_exp_button)
        self.next_exp_button = QPushButton("Next")
        self.next_exp_button.clicked.connect(lambda: self._move_exp(1))
        top.addWidget(self.next_exp_button)
        layout.addLayout(top)

        threshold_row = QHBoxLayout()
        threshold_row.addWidget(QLabel("State cut-offs:"))
        self.cutoff_spins = []
        for label in ("REM", "NREM", "Quiet wake"):
            threshold_row.addWidget(QLabel(label))
            spin = QDoubleSpinBox()
            spin.setDecimals(3)
            spin.setRange(0.001, 1e6)
            spin.setSingleStep(0.1)
            spin.valueChanged.connect(self._cutoff_spin_changed)
            threshold_row.addWidget(spin)
            self.cutoff_spins.append(spin)
        self.apply_button = QPushButton("Apply")
        self.apply_button.clicked.connect(self.apply_thresholds)
        threshold_row.addWidget(self.apply_button)
        self.reset_button = QPushButton("Reset")
        self.reset_button.clicked.connect(self.reset_thresholds)
        threshold_row.addWidget(self.reset_button)
        self.change_group_button = QPushButton("Change pupil group")
        self.change_group_button.clicked.connect(self.app.change_pupil_calibration_group)
        threshold_row.addWidget(self.change_group_button)
        self.threshold_status = QLabel("Preview only")
        self.threshold_status.setStyleSheet("color: #8a5a00;")
        threshold_row.addWidget(self.threshold_status)
        threshold_row.addStretch(1)
        layout.addLayout(threshold_row)

        self.example_summary = QLabel("Move a threshold to inspect pooled real pupil examples around it.")
        self.example_summary.setWordWrap(True)
        layout.addWidget(self.example_summary)
        examples = QHBoxLayout()
        self.example_labels = []
        self.example_captions = []
        for heading in ("Smaller radius than cut-off", "Larger radius than cut-off"):
            group = QVBoxLayout()
            title = QLabel(heading)
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title.setStyleSheet("font-weight: bold;")
            group.addWidget(title)
            cards = QHBoxLayout()
            for _ in range(2):
                card = QVBoxLayout()
                image_label = QLabel("No valid example")
                image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                image_label.setMinimumSize(210, 105)
                image_label.setStyleSheet("border: 1px solid #b0b0b0; background: #f5f5f5;")
                caption = QLabel()
                caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
                caption.setWordWrap(True)
                caption.setMinimumHeight(42)
                card.addWidget(image_label)
                card.addWidget(caption)
                cards.addLayout(card)
                self.example_labels.append(image_label)
                self.example_captions.append(caption)
            group.addLayout(cards)
            examples.addLayout(group)
        layout.addLayout(examples)

        self.figure = Figure(figsize=(10, 5))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas, 1)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", lambda event: setattr(self, "_drag_kind", None))

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setMaximumWidth(740)
        layout.addWidget(self.summary)

        self.resize(1040, 760)

    def _set_controls(self, cutoffs):
        values = np.asarray(cutoffs, dtype=float).reshape(-1)
        if values.size != 3 or not np.all(np.isfinite(values)):
            return
        self._updating = True
        try:
            for spin, value in zip(self.cutoff_spins, values):
                spin.setValue(float(value))
        finally:
            self._updating = False
        self._preview_cutoffs = values.copy()

    def _cutoff_spin_changed(self):
        if self._updating:
            return
        values = np.sort(np.asarray([spin.value() for spin in self.cutoff_spins], dtype=float))
        self._preview_cutoffs = values
        self._updating = True
        try:
            for spin, value in zip(self.cutoff_spins, values):
                spin.setValue(float(value))
        finally:
            self._updating = False
        self.threshold_status.setText("Preview only — press Apply to use these cut-offs")
        self.threshold_status.setStyleSheet("color: #8a5a00;")
        self.refresh(update_thresholds=False)

    def _on_press(self, event):
        if event.inaxes is not getattr(self, "histogram_ax", None) or event.xdata is None or event.button != 1:
            return
        values = self._preview_cutoffs
        if values.size != 3:
            return
        distances = [abs(self.histogram_ax.transData.transform((value, 0))[0] - event.x) for value in values]
        nearest = int(np.argmin(distances))
        if distances[nearest] <= 12:
            self._selected_cutoff_index = nearest
            self._drag_kind = nearest
            self._refresh_examples()

    def _on_motion(self, event):
        if self._drag_kind is None or event.inaxes is not getattr(self, "histogram_ax", None) or event.xdata is None:
            return
        idx = int(self._drag_kind)
        self._selected_cutoff_index = idx
        values = self._preview_cutoffs.copy()
        low = values[idx - 1] + 1e-6 if idx else 0.001
        high = values[idx + 1] - 1e-6 if idx < values.size - 1 else np.inf
        values[idx] = min(max(float(event.xdata), low), high)
        self._preview_cutoffs = values
        self._updating = True
        try:
            for spin, current in zip(self.cutoff_spins, values):
                spin.setValue(float(current))
        finally:
            self._updating = False
        self.threshold_status.setText("Preview only — press Apply to use these cut-offs")
        self.threshold_status.setStyleSheet("color: #8a5a00;")
        self.refresh(update_thresholds=False)

    def _refresh_expids(self):
        ids = [str(record.get("exp_id", "")) for record in self._records]
        current = self.exp_combo.currentData()
        self.exp_combo.blockSignals(True)
        self.exp_combo.clear()
        for exp_id in ids:
            self.exp_combo.addItem(exp_id, exp_id)
        if current in ids:
            self.exp_combo.setCurrentIndex(ids.index(current))
        self.exp_combo.blockSignals(False)

    def _selected_example_threshold(self):
        value = int(self._selected_cutoff_index)
        return ("REM", "NREM", "quiet wake")[value], value, float(self._preview_cutoffs[value])

    def _example_candidates(self, threshold, cutoff_index):
        result = getattr(self.app, "pupil_classifier_result", {})
        radius = np.asarray(result.get("pooled_radius", []), dtype=float)
        exp_ids = np.asarray(result.get("pooled_exp_ids", []), dtype=object)
        times = np.asarray(result.get("pooled_times", []), dtype=float)
        quality = np.asarray(result.get("pooled_quality", np.zeros(radius.size)), dtype=int)
        states = np.asarray(result.get("pooled_state_labels", np.full(radius.size, -1)), dtype=int)
        n = min(radius.size, exp_ids.size, times.size, quality.size, states.size)
        radius, exp_ids, times, quality, states = radius[:n], exp_ids[:n], times[:n], quality[:n], states[:n]
        side_labels = ("Smaller radius than cut-off", "Larger radius than cut-off")
        valid = np.isfinite(radius) & (radius > 0) & (quality == 0)
        output = []

        def add_examples(label, side_mask):
            candidates = np.flatnonzero(valid & side_mask)
            candidates = candidates[np.argsort(np.abs(radius[candidates] - threshold))]
            # Prefer different ExpIDs, but still fill both cards when the pooled
            # data contain only one ExpID on that side of the cut-off.
            chosen = []
            seen_exp_ids = set()
            for index in candidates:
                exp_id = str(exp_ids[index])
                if exp_id not in seen_exp_ids:
                    chosen.append(int(index))
                    seen_exp_ids.add(exp_id)
                if len(chosen) == 2:
                    break
            if len(chosen) < 2:
                chosen_set = set(chosen)
                for index in candidates:
                    if int(index) not in chosen_set:
                        chosen.append(int(index))
                    if len(chosen) == 2:
                        break
            output.extend((label, index) for index in chosen)

        add_examples(side_labels[0], radius < threshold)
        add_examples(side_labels[1], radius >= threshold)
        return output

    def _example_pixmap(self, exp_id, time_value, pooled_radius):
        key = (str(exp_id), round(float(time_value), 3), round(float(pooled_radius), 3))
        if key in self._example_cache:
            return self._example_cache[key]
        try:
            assets = self.app._load_pupil_video_assets(exp_id)
            eye_times = np.asarray(assets["eye_times"], dtype=float)
            index = int(np.argmin(np.abs(eye_times - float(time_value))))
            left_radius = np.asarray(assets["left"].get("radius", []), dtype=float)
            right_radius = np.asarray(assets["right"].get("radius", []), dtype=float)
            left_value = float(left_radius[index]) if index < left_radius.size else np.nan
            right_value = float(right_radius[index]) if index < right_radius.size else np.nan
            left_valid = np.isfinite(left_value) and left_value > 0
            right_valid = np.isfinite(right_value) and right_value > 0
            if left_valid and right_valid:
                eye_name, video_key, eye_data = (
                    ("left", "left_video", assets["left"])
                    if abs(left_value - pooled_radius) <= abs(right_value - pooled_radius)
                    else ("right", "right_video", assets["right"])
                )
            elif left_valid:
                eye_name, video_key, eye_data = "left", "left_video", assets["left"]
            elif right_valid:
                eye_name, video_key, eye_data = "right", "right_video", assets["right"]
            else:
                return None
            cap = cv2.VideoCapture(assets[video_key])
            frame = PupilVideoReviewWindow._frame(cap, index, eye_data)
            cap.release()
            if frame is None:
                return None
            height, width = frame.shape[:2]
            image = QtGui.QImage(frame.data, width, height, frame.strides[0], QtGui.QImage.Format.Format_RGB888).copy()
            pixmap = QtGui.QPixmap.fromImage(image)
            self._example_cache[key] = (pixmap, eye_name)
            return pixmap, eye_name
        except Exception:
            return None

    def _refresh_examples(self):
        if self._preview_cutoffs.size != 3 or not np.all(np.isfinite(self._preview_cutoffs)):
            return
        label, cutoff_index, threshold = self._selected_example_threshold()
        candidates = self._example_candidates(threshold, cutoff_index)
        result = getattr(self.app, "pupil_classifier_result", {})
        exp_ids = np.asarray(result.get("pooled_exp_ids", []), dtype=object)
        times = np.asarray(result.get("pooled_times", []), dtype=float)
        radius = np.asarray(result.get("pooled_radius", []), dtype=float)
        states = np.asarray(result.get("pooled_state_labels", np.full(radius.size, -1)), dtype=int)
        state_names = {3: "REM", 2: "NREM", 1: "quiet wake", 0: "active wake", -1: "unassigned"}
        self.example_summary.setText(f"Pooled real examples around {label} = {threshold:.3g} radius")
        for card, caption, item in zip(self.example_labels, self.example_captions, candidates):
            side, index = item
            exp_id, time_value, radius_value = str(exp_ids[index]), float(times[index]), float(radius[index])
            original_state = state_names.get(int(states[index]), "other")
            frame_info = self._example_pixmap(exp_id, time_value, radius_value)
            caption.setText(
                f"{side} | pooled radius {radius_value:.3g}\n"
                f"{exp_id} | {time_value:.2f} s | state: {original_state}"
            )
            if frame_info is not None:
                pixmap, eye_name = frame_info
                caption.setText(
                    f"{side} | pooled radius {radius_value:.3g} | {eye_name} eye\n"
                    f"{exp_id} | {time_value:.2f} s | state: {original_state}"
                )
                card.setText("")
                card.setPixmap(pixmap.scaled(270, 105, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
            else:
                card.setPixmap(QtGui.QPixmap())
                card.setText("No valid eye frame")
        for card, caption in zip(self.example_labels[len(candidates):], self.example_captions[len(candidates):]):
            card.setPixmap(QtGui.QPixmap())
            card.setText("No valid example")
            caption.setText("")

    def refresh(self, update_thresholds=True):
        result = getattr(self.app, "pupil_classifier_result", None)
        calibration = result.get("calibration", {}) if isinstance(result, dict) else {}
        self._records = [record for record in getattr(self.app, "pupil_review_records", []) if record]
        if not self._records and isinstance(result, dict):
            self._records = [self.app._current_pupil_review_record()]
        self._refresh_expids()
        if update_thresholds:
            cutoffs = calibration.get("state_cutoffs", calibration.get("radius_cutoffs", []))
            if np.asarray(cutoffs).size == 3 and np.all(np.isfinite(cutoffs)):
                self._set_controls(cutoffs)
                self._applied_cutoffs = np.asarray(cutoffs, dtype=float)
        selected_id = self.exp_combo.currentData()
        self._current_record = next((record for record in self._records if record.get("exp_id") == selected_id), None)
        self.figure.clear()
        self.histogram_ax, self.radius_ax = self.figure.subplots(1, 2)
        pooled = np.asarray(result.get("pooled_radius", []), dtype=float) if isinstance(result, dict) else np.array([])
        pooled = pooled[np.isfinite(pooled) & (pooled > 0)]
        if pooled.size:
            bins = max(12, min(80, int(np.sqrt(pooled.size) * 2)))
            self.histogram_ax.hist(pooled, bins=bins, color="tab:purple", alpha=0.65, edgecolor="k", linewidth=0.4)
            labels = ("REM cut-off", "NREM cut-off", "quiet-wake cut-off")
            for idx, value in enumerate(self._preview_cutoffs):
                self.histogram_ax.axvline(value, color=self.BAND_COLORS[idx], linestyle="--", linewidth=1.5, label=f"{labels[idx]}={value:.3g}")
            self.histogram_ax.set_xlabel("Pupil radius")
            self.histogram_ax.set_ylabel("Count")
            self.histogram_ax.set_title("Pooled pupil-radius distribution")
            self.histogram_ax.legend(fontsize=8, frameon=False)
        else:
            self.histogram_ax.text(0.5, 0.5, "No valid pupil-radius data", ha="center", va="center")
        self.histogram_ax.grid(True, linestyle=":", alpha=0.35)

        record = self._current_record
        if record is not None:
            times = np.asarray(record.get("eye_times", []), dtype=float)
            radius = np.asarray(record.get("radius", []), dtype=float)
            quality = np.asarray(record.get("quality", []), dtype=int)
            state = np.asarray(record.get("state_at_eye", []), dtype=int)
            n = min(times.size, radius.size, quality.size, state.size)
            times, radius = times[:n], radius[:n]
            self.radius_ax.plot(times, radius, color="tab:purple", linewidth=0.7)
            labels = ("REM", "NREM", "quiet wake")
            for idx, value in enumerate(self._preview_cutoffs):
                self.radius_ax.axhline(value, color=self.BAND_COLORS[idx], linestyle="--", linewidth=1.0, label=f"{labels[idx]}={value:.3g}")
            self.radius_ax.set_title(f"Selected ExpID: {record.get('exp_id', '')}")
            self.radius_ax.set_xlabel("Time (s)")
            self.radius_ax.set_ylabel("Pupil radius")
            self.radius_ax.grid(True, linestyle=":", alpha=0.35)
            self.radius_ax.legend(fontsize=7, frameon=False)
        else:
            self.radius_ax.set_title("No ExpID selected")
        self.previous_exp_button.setEnabled(self.exp_combo.count() > 1)
        self.next_exp_button.setEnabled(self.exp_combo.count() > 1)
        cutoff_source = calibration.get("calibration_source", "")
        cutoff_status = (
            "saved/manual cut-offs active for all selected ExpIDs"
            if cutoff_source == "saved_pupil_state_cutoffs"
            else "calculated cut-offs"
        )
        self.summary.setText(
            f"{len(self._records)} calibration ExpIDs | {pooled.size} valid pooled samples | "
            f"State cut-offs: REM/NREM/quiet wake ({cutoff_status}) | "
            f"REM automatic scoring: {'enabled' if calibration.get('rem_enabled', False) else 'manual review only'}"
        )
        self.figure.tight_layout(pad=1.0)
        self.canvas.draw()
        self._refresh_examples()

    def _move_exp(self, offset):
        if self.exp_combo.count():
            self.exp_combo.setCurrentIndex((self.exp_combo.currentIndex() + offset) % self.exp_combo.count())

    def reset_thresholds(self):
        result = getattr(self.app, "pupil_classifier_result", {})
        calibration = result.get("calibration", {}) if isinstance(result, dict) else {}
        self._set_controls(calibration.get("state_cutoffs", calibration.get("radius_cutoffs", [])))
        self.threshold_status.setText("Reset to calculated values — press Apply to use them")
        self.threshold_status.setStyleSheet("color: #8a5a00;")
        self.refresh(update_thresholds=False)

    def apply_thresholds(self):
        if self._preview_cutoffs.size != 3 or not np.all(np.isfinite(self._preview_cutoffs)):
            return
        if self.app.apply_pupil_state_cutoffs(self._preview_cutoffs):
            self._applied_cutoffs = self._preview_cutoffs.copy()
            values = ", ".join(f"{value:.3g}" for value in self._applied_cutoffs)
            saved_count = int(getattr(self.app, "_last_pupil_calibration_save_count", 0))
            self.threshold_status.setText(
                f"Applied and saved to {saved_count} ExpIDs: "
                f"REM / NREM / quiet wake = {values}"
            )
            self.threshold_status.setStyleSheet("color: #176b2c; font-weight: bold;")
            self.refresh(update_thresholds=True)


class SleepStateReviewDialog(QtWidgets.QDialog):
    """Review EEG/pupil disagreements and then resolve unassigned epochs."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.app = parent
        self.setWindowTitle("Sleep-state review")
        self.setMinimumSize(0, 0)
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        self.confirmation_panel = SleepStateConfirmationDialog(self, app=self.app)
        self.unassigned_panel = UnassignedStateReviewWidget(self, app=self.app)
        self.tabs.addTab(self.confirmation_panel, "Disagreements")
        self.tabs.addTab(self.unassigned_panel, "Unassigned states")
        self.tabs.setMinimumSize(0, 0)
        self.tabs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        layout.addWidget(self.tabs)
        self.setFixedSize(780, 260)

    def refresh(self):
        self.confirmation_panel.refresh()
        complete = self.confirmation_panel.review_complete()
        self.tabs.setTabEnabled(1, complete)
        self.unassigned_panel.refresh(complete)
        if not complete and self.tabs.currentIndex() == 1:
            self.tabs.setCurrentIndex(0)


class UnassignedStateReviewWidget(QtWidgets.QWidget):
    """Resolve all combined-unassigned epochs after disagreement review."""

    def __init__(self, parent=None, app=None):
        super().__init__(parent)
        self.app = app if app is not None else parent
        self._indices = np.array([], dtype=int)
        self._position = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setMaximumWidth(740)
        layout.addWidget(self.summary)

        navigation = QHBoxLayout()
        self.previous_button = QPushButton("Previous unassigned")
        self.previous_button.clicked.connect(lambda: self._move(-1))
        navigation.addWidget(self.previous_button)
        self.next_button = QPushButton("Next unassigned")
        self.next_button.clicked.connect(lambda: self._move(1))
        navigation.addWidget(self.next_button)
        self.show_button = QPushButton("Show in main viewer")
        self.show_button.clicked.connect(self._sync_selected)
        navigation.addWidget(self.show_button)
        navigation.addStretch(1)
        layout.addLayout(navigation)

        decisions = QHBoxLayout()
        self.use_eeg_button = QPushButton("Use EEG")
        self.use_eeg_button.clicked.connect(lambda: self._decide("eeg"))
        decisions.addWidget(self.use_eeg_button)
        self.use_pupil_button = QPushButton("Use pupil")
        self.use_pupil_button.clicked.connect(lambda: self._decide("pupil"))
        decisions.addWidget(self.use_pupil_button)
        for label, state in (
            ("REM", STATE_REM),
            ("NREM", STATE_NREM),
            ("Quiet wake", STATE_QUIET_WAKE),
            ("Active wake", STATE_ACTIVE_WAKE),
        ):
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, value=state: self._decide("manual", value))
            decisions.addWidget(button)
            setattr(self, f"{label.lower().replace(' ', '_')}_button", button)
        self.keep_unassigned_button = QPushButton("Keep unassigned")
        self.keep_unassigned_button.clicked.connect(lambda: self._decide("unassigned"))
        decisions.addWidget(self.keep_unassigned_button)
        layout.addLayout(decisions)

    def refresh(self, disagreements_complete=True):
        result = getattr(self.app, "pupil_classifier_result", {})
        if not disagreements_complete:
            self._indices = np.array([], dtype=int)
            self.summary.setText("Review all disagreements before resolving unassigned states.")
            self._set_enabled(False)
            return
        combined = np.asarray(
            result.get("reviewed_combined_state_epoch", result.get("combined_state_epoch", [])),
            dtype=np.int8,
        ) if isinstance(result, dict) else np.array([], dtype=np.int8)
        self._indices = np.flatnonzero(combined == STATE_UNASSIGNED)
        self._position = min(self._position, max(self._indices.size - 1, 0))
        enabled = bool(self._indices.size)
        self._set_enabled(enabled)
        if enabled:
            self._update_summary(sync=True)
        else:
            self.summary.setText("No unassigned sleep-state epochs require review.")

    def _set_enabled(self, enabled):
        for button in (
            self.previous_button, self.next_button, self.show_button,
            self.use_eeg_button, self.use_pupil_button,
            self.rem_button, self.nrem_button, self.quiet_wake_button,
            self.active_wake_button, self.keep_unassigned_button,
        ):
            button.setEnabled(bool(enabled))

    def _selected_index(self):
        if not self._indices.size:
            return None
        return int(self._indices[min(self._position, self._indices.size - 1)])

    def _update_summary(self, sync=False):
        idx = self._selected_index()
        result = getattr(self.app, "pupil_classifier_result", {})
        times = np.asarray(getattr(self.app, "epoch_t", []), dtype=float)
        eeg = np.asarray(result.get("eeg_state_epoch", []), dtype=np.int8)
        pupil = np.asarray(result.get("pupil_only_state_epoch", []), dtype=np.int8)
        combined = np.asarray(
            result.get("reviewed_combined_state_epoch", result.get("combined_state_epoch", [])),
            dtype=np.int8,
        )
        labels = {
            STATE_ACTIVE_WAKE: "active wake",
            STATE_QUIET_WAKE: "quiet wake",
            STATE_NREM: "NREM",
            STATE_REM: "REM",
            STATE_UNASSIGNED: "unassigned",
        }
        if idx is None or idx >= times.size or idx >= eeg.size or idx >= pupil.size or idx >= combined.size:
            self.summary.setText("Selected unassigned data are unavailable.")
            return
        reason = "unknown"
        reasons = np.asarray(result.get("pupil_only_unassigned_reason_10hz", []), dtype=object)
        state_times = np.asarray(getattr(self.app, "state_10hz_t", []), dtype=float)
        if reasons.size and state_times.size:
            reason_idx = int(np.argmin(np.abs(state_times - times[idx])))
            if reason_idx < reasons.size and str(reasons[reason_idx]):
                reason = str(reasons[reason_idx])
        decision = next(
            (d for d in getattr(self.app, "pupil_review_decisions", [])
             if d.get("epoch_index") == idx),
            None,
        )
        decision_text = f" | decision: {decision.get('source')}" if decision else " | not reviewed"
        self.summary.setText(
            f"Unassigned {self._position + 1}/{self._indices.size} | epoch {times[idx]:.2f} s | "
            f"EEG: {labels.get(int(eeg[idx]), str(int(eeg[idx])))} | "
            f"Pupil: {labels.get(int(pupil[idx]), str(int(pupil[idx])))} | "
            f"current: {labels.get(int(combined[idx]), str(int(combined[idx])))} | "
            f"reason: {reason}{decision_text}"
        )
        self.use_eeg_button.setEnabled(int(eeg[idx]) != STATE_UNASSIGNED)
        self.use_pupil_button.setEnabled(int(pupil[idx]) != STATE_UNASSIGNED)
        if sync:
            self._sync_selected()

    def _sync_selected(self):
        idx = self._selected_index()
        times = np.asarray(getattr(self.app, "epoch_t", []), dtype=float)
        if idx is not None and idx < times.size:
            self.app.show_review_epoch(float(times[idx]))

    def _move(self, offset):
        if self._indices.size:
            self._position = (self._position + int(offset)) % self._indices.size
            self._update_summary(sync=True)

    def _decide(self, source, state=None):
        idx = self._selected_index()
        if idx is not None and self.app.record_epoch_review_decision(idx, source, state=state):
            review_window = self.parent()
            if hasattr(review_window, "refresh"):
                review_window.refresh()


class SleepStateConfirmationDialog(QtWidgets.QWidget):
    """Review EEG/pupil disagreements independently of calibration."""

    def __init__(self, parent=None, app=None):
        super().__init__(parent)
        self.app = app if app is not None else parent
        self.setWindowTitle("Sleep-state confirmation")
        self.setMinimumSize(0, 0)
        self._indices = np.array([], dtype=int)
        self._position = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        layout.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetFixedSize)
        title = QLabel("Confirm EEG/pupil classifications for 10-second epochs")
        title.setStyleSheet("font-weight: bold;")
        layout.addWidget(title)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setMaximumWidth(740)
        layout.addWidget(self.summary)

        navigation = QHBoxLayout()
        self.previous_button = QPushButton("Previous disagreement")
        self.previous_button.clicked.connect(lambda: self._move(-1))
        navigation.addWidget(self.previous_button)
        self.next_button = QPushButton("Next disagreement")
        self.next_button.clicked.connect(lambda: self._move(1))
        navigation.addWidget(self.next_button)
        self.show_button = QPushButton("Show in main viewer")
        self.show_button.clicked.connect(self._sync_selected)
        navigation.addWidget(self.show_button)
        navigation.addStretch(1)
        layout.addLayout(navigation)

        decisions = QHBoxLayout()
        self.keep_eeg_button = QPushButton("Keep EEG")
        self.keep_eeg_button.clicked.connect(lambda: self._decide("eeg"))
        decisions.addWidget(self.keep_eeg_button)
        self.keep_pupil_button = QPushButton("Keep pupil")
        self.keep_pupil_button.clicked.connect(lambda: self._decide("pupil"))
        decisions.addWidget(self.keep_pupil_button)
        self.unassigned_button = QPushButton("Set unassigned")
        self.unassigned_button.clicked.connect(lambda: self._decide("unassigned"))
        decisions.addWidget(self.unassigned_button)
        layout.addLayout(decisions)

    def review_complete(self):
        if not self._indices.size:
            return True
        decisions = {
            int(d.get("epoch_index"))
            for d in getattr(self.app, "pupil_review_decisions", [])
            if isinstance(d, dict) and d.get("epoch_index") is not None
        }
        return all(int(idx) in decisions for idx in self._indices)

    def refresh(self):
        result = getattr(self.app, "pupil_classifier_result", {})
        disagreements = np.asarray(result.get("combined_disagreement_epoch", []), dtype=bool) if isinstance(result, dict) else np.array([], dtype=bool)
        self._indices = np.flatnonzero(disagreements)
        self._position = min(self._position, max(self._indices.size - 1, 0))
        enabled = bool(self._indices.size)
        for button in (self.previous_button, self.next_button, self.show_button,
                       self.keep_eeg_button, self.keep_pupil_button, self.unassigned_button):
            button.setEnabled(enabled)
        if enabled:
            self._update_summary(sync=True)
        else:
            self.summary.setText("No EEG/pupil disagreements require confirmation.")

    def _selected_index(self):
        if not self._indices.size:
            return None
        return int(self._indices[min(self._position, self._indices.size - 1)])

    def _update_summary(self, sync=False):
        idx = self._selected_index()
        result = getattr(self.app, "pupil_classifier_result", {})
        times = np.asarray(getattr(self.app, "epoch_t", []), dtype=float)
        eeg = np.asarray(result.get("eeg_state_epoch", []), dtype=int)
        pupil = np.asarray(result.get("pupil_only_state_epoch", []), dtype=int)
        combined = np.asarray(result.get("reviewed_combined_state_epoch", result.get("combined_state_epoch", [])), dtype=int)
        labels = {0: "active wake", 1: "quiet wake", 2: "NREM", 3: "REM", -1: "unassigned"}
        if idx is None or idx >= times.size or idx >= eeg.size or idx >= pupil.size or idx >= combined.size:
            self.summary.setText("Selected disagreement data are unavailable.")
            return
        decision = next((d for d in getattr(self.app, "pupil_review_decisions", []) if d.get("epoch_index") == idx), None)
        decision_text = f" | decision: {decision.get('source')}" if decision else " | not reviewed"
        movement_text = ""
        movement_t = np.asarray(getattr(self.app, "state_10hz_t", []), dtype=float)
        wheel_active = np.asarray(result.get("pupil_wheel_active_10hz", []), dtype=bool)
        face_motion = np.asarray(result.get("pupil_face_motion_10hz", []), dtype=bool)
        if movement_t.size and (wheel_active.size == movement_t.size or face_motion.size == movement_t.size):
            movement_idx = int(np.argmin(np.abs(movement_t - times[idx])))
            sources = []
            if movement_idx < wheel_active.size and wheel_active[movement_idx]:
                sources.append("wheel")
            if movement_idx < face_motion.size and face_motion[movement_idx]:
                sources.append("face motion")
            movement_text = " | pupil movement: " + (", ".join(sources) if sources else "none")
        self.summary.setText(
            f"Disagreement {self._position + 1}/{self._indices.size} | epoch {times[idx]:.2f} s | "
            f"EEG: {labels.get(int(eeg[idx]), str(int(eeg[idx])))} | "
            f"Pupil: {labels.get(int(pupil[idx]), str(int(pupil[idx])))} | "
            f"current: {labels.get(int(combined[idx]), str(int(combined[idx])))}"
            f"{movement_text}{decision_text}"
        )
        if sync:
            self._sync_selected()

    def _sync_selected(self):
        idx = self._selected_index()
        times = np.asarray(getattr(self.app, "epoch_t", []), dtype=float)
        if idx is not None and idx < times.size:
            self.app.show_review_epoch(float(times[idx]))

    def _move(self, offset):
        if self._indices.size:
            self._position = (self._position + int(offset)) % self._indices.size
            self._update_summary(sync=True)

    def _decide(self, source):
        idx = self._selected_index()
        if idx is not None and self.app.record_epoch_review_decision(idx, source):
            self._move(1)
            review_window = self.parent()
            if hasattr(review_window, "refresh"):
                review_window.refresh()


class NREMPupilReviewDialog(QtWidgets.QDialog):
    FILTERS = [
        ("All pupil substates", "all"),
        ("Extra-small pupil NREM", 0),
        ("Small pupil NREM", 1),
        ("Medium pupil NREM", 2),
        ("Big pupil NREM", 3),
        ("Extra-big pupil NREM", 4),
        ("NREM without valid pupil", "missing"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.app = parent
        self.setWindowTitle("Review NREM pupil substates")
        self.setMinimumSize(900, 620)
        self.bouts = []
        self.bout_index = 0
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Review:"))
        self.filter_combo = QComboBox()
        for label, value in self.FILTERS:
            self.filter_combo.addItem(label, value)
        self.filter_combo.currentIndexChanged.connect(self.refresh)
        controls.addWidget(self.filter_combo)
        self.previous_button = QPushButton("Previous")
        self.previous_button.clicked.connect(self.previous_bout)
        controls.addWidget(self.previous_button)
        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(self.next_bout)
        controls.addWidget(self.next_button)
        self.bout_label = QLabel()
        controls.addWidget(self.bout_label)
        controls.addStretch(1)
        layout.addLayout(controls)
        self.figure = Figure(figsize=(9, 6))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

    def _selected_mask(self, analysis):
        category = np.asarray(analysis["category"], dtype=np.int8)
        state = np.asarray(analysis["state_at_eye"], dtype=int)
        selected = self.filter_combo.currentData()
        if selected == "all":
            return (category >= 0) | ((state == STATE_NREM) & (category == -1))
        if selected == "missing":
            return (state == STATE_NREM) & (category == -1)
        return category == int(selected)

    @staticmethod
    def _find_bouts(mask, times):
        indices = np.flatnonzero(mask)
        if indices.size == 0:
            return []
        finite_times = np.asarray(times, dtype=float)
        diffs = np.diff(finite_times[indices])
        positive = diffs[np.isfinite(diffs) & (diffs > 0)]
        gap_limit = max(float(np.nanmedian(positive) * 2.5), 0.5) if positive.size else 0.5
        split = np.flatnonzero((~np.isfinite(diffs)) | (diffs > gap_limit)) + 1
        groups = np.split(indices, split)
        return [(int(group[0]), int(group[-1])) for group in groups if group.size]

    def refresh(self):
        self.figure.clear()
        if not self.app.pupil_nrem_scoring_created:
            self.bout_label.setText("Create NREM pupil scoring first")
            self.canvas.draw()
            return
        analysis = self.app._saved_nrem_pupil_analysis(include_state=True)
        eye_times = np.asarray(self.app.eye_frame_times, dtype=float)
        mask = self._selected_mask(analysis)
        self.bouts = self._find_bouts(mask, eye_times)
        if self.bouts:
            self.bout_index = min(self.bout_index, len(self.bouts) - 1)
        else:
            self.bout_index = 0
        self.previous_button.setEnabled(bool(self.bouts))
        self.next_button.setEnabled(bool(self.bouts))
        if not self.bouts:
            self.bout_label.setText("No matching bouts")
        else:
            self.bout_label.setText(f"Bout {self.bout_index + 1} of {len(self.bouts)}")

        axes = self.figure.subplots(2, 1, sharex=True, height_ratios=[1, 1])
        state_ax, pupil_ax = axes
        state = self.app.loaded_sleep_state
        state_t = np.asarray(state.get("state_10hz_t", []), dtype=float)
        state_values = np.asarray(state.get("state_10hz", []), dtype=int)
        if state_t.size and state_values.size:
            n = min(state_t.size, state_values.size)
            state_ax.step(state_t[:n], state_values[:n], where="post", color="0.25")
        state_ax.set_ylabel("Sleep state")
        state_ax.set_yticks([-1, 0, 1, 2, 3])
        state_ax.set_yticklabels(["unassigned", "active wake", "quiet wake", "NREM", "REM"])
        state_ax.grid(True, linestyle=":", alpha=0.35)

        category = np.asarray(analysis["category"], dtype=np.int8)
        state_at_eye = np.asarray(analysis["state_at_eye"], dtype=int)
        display = np.full(category.size, np.nan, dtype=float)
        display[category >= 0] = category[category >= 0]
        missing = (state_at_eye == STATE_NREM) & (category == -1)
        display[missing] = 3
        pupil_ax.step(eye_times, display, where="post", color="tab:purple", linewidth=1.2)
        pupil_ax.set_ylabel("Pupil NREM")
        pupil_ax.set_yticks([0, 1, 2, 3])
        pupil_ax.set_yticklabels(["small", "medium", "big", "missing"])
        pupil_ax.set_xlabel("Time (s)")
        pupil_ax.grid(True, linestyle=":", alpha=0.35)
        if self.bouts:
            start_idx, end_idx = self.bouts[self.bout_index]
            start = float(eye_times[start_idx])
            end = float(eye_times[end_idx])
            if end <= start:
                end = start + 0.1
            for ax in axes:
                ax.axvspan(start, end, color="gold", alpha=0.25)
            self.app._move_cursor_to_time(start)
            state_ax.set_xlim(max(0.0, start - 10.0), end + 10.0)
        self.figure.tight_layout(pad=1.0)
        self.canvas.draw()

    def previous_bout(self):
        if self.bouts:
            self.bout_index = (self.bout_index - 1) % len(self.bouts)
            self.refresh()

    def next_bout(self):
        if self.bouts:
            self.bout_index = (self.bout_index + 1) % len(self.bouts)
            self.refresh()


class NREMPupilDistributionDialog(QtWidgets.QDialog):
    CATEGORY_LABELS = {
        0: "extra-small pupil NREM",
        1: "small pupil NREM",
        2: "medium pupil NREM",
        3: "big pupil NREM",
        4: "extra-big pupil NREM",
    }
    CATEGORY_COLORS = {0: "#355CDE", 1: "#4EA5D9", 2: "#F0A202", 3: "#E56B1F", 4: "#C62828"}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.app = parent
        self.setWindowTitle("NREM pupil distribution")
        self.setMinimumSize(700, 560)
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.figure = Figure(figsize=(7, 5))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

    def refresh(self):
        self.figure.clear()
        analysis = self.app._saved_nrem_pupil_analysis()
        values = np.asarray(analysis["nrem_diameters"], dtype=float)
        sextiles = np.asarray(analysis["sextiles"], dtype=float)
        categories = np.asarray(analysis["nrem_categories"], dtype=np.int8)
        counts = analysis["counts"]
        if values.size == 0:
            self.summary.setText("No valid pupil data were found during saved NREM periods.")
            ax = self.figure.subplots(1, 1)
            ax.text(0.5, 0.5, "No valid NREM pupil data", ha="center", va="center")
            ax.set_axis_off()
            self.canvas.draw()
            return

        self.summary.setText(
            f"{values.size} valid NREM pupil frames. "
            f"Extra-small: {counts[0]} | Small: {counts[1]} | Medium: {counts[2]} | Big: {counts[3]} | Extra-big: {counts[4]}\n"
            "Sextiles: " + ", ".join(f"S{i + 1}={value:.3f}" for i, value in enumerate(sextiles))
        )
        ax = self.figure.subplots(1, 1)
        bins = max(12, min(80, int(np.sqrt(values.size) * 2)))
        edges = np.histogram_bin_edges(values, bins=bins)
        for category in range(5):
            category_values = values[categories == category]
            if category_values.size:
                ax.hist(
                    category_values,
                    bins=edges,
                    color=self.CATEGORY_COLORS[category],
                    alpha=0.65,
                    edgecolor="k",
                    linewidth=0.4,
                    label=f"{self.CATEGORY_LABELS[category]} (n={category_values.size})",
                )
        for value, label in zip(sextiles, ("S1/S2", "S2/S3", "S3/S4", "S4/S5", "S5/S6")):
            ax.axvline(value, color="k", linestyle="--", linewidth=1.2, label=f"{label}={value:.3f}")
        ax.set_xlabel("Pupil diameter")
        ax.set_ylabel("Count")
        ax.set_title("Saved NREM pupil-size distribution")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(fontsize=8, frameon=False)
        self.figure.tight_layout(pad=1.0)
        self.canvas.draw()

class NREMPupilScoringDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.app = parent
        self.setWindowTitle("NREM pupil scoring")
        self.setMinimumSize(820, 720)
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        layout.addWidget(QLabel("Scoring Exp IDs (comma or newline separated):"))
        self.group_ids_edit = QPlainTextEdit()
        self.group_ids_edit.setPlaceholderText("2025-06-12_01_MOUSE, 2025-06-12_02_MOUSE")
        self.group_ids_edit.setFixedHeight(52)
        layout.addWidget(self.group_ids_edit)
        self.calculate_group_button = QPushButton("Preview selected ExpIDs")
        self.calculate_group_button.clicked.connect(self._calculate_group_clicked)
        layout.addWidget(self.calculate_group_button)
        self.group_status = QLabel("Current experiment only")
        self.group_status.setStyleSheet("color: gray;")
        layout.addWidget(self.group_status)
        self.group_result = None
        self.group_applied = False
        self._last_refreshed_exp_id = ""
        self.figure = Figure(figsize=(8, 5))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)
        controls = QHBoxLayout()
        self.create_button = QPushButton()
        self.create_button.clicked.connect(self._create_clicked)
        controls.addWidget(self.create_button)
        self.save_group_button = QPushButton("Save NREM pupil scoring")
        self.save_group_button.clicked.connect(self._save_group_clicked)
        self.save_group_button.setEnabled(False)
        controls.addWidget(self.save_group_button)
        self.review_button = QPushButton("Review NREM pupil substates")
        self.review_button.clicked.connect(self._review_clicked)
        controls.addWidget(self.review_button)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.close)
        controls.addWidget(self.close_button)
        layout.addLayout(controls)

    def _create_clicked(self):
        if self.group_result is not None:
            if self.app._apply_nrem_pupil_scoring_for_group(self.group_result):
                self.group_applied = True
                self.group_status.setText("Applied in memory; review it, then save when ready")
                self.refresh()
        elif self.app._create_nrem_pupil_scoring():
            self.refresh()

    def _save_group_clicked(self):
        if self.group_result is not None and self.group_applied:
            if self.app._save_nrem_pupil_scoring_for_group(self.group_result):
                self.group_result = None
                self.group_applied = False
                self.group_status.setText("Saved scoring for selected ExpIDs")
                self.refresh()

    def _calculate_group_clicked(self):
        result = self.app._calculate_nrem_pupil_group(self.group_ids_edit.toPlainText())
        if result is not None:
            self.group_result = result
            self.group_applied = False
            self.group_status.setText(f"Preview ready for {len(result['items'])} ExpIDs")
            self.refresh()

    def _review_clicked(self):
        self.app.show_nrem_pupil_review_dialog()

    def refresh(self):
        current_id = str(getattr(self.app, "expID", "")).strip()
        if current_id and current_id != self._last_refreshed_exp_id:
            self.group_ids_edit.setPlainText(current_id)
            if self._last_refreshed_exp_id:
                self.group_result = None
                self.group_applied = False
                self.group_status.setText("Current experiment only")
            self._last_refreshed_exp_id = current_id
        elif not self.group_ids_edit.toPlainText().strip() and current_id:
            self.group_ids_edit.setPlainText(current_id)
        summary = self.app._pupil_quality_summary()
        created = bool(self.app.pupil_nrem_scoring_created)
        if self.group_result is not None:
            self.create_button.setText("Applied" if self.group_applied else f"Apply NREM pupil scoring for {len(self.group_result['items'])} ExpIDs")
            self.create_button.setEnabled(not self.group_applied)
            self.save_group_button.setEnabled(self.group_applied)
        else:
            self.create_button.setText("Recreate NREM pupil scoring" if created else "Create NREM pupil scoring")
            self.create_button.setEnabled(True)
            self.save_group_button.setEnabled(False)
        self.review_button.setEnabled(created and (self.group_result is None or self.group_applied))
        self.summary.setText(
            f"Eye frames: {summary['total_frames']} | "
            f"Valid left: {summary['left_valid']} ({summary['left_percent']:.1f}%) | "
            f"Valid right: {summary['right_valid']} ({summary['right_percent']:.1f}%) | "
            f"At least one eye: {summary['any_valid']} ({summary['any_percent']:.1f}%)\n"
            f"NREM frames: {summary['nrem_frames']} | "
            f"Valid NREM pupil: {summary['nrem_valid']} ({summary['nrem_percent']:.1f}%) | "
            f"NREM without pupil: {summary['nrem_missing']}"
        )
        if summary["nrem_valid"] == 0:
            self.summary.setText(self.summary.text() + "\n\nWarning: no valid NREM pupil frames were detected.")
        elif summary["any_percent"] < 10.0:
            self.summary.setText(self.summary.text() + "\n\nWarning: pupil detection is very sparse for this ExpID.")

        self.figure.clear()
        if self.group_result is not None:
            analysis = self.group_result["pooled_analysis"]
        elif created:
            analysis = self.app._saved_nrem_pupil_analysis()
        else:
            analysis = self.app._compute_nrem_pupil_analysis(self.app.loaded_sleep_state)
        values = np.asarray(analysis["nrem_diameters"], dtype=float)
        categories = np.asarray(analysis["nrem_categories"], dtype=np.int8)
        sextiles = np.asarray(analysis["sextiles"], dtype=float)
        ax = self.figure.subplots(1, 1)
        if values.size == 0:
            ax.text(0.5, 0.5, "No valid NREM pupil data", ha="center", va="center")
            ax.set_axis_off()
        else:
            bins = max(12, min(80, int(np.sqrt(values.size) * 2)))
            edges = np.histogram_bin_edges(values, bins=bins)
            for category in range(5):
                category_values = values[categories == category]
                if category_values.size:
                    ax.hist(
                        category_values,
                        bins=edges,
                        color=NREMPupilDistributionDialog.CATEGORY_COLORS[category],
                        alpha=0.65,
                        edgecolor="k",
                        linewidth=0.4,
                        label=f"{NREMPupilDistributionDialog.CATEGORY_LABELS[category]} (n={category_values.size})",
                    )
            for value, label in zip(sextiles, ("S1/S2", "S2/S3", "S3/S4", "S4/S5", "S5/S6")):
                ax.axvline(value, color="k", linestyle="--", linewidth=1.2, label=f"{label}={value:.3f}")
            ax.set_xlabel("Pupil diameter")
            ax.set_ylabel("Count")
            ax.set_title("Preview: NREM pupil-size distribution" if not created else "Saved NREM pupil-size distribution")
            ax.grid(True, linestyle=":", alpha=0.4)
            ax.legend(fontsize=8, frameon=False)
        self.figure.tight_layout(pad=1.0)
        self.canvas.draw()


# -----------------------------
# GUI
# -----------------------------
class VideoAnalysisApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.loaded = False
        self.playing = False
        self.timer = QTimer()
        self.timer.timeout.connect(self.playFrame)
        self.vlines = []

        # number of timeline samples (10 Hz)
        self.total_frames = 0

        # drag selection
        self.selection_range = None
        self.selection_patch = None
        self.selection_patches = []
        self.span_selectors = []
        self._selection_line_start = None
        self._selection_line_end = None
        self._selection_patch_axis_index = None

        # state label map
        self.state_label_map = None

        # thresholds
        self.emg_rms_threshold = None
        self.low_freq_threshold = None
        self.theta_delta_ratio_threshold = None
        self.delta_power_threshold = None
        self.locomotion_threshold = DEFAULT_LOCOMOTION_THRESHOLD
        self.exclude_locomotion_epochs = False
        self.exclude_broadband_artifacts = False
        self.artifact_epoch_mask = np.zeros(0, dtype=bool)
        self.min_sleep_state_sec = DEFAULT_MIN_SLEEP_STATE_SEC
        self.rem_only_from_nrem = True
        self._saved_threshold_values = {}

        # eye frame times
        self.eye_frame_times = None
        self.face_motion_10hz = None
        self.face_motion_10hz_t = None
        self.show_eye_videos = True
        self.show_pupil_overlay = True
        self.left_video_crop = None
        self.right_video_crop = None

        # cached epoch features for rescoring
        self.epoch_features_data = None
        self.loaded_sleep_state = None
        self.sleep_state_path = None
        self.left_video_cap = None
        self.right_video_cap = None
        self.debug_frame_timing = True
        self.motion_smoothing_secs = 0.5
        self._state_dirty = False
        self.available_state_values = set()
        self.delta_band = DEFAULT_DELTA_BAND
        self.theta_band = DEFAULT_THETA_BAND
        self.low_freq_max_hz = DEFAULT_LOW_FREQ_MAX_HZ
        self.simulation_enabled = False
        self.simulated_sample_name = None
        self.simulated_sample_path = None
        self.sample_data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_data")

        # Matplotlib widgets/objects
        self.figure = None
        self.canvas = None
        self.toolbar = None

        self._axs = None
        self._ax_emg = None
        self._ax_wheel = None
        self._ax_low_freq = None
        self._ax_ratio = None
        self._ax_state = None

        self._thr_drag_emg = None
        self._thr_drag_wheel = None
        self._thr_drag_low_freq = None
        self._thr_drag_ratio = None
        self._thr_drag_wheel = None

        self._slider_emg = None
        self._slider_wheel = None
        self._slider_low_freq = None
        self._slider_ratio = None
        self._slider_wheel = None
        self._threshold_slider_axes = []

        self._syncing_slider = False
        self._syncing_spec_sliders = False
        self.spec_range_manual = False
        self.spec_min_percentile = 5.0
        self.spec_max_percentile = 95.0
        self.line_visibility = {
            "pupil_left": True,
            "pupil_right": True,
            "emg": True,
            "wheel": True,
            "motion": True,
            "eeg": True,
            "low_freq": True,
            "ratio": True,
            "state": True,
        }
        self._line_visibility_checkboxes = {}
        self._threshold_revert_buttons = {}

        # cached epoch features for reclassification
        self.emg_rms_mean_by_epoch = None
        self.wheel_speed_mean_by_epoch = None
        self.theta_delta_ratio_smoothed = None
        self.delta_power_smoothed = None
        self.low_freq_power = None
        self.low_freq_power_smoothed = None
        self._histogram_dialog = None
        self._nrem_pupil_dialog = None
        self._nrem_pupil_review_dialog = None
        self._nrem_pupil_scoring_dialog = None
        self._pupil_addon_review_dialog = None
        self._sleep_state_review_dialog = None
        self._pupil_video_review_window = None
        self.pupil_nrem_scoring_created = False
        self.pupil_classifier_result = None
        self.pupil_classifier_calibration = None
        self.active_pupil_calibration_exp_ids = None
        self.pupil_review_records = []
        self.pupil_review_decisions = []
        self.classification_mode = "eeg_emg"
        self.eeg_emg_state_epoch = None
        self.eeg_emg_state_10hz = None
        self._reset_plot_view_on_next_refresh = False

        self.initUI()

    def initUI(self):
        self.setWindowTitle("Sleep State GUI")
        centralWidget = QWidget()
        self.setCentralWidget(centralWidget)
        mainLayout = QHBoxLayout(centralWidget)

        controlsContainer = QWidget()
        controlsLayout = QVBoxLayout(controlsContainer)
        controlsLayout.setContentsMargins(4, 4, 4, 4)
        controlsLayout.setSpacing(4)

        # The controls are taller than the available viewport on shorter
        # screens. Keep their natural height and let the user scroll the left
        # pane instead of allowing the lower controls to be clipped.
        controlsScrollArea = QScrollArea()
        controlsScrollArea.setWidgetResizable(True)
        controlsScrollArea.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        controlsScrollArea.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        controlsScrollArea.setWidget(controlsContainer)

        plotsContainer = QWidget()
        plotsLayout = QVBoxLayout(plotsContainer)
        plotsLayout.setContentsMargins(0, 0, 0, 0)

        mainLayout.addWidget(controlsScrollArea, 1)
        mainLayout.addWidget(plotsContainer, 4)

        def add_group(title):
            group = QtWidgets.QGroupBox(title)
            group_layout = QtWidgets.QGridLayout(group)
            group_layout.setContentsMargins(6, 8, 6, 6)
            group_layout.setHorizontalSpacing(6)
            group_layout.setVerticalSpacing(3)
            controlsLayout.addWidget(group)
            return group_layout

        # --- Data and scoring ---
        dataLayout = add_group("Data and scoring")
        self.userIdEdit = ClipboardSafeLineEdit()
        self.userIdEdit.setPlaceholderText("Enter User ID")
        try:
            detected_user_id = getpass.getuser().strip()
        except Exception:
            detected_user_id = ""
        self.userIdEdit.setText(detected_user_id or DEFAULT_USER_ID)
        self.expIdEdit = ClipboardSafeLineEdit()
        self.expIdEdit.setPlaceholderText("Enter Experiment ID")
        self.expIdEdit.setText(DEFAULT_EXP_ID)
        dataLayout.addWidget(QLabel("User ID:"), 0, 0)
        dataLayout.addWidget(self.userIdEdit, 0, 1)
        dataLayout.addWidget(QLabel("Exp ID:"), 0, 2)
        dataLayout.addWidget(self.expIdEdit, 0, 3)
        self.loadButton = QPushButton("Load Data")
        self.loadButton.clicked.connect(self.loadData)
        self.scoreButton = QPushButton("Run Sleep Scoring")
        self.scoreButton.clicked.connect(self.runSleepScoringClicked)
        self.simulationCheck = QCheckBox("Simulated EEG/EMG")
        self.simulationCheck.toggled.connect(self.onSimModeToggled)
        self.simulationLabel = QLabel("")
        self.simulationLabel.setFixedWidth(120)
        self.simulationLabel.setStyleSheet("color: gray;")
        dataLayout.addWidget(self.loadButton, 1, 0)
        dataLayout.addWidget(self.scoreButton, 1, 1)
        dataLayout.addWidget(self.simulationCheck, 1, 2)
        dataLayout.addWidget(self.simulationLabel, 1, 3)

        # --- Timeline, selection, and playback ---
        timelineLayout = add_group("Timeline and playback")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self.updateFrame)
        self.currentStateLabel = QLabel("Sleep state: —")
        self.currentStateLabel.setMinimumWidth(140)
        self.currentStateLabel.setToolTip("Sleep state associated with the current timeline timestamp")
        timelineLayout.addWidget(self.slider, 0, 0, 1, 3)
        timelineLayout.addWidget(self.currentStateLabel, 0, 3)
        self.setSelectionStartButton = QPushButton("Set start")
        self.setSelectionStartButton.setEnabled(False)
        self.setSelectionStartButton.setToolTip("Set the selection start at the current timeline position")
        self.setSelectionStartButton.clicked.connect(self._set_selection_start_from_slider)
        self.setSelectionEndButton = QPushButton("Set end")
        self.setSelectionEndButton.setEnabled(False)
        self.setSelectionEndButton.setToolTip("Set the selection end at the current timeline position")
        self.setSelectionEndButton.clicked.connect(self._set_selection_end_from_slider)
        self.playButton = QPushButton("Play")
        self.playButton.setEnabled(False)
        self.playButton.clicked.connect(self.startPlayback)
        self.stopButton = QPushButton("Stop")
        self.stopButton.setEnabled(False)
        self.stopButton.clicked.connect(self.stopPlayback)
        self.frameJumpEdit = QLineEdit()
        self.frameJumpEdit.setPlaceholderText("Time (s)")
        self.frameJumpEdit.setFixedWidth(82)
        self.frameJumpEdit.setEnabled(False)
        self.frameJumpEdit.returnPressed.connect(self.jumpToTypedFrame)
        self.centerViewBtn = QPushButton("Jump to View Center")
        self.centerViewBtn.setEnabled(False)
        self.centerViewBtn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        timelineLayout.addWidget(self.setSelectionStartButton, 1, 0)
        timelineLayout.addWidget(self.setSelectionEndButton, 1, 1)
        timelineLayout.addWidget(self.playButton, 1, 2)
        timelineLayout.addWidget(self.stopButton, 1, 3)
        timelineLayout.addWidget(QLabel("Current / Go to:"), 2, 0)
        timelineLayout.addWidget(self.frameJumpEdit, 2, 1)
        timelineLayout.addWidget(self.centerViewBtn, 2, 2, 1, 2)

        # --- Eye videos ---
        videoLayout = add_group("Eye videos")
        self.leftVideoLabel = VideoDisplayLabel("left", on_double_click=self.onVideoLabelDoubleClicked)
        self.leftVideoLabel.setText("Left Eye Video")
        self.leftVideoLabel.setFixedSize(240, 120)
        self.leftVideoLabel.setToolTip("Double-click to set/clear zoom crop")
        self.rightVideoLabel = VideoDisplayLabel("right", on_double_click=self.onVideoLabelDoubleClicked)
        self.rightVideoLabel.setText("Right Eye Video")
        self.rightVideoLabel.setFixedSize(240, 120)
        self.rightVideoLabel.setToolTip("Double-click to set/clear zoom crop")
        videoLayout.addWidget(self.leftVideoLabel, 0, 0, 1, 2)
        videoLayout.addWidget(self.rightVideoLabel, 0, 2, 1, 2)
        self.showVideosCheck = QCheckBox("Show eye videos")
        self.showVideosCheck.setChecked(True)
        self.showVideosCheck.setEnabled(False)
        self.showVideosCheck.toggled.connect(self.onShowVideosToggled)
        self.showOverlayCheck = QCheckBox("Show pupil overlay")
        self.showOverlayCheck.setChecked(True)
        self.showOverlayCheck.setEnabled(False)
        self.showOverlayCheck.toggled.connect(self.onOverlayToggled)
        self.motionSmoothSpin = QDoubleSpinBox()
        self.motionSmoothSpin.setRange(0.0, 5.0)
        self.motionSmoothSpin.setSingleStep(0.1)
        self.motionSmoothSpin.setValue(self.motion_smoothing_secs)
        self.motionSmoothSpin.setFixedWidth(82)
        self.motionSmoothSpin.valueChanged.connect(self.onMotionSmoothingChanged)
        videoLayout.addWidget(self.showVideosCheck, 1, 0)
        videoLayout.addWidget(self.showOverlayCheck, 1, 1)
        videoLayout.addWidget(QLabel("Motion smoothing (s):"), 1, 2)
        videoLayout.addWidget(self.motionSmoothSpin, 1, 3)

        # --- Plot display ---
        displayLayout = add_group("Plot display")
        self.satPercentEdit = QLineEdit("90")
        self.satPercentEdit.setFixedWidth(55)
        self.satPercentEdit.setEnabled(False)
        self.satPercentEdit.editingFinished.connect(self._on_sat_percent_changed)
        displayLayout.addWidget(QLabel("Spectrogram saturation (% 0–20 Hz):"), 0, 0)
        displayLayout.addWidget(self.satPercentEdit, 0, 1)
        displayLayout.addWidget(QLabel("Locomotion SD (mask):"), 0, 2)
        self.locSdEdit = QLineEdit("10")
        self.locSdEdit.setFixedWidth(55)
        self.locSdEdit.setEnabled(False)
        self.locSdEdit.editingFinished.connect(self.plotTraces)
        displayLayout.addWidget(self.locSdEdit, 0, 3)
        displayLayout.addWidget(QLabel("Show lines:"), 1, 0)
        for column, (key, label) in enumerate([
            ("pupil_left", "Left pupil"), ("pupil_right", "Right pupil"),
            ("emg", "EMG"), ("wheel", "Wheel"), ("motion", "Motion"),
            ("eeg", "EEG"), ("low_freq", "Low-freq"), ("ratio", "Ratio"), ("state", "State"),
        ], start=1):
            cb = QCheckBox(label)
            cb.setChecked(True)
            cb.toggled.connect(lambda checked, k=key: self._on_line_visibility_toggled(k, checked))
            self._line_visibility_checkboxes[key] = cb
            displayLayout.addWidget(cb, 1 + (column - 1) // 5, 1 + (column - 1) % 5)
        self.specMinLabel = QLabel("Spec min pct: 5.0")
        self.specRangeMinSlider = QSlider(Qt.Orientation.Horizontal)
        self.specRangeMinSlider.setRange(0, 1000)
        self.specRangeMinSlider.setValue(50)
        self.specRangeMinSlider.setEnabled(False)
        self.specRangeMinSlider.valueChanged.connect(self._on_spec_min_slider_changed)
        self.specMaxLabel = QLabel("Spec max pct: 95.0")
        self.specRangeMaxSlider = QSlider(Qt.Orientation.Horizontal)
        self.specRangeMaxSlider.setRange(0, 1000)
        self.specRangeMaxSlider.setValue(950)
        self.specRangeMaxSlider.setEnabled(False)
        self.specRangeMaxSlider.valueChanged.connect(self._on_spec_max_slider_changed)
        displayLayout.addWidget(self.specMinLabel, 3, 0)
        displayLayout.addWidget(self.specRangeMinSlider, 3, 1, 1, 4)
        displayLayout.addWidget(self.specMaxLabel, 4, 0)
        displayLayout.addWidget(self.specRangeMaxSlider, 4, 1, 1, 4)

        # --- Classification and review ---
        classificationLayout = add_group("Classification and review")
        self.modeThresholdButton = QRadioButton("Threshold mode")
        self.modeSelectionButton = QRadioButton("Selection mode")
        self.modeGroup = QButtonGroup(self)
        self.modeGroup.addButton(self.modeThresholdButton)
        self.modeGroup.addButton(self.modeSelectionButton)
        self.modeSelectionButton.setChecked(True)
        self.modeThresholdButton.setEnabled(False)
        self.modeSelectionButton.setEnabled(False)
        self.modeGroup.buttonToggled.connect(self.onModeToggled)
        self.autoRescoreCheck = QCheckBox("Auto rescore")
        self.autoRescoreCheck.setEnabled(False)
        self.histogramButton = QPushButton("Show distributions")
        self.histogramButton.setEnabled(False)
        self.histogramButton.clicked.connect(self.show_threshold_histogram_dialog)
        self.nremPupilScoringButton = QPushButton("NREM pupil scoring")
        self.nremPupilScoringButton.setEnabled(False)
        self.nremPupilScoringButton.clicked.connect(self.show_nrem_pupil_scoring_dialog)
        self.pupilClassifierButton = QPushButton("Run pupil calibration")
        self.pupilClassifierButton.setEnabled(False)
        self.pupilClassifierButton.clicked.connect(self.open_or_run_pupil_addon)
        self.sleepStateReviewButton = QPushButton("Sleep-state review")
        self.sleepStateReviewButton.setEnabled(False)
        self.sleepStateReviewButton.clicked.connect(self.show_sleep_state_review_dialog)
        self.classificationModeCombo = QComboBox()
        self.classificationModeCombo.addItems(["EEG/EMG", "Pupil-only", "Combined", "Reviewed combined"])
        self.classificationModeCombo.setEnabled(False)
        self.classificationModeCombo.currentIndexChanged.connect(self._on_classification_mode_changed)
        self.revertThresholdsButton = QPushButton("Revert thresholds")
        self.revertThresholdsButton.setEnabled(False)
        self.revertThresholdsButton.clicked.connect(self.revertThresholdsToSaved)
        classificationLayout.addWidget(self.modeThresholdButton, 0, 0)
        classificationLayout.addWidget(self.modeSelectionButton, 0, 1)
        classificationLayout.addWidget(self.autoRescoreCheck, 0, 2)
        for index, widget in enumerate([
            self.histogramButton, self.nremPupilScoringButton,
            self.pupilClassifierButton, self.sleepStateReviewButton,
        ]):
            widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            classificationLayout.addWidget(
                widget, 1 + index // 2, 2 * (index % 2), 1, 2
            )
        classificationLayout.addWidget(QLabel("Mode:"), 3, 0)
        classificationLayout.addWidget(self.classificationModeCombo, 3, 1, 1, 2)
        classificationLayout.addWidget(self.revertThresholdsButton, 3, 3)

        # --- Scoring parameters ---
        scoringLayout = add_group("Scoring parameters")
        scoringLayout.addWidget(QLabel("Delta band (Hz):"), 0, 0)
        self.deltaBandLowEdit = QLineEdit(f"{DEFAULT_DELTA_BAND[0]:.1f}")
        self.deltaBandLowEdit.setFixedWidth(55)
        self.deltaBandLowEdit.setEnabled(False)
        self.deltaBandHighEdit = QLineEdit(f"{DEFAULT_DELTA_BAND[1]:.1f}")
        self.deltaBandHighEdit.setFixedWidth(55)
        self.deltaBandHighEdit.setEnabled(False)
        scoringLayout.addWidget(self.deltaBandLowEdit, 0, 1)
        scoringLayout.addWidget(QLabel("to"), 0, 2)
        scoringLayout.addWidget(self.deltaBandHighEdit, 0, 3)
        scoringLayout.addWidget(QLabel("Theta band (Hz):"), 1, 0)
        self.thetaBandLowEdit = QLineEdit(f"{DEFAULT_THETA_BAND[0]:.1f}")
        self.thetaBandLowEdit.setFixedWidth(55)
        self.thetaBandLowEdit.setEnabled(False)
        self.thetaBandHighEdit = QLineEdit(f"{DEFAULT_THETA_BAND[1]:.1f}")
        self.thetaBandHighEdit.setFixedWidth(55)
        self.thetaBandHighEdit.setEnabled(False)
        scoringLayout.addWidget(self.thetaBandLowEdit, 1, 1)
        scoringLayout.addWidget(QLabel("to"), 1, 2)
        scoringLayout.addWidget(self.thetaBandHighEdit, 1, 3)
        scoringLayout.addWidget(QLabel("Low-freq max (Hz):"), 2, 0)
        self.lowFreqMaxEdit = QLineEdit(f"{DEFAULT_LOW_FREQ_MAX_HZ:.1f}")
        self.lowFreqMaxEdit.setFixedWidth(55)
        self.lowFreqMaxEdit.setEnabled(False)
        scoringLayout.addWidget(self.lowFreqMaxEdit, 2, 1)
        scoringLayout.addWidget(QLabel("Min sleep (s):"), 2, 2)
        self.minSleepStateEdit = QLineEdit(f"{DEFAULT_MIN_SLEEP_STATE_SEC:.1f}")
        self.minSleepStateEdit.setFixedWidth(55)
        self.minSleepStateEdit.editingFinished.connect(self._on_classification_rule_changed)
        scoringLayout.addWidget(self.minSleepStateEdit, 2, 3)
        self.remOnlyFromNremCheck = QCheckBox("Only allow NREM -> REM")
        self.remOnlyFromNremCheck.setChecked(True)
        self.remOnlyFromNremCheck.toggled.connect(self._on_classification_rule_changed)
        scoringLayout.addWidget(self.remOnlyFromNremCheck, 3, 0, 1, 4)

        # --- State assignment and thresholds ---
        stateLayout = add_group("State assignment and thresholds")
        stateLayout.addWidget(QLabel("Assign state:"), 0, 0)
        self.stateButtonsLayout = QHBoxLayout()
        stateLayout.addLayout(self.stateButtonsLayout, 0, 1, 1, 3)
        self.state_buttons = []
        thresholdPanel = QWidget()
        thresholdPanelLayout = QtWidgets.QGridLayout(thresholdPanel)
        thresholdPanelLayout.setContentsMargins(0, 0, 0, 0)
        thresholdPanelLayout.setHorizontalSpacing(6)
        thresholdPanelLayout.setVerticalSpacing(2)
        thresholdPanelLayout.addWidget(QLabel("Thresholds"), 0, 0, 1, 3)
        self.emgThresholdEdit = QLineEdit("")
        self.lowFreqThresholdEdit = QLineEdit("")
        self.ratioThresholdEdit = QLineEdit("")
        self.locomotionThresholdEdit = QLineEdit(f"{DEFAULT_LOCOMOTION_THRESHOLD:.4g}")
        for edit in [
            self.emgThresholdEdit, self.lowFreqThresholdEdit,
            self.ratioThresholdEdit, self.locomotionThresholdEdit,
        ]:
            edit.setFixedWidth(82)
            edit.setEnabled(False)
            edit.editingFinished.connect(self._on_threshold_text_edit_finished)
        self.locomotionThresholdEdit.setEnabled(True)
        self._threshold_revert_buttons = {
            "emg_rms_threshold": QPushButton("Revert"),
            "low_freq_threshold": QPushButton("Revert"),
            "theta_delta_ratio_threshold": QPushButton("Revert"),
            "locomotion_threshold": QPushButton("Revert"),
        }
        for key, btn in self._threshold_revert_buttons.items():
            btn.setEnabled(False)
            btn.setFixedWidth(62)
            btn.clicked.connect(lambda _, k=key: self._revert_single_threshold(k))
        for row, label, edit, key in [
            (1, "EMG", self.emgThresholdEdit, "emg_rms_threshold"),
            (2, "Low-freq", self.lowFreqThresholdEdit, "low_freq_threshold"),
            (3, "Theta ratio", self.ratioThresholdEdit, "theta_delta_ratio_threshold"),
            (4, "Locomotion", self.locomotionThresholdEdit, "locomotion_threshold"),
        ]:
            thresholdPanelLayout.addWidget(QLabel(label), row, 0)
            thresholdPanelLayout.addWidget(edit, row, 1)
            thresholdPanelLayout.addWidget(self._threshold_revert_buttons[key], row, 2)
        self.excludeLocomotionCheck = QCheckBox("Exclude locomotion epochs from EEG thresholds and plots")
        self.excludeLocomotionCheck.setChecked(False)
        self.excludeLocomotionCheck.toggled.connect(self._on_locomotion_mask_toggled)
        thresholdPanelLayout.addWidget(self.excludeLocomotionCheck, 5, 0, 1, 3)
        self.excludeBroadbandArtifactCheck = QCheckBox("Exclude broadband artifact epochs from PCA, thresholds, and plots")
        self.excludeBroadbandArtifactCheck.setChecked(False)
        self.excludeBroadbandArtifactCheck.toggled.connect(self._on_broadband_artifact_toggled)
        thresholdPanelLayout.addWidget(self.excludeBroadbandArtifactCheck, 6, 0, 1, 3)
        stateLayout.addWidget(thresholdPanel, 1, 0, 1, 4)

        self.saveButton = QPushButton("Save scoring")
        self.saveButton.setEnabled(False)
        self.saveButton.clicked.connect(self.saveSleepScoring)
        self.saveButton.setMinimumHeight(40)
        self.saveButton.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.saveButton.setStyleSheet(
            "QPushButton { background-color: #2f6fbb; color: white; font-size: 14px; "
            "font-weight: 600; padding: 8px 10px; }"
            "QPushButton:disabled { background-color: #9bb7d6; color: #f3f3f3; }"
        )
        controlsLayout.addWidget(self.saveButton)
        self.rescoreButton = QPushButton("Rescore")
        self.rescoreButton.setEnabled(False)
        self.rescoreButton.clicked.connect(self.onRescoreClicked)
        self.rescoreButton.setStyleSheet(
            "QPushButton { background-color: #1f9d55; color: white; font-weight: 600; padding: 7px; }"
            "QPushButton:disabled { background-color: #8abf9f; color: #f3f3f3; }"
        )
        self.rescoreButton.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        controlsLayout.addWidget(self.rescoreButton)

        # Keep the control pane wide enough for its longest rows. Without an
        # explicit minimum, QScrollArea uses a small size hint and the
        # controls are clipped horizontally when the plot pane expands.
        controlsContainer.adjustSize()
        controls_width = controlsContainer.sizeHint().width()
        scrollbar_width = controlsScrollArea.style().pixelMetric(
            QtWidgets.QStyle.PixelMetric.PM_ScrollBarExtent
        )
        controlsScrollArea.setMinimumWidth(
            controls_width + 2 * controlsScrollArea.frameWidth() + scrollbar_width
        )

        # --- Matplotlib canvas ---
        self.figure = Figure(figsize=(8, 8))
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas.updateGeometry()
        plotsLayout.addWidget(self.canvas)

        # Toolbar retained (no functionality loss)
        self.toolbar = NavigationToolbar(self.canvas, self)
        plotsLayout.addWidget(self.toolbar)

        # --- shortcuts for state assignment (0–3) ---
        self.state_shortcuts = []
        self.state_shortcut_map = {}

    def onSimModeToggled(self, checked):
        checked = bool(checked)
        if checked:
            selection = self._prompt_for_simulation_sample()
            if selection is None:
                self.simulationCheck.blockSignals(True)
                self.simulationCheck.setChecked(False)
                self.simulationCheck.blockSignals(False)
                self.simulation_enabled = False
            else:
                self.simulation_enabled = True
        else:
            self.simulation_enabled = False
        self._update_simulation_label()

    def _prompt_for_simulation_sample(self):
        options = self._list_simulation_files()
        if not options:
            QMessageBox.warning(self, "Simulation data", "No sample_data files were found.")
            return None
        default_index = 0
        if self.simulated_sample_name in options:
            default_index = options.index(self.simulated_sample_name)
        selection, ok = QInputDialog.getItem(
            self,
            "Select simulated EEG/EMG",
            "Dataset:",
            options,
            default_index,
            False,
        )
        if not ok:
            return None
        path = os.path.join(self.sample_data_dir, selection)
        if not os.path.isfile(path):
            QMessageBox.warning(self, "Simulation data", f"Selected dataset is not available: {selection}")
            return None
        self.simulated_sample_name = selection
        self.simulated_sample_path = path
        return selection

    def _list_simulation_files(self):
        try:
            files = sorted(
                entry
                for entry in os.listdir(self.sample_data_dir)
                if entry.lower().endswith(".npz")
            )
        except Exception:
            files = []
        return files

    def _update_simulation_label(self):
        if self.simulation_enabled and self.simulated_sample_name:
            self.simulationLabel.setText(self.simulated_sample_name)
            self.simulationLabel.setToolTip("Simulated EEG/EMG data will be used for scoring.")
        else:
            self.simulationLabel.setText("")
            self.simulationLabel.setToolTip("")

    def _simulation_suffix(self):
        return "_sim" if self.simulation_enabled else ""

    def _simulation_npz_path(self):
        if self.simulation_enabled and self.simulated_sample_path:
            return self.simulated_sample_path
        return None

    def _sleep_state_basename(self):
        return f"sleep_state{self._simulation_suffix()}.pickle"

    def _sleep_state_path(self):
        processed_root = getattr(self, "exp_dir_processed", None)
        if not processed_root:
            return None
        return os.path.join(processed_root, "sleep_score", self._sleep_state_basename())

    # -----------------------------
    # Load data
    # -----------------------------
    def loadData(self):
        self._close_eye_video_caps()
        self.left_video_crop = None
        self.right_video_crop = None
        self.userID = self.userIdEdit.text().strip()
        self.expID = self.expIdEdit.text().strip()
        if not self.userID or not self.expID:
            QMessageBox.warning(self, "Input Error", "Please enter both User ID and Experiment ID")
            return

        # paths
        self.animalID, self.remote_repository_root, self.processed_root, \
            self.exp_dir_processed, self.exp_dir_raw = paths.find_paths(self.userID, self.expID)
        self.exp_dir_processed_recordings = os.path.join(self.exp_dir_processed, 'recordings')

        # metadata with state labels (if present)
        self.state_label_map = None
        metadata_path = os.path.join(self.exp_dir_processed, "metadata.pickle")
        if os.path.isfile(metadata_path):
            try:
                with open(metadata_path, "rb") as f:
                    metadata = pickle.load(f)
                if 'state_labels' in metadata:
                    self.state_label_map = dict(metadata['state_labels'])
            except Exception:
                pass

        # eye videos
        self.video_path_left = os.path.join(self.exp_dir_processed, f"{self.expID}_eye1_left.avi")
        self.video_path_right = os.path.join(self.exp_dir_processed, f"{self.expID}_eye1_right.avi")

        if not os.path.isfile(self.video_path_left):
            try:
                shutil.copyfile(os.path.join(self.exp_dir_raw, f"{self.expID}_eye1_left.avi"), self.video_path_left)
                shutil.copyfile(os.path.join(self.exp_dir_raw, f"{self.expID}_eye1_right.avi"), self.video_path_right)
            except Exception:
                QMessageBox.critical(self, "File Error", "Eye videos not found. Please check the paths.")
                return

        if not self._open_eye_video_caps():
            return

        # eye data (read-only)
        try:
            with open(os.path.join(self.exp_dir_processed_recordings, 'dlcEyeLeft.pickle'), "rb") as file:
                self.left_eyedat = pickle.load(file)
            with open(os.path.join(self.exp_dir_processed_recordings, 'dlcEyeRight.pickle'), "rb") as file:
                self.right_eyedat = pickle.load(file)
        except Exception:
            QMessageBox.critical(self, "Data Error", "Error loading pupil data.")
            return

        # eye_frame_times.npy (required)
        eye_times_path = os.path.join(self.exp_dir_processed_recordings, "eye_frame_times.npy")
        if not os.path.isfile(eye_times_path):
            QMessageBox.critical(self, "File Error", "eye_frame_times.npy not found in processed experiment folder.")
            return
        try:
            self.eye_frame_times = np.load(eye_times_path).astype(float)
        except Exception as e:
            QMessageBox.critical(self, "File Error", f"Error loading eye_frame_times.npy:\n{e}")
            return

        # sleep_state data (load or offer to generate)
        sleep_state_name = self._sleep_state_basename()
        sleep_state_path = os.path.join(self.exp_dir_processed, "sleep_score", sleep_state_name)
        sleep_state = None

        if os.path.isfile(sleep_state_path):
            try:
                with open(sleep_state_path, "rb") as f:
                    sleep_state = pickle.load(f)
            except Exception as e:
                reply = QMessageBox.question(
                    self,
                    "Sleep scoring error",
                    f"Error loading {sleep_state_name}:\n{e}\n\nDo you want to rerun sleep scoring now?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if reply == QMessageBox.StandardButton.Yes:
                    bands = self._parse_band_entries()
                    if bands is None:
                        return
                    delta_band_vals, theta_band_vals, low_freq_max_hz = bands
                    sleep_state = self._run_sleep_scoring_for_current_ids(
                        delta_band=delta_band_vals,
                        theta_band=theta_band_vals,
                        low_freq_max_hz=low_freq_max_hz,
                    )
                    if sleep_state is None:
                        return
                else:
                    QMessageBox.information(self, "Sleep scoring", "Load cancelled: sleep scoring data not available.")
                    return
        else:
            reply = QMessageBox.question(
                self,
                "Sleep scoring not found",
                f"{sleep_state_name} was not found.\nDo you want to run sleep scoring now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.Yes:
                bands = self._parse_band_entries()
                if bands is None:
                    return
                delta_band_vals, theta_band_vals, low_freq_max_hz = bands
                sleep_state = self._run_sleep_scoring_for_current_ids(
                    delta_band=delta_band_vals,
                    theta_band=theta_band_vals,
                    low_freq_max_hz=low_freq_max_hz,
                )
                if sleep_state is None:
                    return
            else:
                QMessageBox.information(self, "Sleep scoring", "Load cancelled: sleep scoring data not available.")
                return

        ok, err_msg = self._validate_sleep_state_dict(sleep_state, sleep_state_name)
        if not ok:
            reply = QMessageBox.question(
                self,
                "Sleep scoring file outdated",
                f"{err_msg}\nThis experiment needs to be rescored.\nRun sleep scoring now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                bands = self._parse_band_entries()
                if bands is None:
                    return
                delta_band_vals, theta_band_vals, low_freq_max_hz = bands
                sleep_state = self._run_sleep_scoring_for_current_ids(
                    delta_band=delta_band_vals,
                    theta_band=theta_band_vals,
                    low_freq_max_hz=low_freq_max_hz,
                )
                if sleep_state is None:
                    return
                ok, err_msg = self._validate_sleep_state_dict(sleep_state, sleep_state_name)
                if not ok:
                    QMessageBox.critical(
                        self,
                        "Sleep scoring error",
                        f"Rescoring did not produce a valid data file:\n{err_msg}",
                    )
                    return
            else:
                QMessageBox.information(self, "Sleep scoring", "Load cancelled: incompatible data.")
                return

        self.sleep_state_path = sleep_state_path

        self._populate_from_sleep_state(sleep_state, sleep_state_path)

    def _validate_sleep_state_dict(self, sleep_state, file_label=None):
        required_keys = [
            "emg_rms_10hz",
            "emg_rms_10hz_t",
            "wheel_10hz",
            "wheel_10hz_t",
            "face_motion_10hz",
            "face_motion_10hz_t",
            "eeg_10hz",
            "eeg_10hz_t",
            "state_epoch",
            "state_epoch_t",
            "state_10hz",
            "state_10hz_t",
            "epoch_t",
            "theta_power",
            "delta_power",
            "epoch_features",
        ]
        label = file_label or "sleep_state data"
        for key in required_keys:
            if key not in sleep_state:
                return False, f"{label} is missing '{key}'."

        epoch_features = sleep_state.get("epoch_features")
        if not isinstance(epoch_features, dict) or not epoch_features:
            return False, f"{label} has no cached epoch features."

        return True, ""

    def _run_sleep_scoring_for_current_ids(
        self,
        delta_band=None,
        theta_band=None,
        low_freq_max_hz=None,
        locomotion_threshold=None,
        min_sleep_state_sec=None,
        rem_only_from_nrem=None,
        save_output=True,
    ):
        progress_dialog = ScoringProgressDialog(self)
        progress_dialog.show()
        QApplication.processEvents()

        parsed_rules = self._parse_classification_rule_entries()
        if parsed_rules is None:
            progress_dialog.close()
            return None
        self.locomotion_threshold = parsed_rules["locomotion_threshold"]
        self.min_sleep_state_sec = parsed_rules["min_sleep_state_sec"]
        self.rem_only_from_nrem = parsed_rules["rem_only_from_nrem"]
        if locomotion_threshold is None:
            locomotion_threshold = parsed_rules["locomotion_threshold"]
        if min_sleep_state_sec is None:
            min_sleep_state_sec = parsed_rules["min_sleep_state_sec"]
        if rem_only_from_nrem is None:
            rem_only_from_nrem = parsed_rules["rem_only_from_nrem"]

        def _progress_cb(fraction, message):
            progress_dialog.update_progress(fraction, message)

        try:
            sleep_state = run_sleep_scoring(
                self.userID,
                self.expID,
                delta_band=delta_band,
                theta_band=theta_band,
                low_freq_max_hz=low_freq_max_hz,
                locomotion_threshold=locomotion_threshold,
                min_sleep_state_sec=min_sleep_state_sec,
                rem_only_from_nrem=rem_only_from_nrem,
                exclude_locomotion_epochs=bool(self.exclude_locomotion_epochs),
                exclude_broadband_artifacts=bool(self.exclude_broadband_artifacts),
                progress_callback=_progress_cb,
                simulated_npz=self._simulation_npz_path(),
                filename_suffix=self._simulation_suffix(),
                save_output=bool(save_output),
            )
        except Exception as e:
            QMessageBox.critical(self, "Sleep scoring error", f"Error running sleep scoring:\n{e}")
            return None
        finally:
            progress_dialog.close()
        if sleep_state is None:
            QMessageBox.critical(self, "Sleep scoring error", "run_sleep_scoring returned no data.")
            return None
        return sleep_state

    def _populate_from_sleep_state(self, sleep_state, sleep_state_path):
        self.sleep_state_path = sleep_state_path
        self.loaded_sleep_state = sleep_state

        # 10 Hz traces
        self.emg_rms_10hz = np.asarray(sleep_state['emg_rms_10hz'], dtype=float)
        self.emg_rms_10hz_t = np.asarray(sleep_state['emg_rms_10hz_t'], dtype=float)

        self.wheel_10hz = np.asarray(sleep_state['wheel_10hz'], dtype=float)
        self.wheel_10hz_t = np.asarray(sleep_state['wheel_10hz_t'], dtype=float)
        self.face_motion_10hz = np.asarray(sleep_state['face_motion_10hz'], dtype=float)
        self.face_motion_10hz_t = np.asarray(sleep_state['face_motion_10hz_t'], dtype=float)

        self.eeg_10hz = np.asarray(sleep_state['eeg_10hz'], dtype=float)
        self.eeg_10hz_t = np.asarray(sleep_state['eeg_10hz_t'], dtype=float)
        self.emg_10hz = np.asarray(sleep_state.get('emg_10hz', []), dtype=float)

        # epoch-level
        self.epoch_t = np.asarray(sleep_state['epoch_t'], dtype=float)
        self.theta_power = np.asarray(sleep_state['theta_power'], dtype=float)
        self.delta_power = np.asarray(sleep_state['delta_power'], dtype=float)

        # spectrogram
        self.eeg_spectrogram = np.asarray(sleep_state['eeg_spectrogram'], dtype=float)
        self.eeg_spectrogram_freqs = np.asarray(sleep_state['eeg_spectrogram_freqs'], dtype=float)
        self.eeg_spectrogram_t = np.asarray(sleep_state['eeg_spectrogram_t'], dtype=float)

        # state
        self.state_epoch = np.asarray(sleep_state['state_epoch'], dtype=int)
        self.state_epoch_t = np.asarray(sleep_state['state_epoch_t'], dtype=float)
        self.state_10hz = np.asarray(sleep_state['state_10hz'], dtype=int)
        self.state_10hz_t = np.asarray(sleep_state['state_10hz_t'], dtype=float)
        self.classification_mode = str(sleep_state.get("classification_mode", "eeg_emg"))
        # Older files may contain the former non-destructive pupil-addon mode.
        if self.classification_mode not in {"eeg_emg", "pupil_only", "combined", "reviewed_combined"}:
            self.classification_mode = "eeg_emg"
        archived_epoch = sleep_state.get("eeg_emg_state_epoch")
        archived_10hz = sleep_state.get("eeg_emg_state_10hz")
        self.eeg_emg_state_epoch = np.asarray(archived_epoch, dtype=np.int8) if archived_epoch is not None else None
        self.eeg_emg_state_10hz = np.asarray(archived_10hz, dtype=np.int8) if archived_10hz is not None else None
        self.pupil_nrem_diameter = np.asarray(sleep_state.get('pupil_nrem_diameter', []), dtype=float)
        self.pupil_nrem_category = np.asarray(sleep_state.get('pupil_nrem_category', []), dtype=np.int8)
        self.pupil_nrem_sextiles = np.asarray(sleep_state.get('pupil_nrem_sextiles', []), dtype=float)
        self.pupil_nrem_scoring_created = bool(
            sleep_state.get(
                'pupil_nrem_scoring_created',
                self.pupil_nrem_category.size == self.eye_frame_times.size and self.pupil_nrem_category.size > 0,
            )
        )
        self.pupil_classifier_result = sleep_state.get("pupil_classifier")
        self.pupil_classifier_calibration = (
            dict(self.pupil_classifier_result.get("calibration", {}))
            if isinstance(self.pupil_classifier_result, dict)
            else None
        )
        if isinstance(self.pupil_classifier_result, dict) and isinstance(self.pupil_classifier_calibration, dict):
            has_saved_cutoffs = self._valid_pupil_state_cutoffs(
                self.pupil_classifier_calibration.get(
                    "applied_state_cutoffs",
                    self.pupil_classifier_calibration.get("state_cutoffs"),
                )
            ) is not None
            has_pupil_only_result = (
                self.pupil_classifier_result.get("pupil_only_state_epoch") is not None
                and self.pupil_classifier_result.get("pupil_only_state_10hz") is not None
            )
            if has_saved_cutoffs and (not has_pupil_only_result or "combined_state_epoch" not in self.pupil_classifier_result):
                try:
                    self.pupil_classifier_result.update(
                        self._classify_current_pupil_result(self.pupil_classifier_calibration)
                    )
                except Exception:
                    # Keep loading non-destructive; the addon can still be run
                    # explicitly if this legacy result cannot be reconstructed.
                    pass
        saved_group = (
            self.pupil_classifier_calibration.get("exp_ids", [])
            if isinstance(self.pupil_classifier_calibration, dict)
            else []
        )
        current_id = str(getattr(self, "expID", "")).strip()
        saved_group = [str(value).strip() for value in saved_group if str(value).strip()]
        if current_id and current_id in saved_group:
            self.active_pupil_calibration_exp_ids = list(dict.fromkeys(saved_group))
        self.pupil_review_records = []
        self.pupil_review_decisions = list(
            self.pupil_classifier_result.get("review_decisions", [])
            if isinstance(self.pupil_classifier_result, dict)
            else []
        )
        if self.eeg_emg_state_epoch is None and isinstance(self.pupil_classifier_result, dict):
            nested_eeg = self.pupil_classifier_result.get("eeg_state_epoch")
            if nested_eeg is not None:
                self.eeg_emg_state_epoch = np.asarray(nested_eeg, dtype=np.int8).copy()
                self.eeg_emg_state_10hz = interp1d(
                    self.state_epoch_t,
                    self.eeg_emg_state_epoch,
                    kind="nearest",
                    bounds_error=False,
                    fill_value=(self.eeg_emg_state_epoch[0], self.eeg_emg_state_epoch[-1]),
                )(self.state_10hz_t).astype(np.int8)

        if self.pupil_nrem_diameter.size not in (0, self.eye_frame_times.size):
            self.pupil_nrem_diameter = np.array([], dtype=float)
        if self.pupil_nrem_category.size not in (0, self.eye_frame_times.size):
            self.pupil_nrem_category = np.array([], dtype=np.int8)
        self.artifact_epoch_mask = np.asarray(sleep_state.get('broadband_artifact_mask', []), dtype=bool)
        if self.artifact_epoch_mask.size != self.epoch_t.size and self.emg_10hz.size == self.eeg_10hz.size and self.eeg_10hz.size:
            self.artifact_epoch_mask = detect_broadband_artifact_epoch_mask(self.eeg_10hz, self.emg_10hz, epoch_len_samples=100)
        if self.artifact_epoch_mask.size != self.epoch_t.size:
            self.artifact_epoch_mask = np.zeros(self.epoch_t.size, dtype=bool)

        # thresholds
        self.emg_rms_threshold = float(sleep_state.get('emg_rms_threshold', np.nan))
        theta_ratio_thr = sleep_state.get('theta_ratio_threshold')
        if theta_ratio_thr is None:
            theta_ratio_thr = sleep_state.get('theta_delta_ratio_threshold')
        self.theta_delta_ratio_threshold = float(theta_ratio_thr if theta_ratio_thr is not None else np.nan)

        low_freq_candidates = [
            sleep_state.get("low_freq_threshold"),
            sleep_state.get("delta_power_threshold"),
        ]
        low_freq_thr = next(
            (float(val) for val in low_freq_candidates if val is not None and np.isfinite(float(val))),
            float(np.nan),
        )
        if not np.isfinite(low_freq_thr):
            stored_low_freq = np.asarray(sleep_state.get("low_freq_power", []), dtype=float)
            finite_low = stored_low_freq[np.isfinite(stored_low_freq)]
            if finite_low.size > 0:
                low_freq_thr = float(np.nanmedian(finite_low))
            else:
                low_freq_thr = 0.0
        self.low_freq_threshold = float(low_freq_thr)
        self.delta_power_threshold = float(self.low_freq_threshold)

        if not np.isfinite(self.emg_rms_threshold):
            self.emg_rms_threshold = float(np.nanmedian(self.emg_rms_10hz))
        if not np.isfinite(self.theta_delta_ratio_threshold):
            self.theta_delta_ratio_threshold = 2.0
        self.locomotion_threshold = float(
            sleep_state.get("locomotion_threshold", DEFAULT_LOCOMOTION_THRESHOLD)
        )
        if not np.isfinite(self.locomotion_threshold):
            self.locomotion_threshold = DEFAULT_LOCOMOTION_THRESHOLD
        min_sleep_state_sec = sleep_state.get("min_sleep_state_sec", DEFAULT_MIN_SLEEP_STATE_SEC)
        try:
            self.min_sleep_state_sec = float(min_sleep_state_sec)
        except Exception:
            self.min_sleep_state_sec = DEFAULT_MIN_SLEEP_STATE_SEC
        if not np.isfinite(self.min_sleep_state_sec) or self.min_sleep_state_sec < 0:
            self.min_sleep_state_sec = DEFAULT_MIN_SLEEP_STATE_SEC
        self.rem_only_from_nrem = bool(sleep_state.get("rem_only_from_nrem", True))
        self.exclude_locomotion_epochs = bool(sleep_state.get("exclude_locomotion_epochs", False))
        self.excludeLocomotionCheck.blockSignals(True)
        self.excludeLocomotionCheck.setChecked(self.exclude_locomotion_epochs)
        self.excludeLocomotionCheck.blockSignals(False)
        self.exclude_broadband_artifacts = bool(sleep_state.get('exclude_broadband_artifacts', False))
        self.excludeBroadbandArtifactCheck.blockSignals(True)
        self.excludeBroadbandArtifactCheck.setChecked(self.exclude_broadband_artifacts)
        self.excludeBroadbandArtifactCheck.blockSignals(False)
        self.left_video_crop = self._coerce_crop_rect(sleep_state.get("left_video_crop"))
        self.right_video_crop = self._coerce_crop_rect(sleep_state.get("right_video_crop"))

        stored_features = sleep_state.get("epoch_features")
        self.epoch_features_data = None
        if stored_features is not None:
            try:
                self.epoch_features_data = {
                    key: np.asarray(val, dtype=float)
                    for key, val in stored_features.items()
                }
            except Exception:
                self.epoch_features_data = None

        self.low_freq_power = np.asarray(sleep_state.get("low_freq_power", []), dtype=float)
        self.low_freq_power_smoothed = np.asarray(sleep_state.get("low_freq_power_smoothed", []), dtype=float)

        # fallback labels
        if self.state_label_map is None and 'state_labels' in sleep_state:
            labels_obj = sleep_state['state_labels']
            if isinstance(labels_obj, dict):
                self.state_label_map = dict(labels_obj)
            else:
                self.state_label_map = {i: str(name) for i, name in enumerate(labels_obj)}

        # band metadata
        delta_band = sleep_state.get("delta_band", DEFAULT_DELTA_BAND)
        theta_band = sleep_state.get("theta_band", DEFAULT_THETA_BAND)
        low_freq_max_hz = sleep_state.get("low_freq_max_hz", DEFAULT_LOW_FREQ_MAX_HZ)
        try:
            self.delta_band = (float(delta_band[0]), float(delta_band[1]))
        except Exception:
            self.delta_band = DEFAULT_DELTA_BAND
        try:
            self.theta_band = (float(theta_band[0]), float(theta_band[1]))
        except Exception:
            self.theta_band = DEFAULT_THETA_BAND
        try:
            self.low_freq_max_hz = float(low_freq_max_hz)
        except Exception:
            self.low_freq_max_hz = DEFAULT_LOW_FREQ_MAX_HZ
        if not np.isfinite(self.low_freq_max_hz) or self.low_freq_max_hz <= 0:
            self.low_freq_max_hz = DEFAULT_LOW_FREQ_MAX_HZ

        self.deltaBandLowEdit.setText(f"{self.delta_band[0]:.2f}")
        self.deltaBandHighEdit.setText(f"{self.delta_band[1]:.2f}")
        self.thetaBandLowEdit.setText(f"{self.theta_band[0]:.2f}")
        self.thetaBandHighEdit.setText(f"{self.theta_band[1]:.2f}")
        self.lowFreqMaxEdit.setText(f"{self.low_freq_max_hz:.2f}")
        self.minSleepStateEdit.setText(f"{self.min_sleep_state_sec:.4g}")
        self.remOnlyFromNremCheck.blockSignals(True)
        self.remOnlyFromNremCheck.setChecked(bool(self.rem_only_from_nrem))
        self.remOnlyFromNremCheck.blockSignals(False)
        for widget in [
            self.deltaBandLowEdit,
            self.deltaBandHighEdit,
            self.thetaBandLowEdit,
            self.thetaBandHighEdit,
            self.lowFreqMaxEdit,
        ]:
            widget.setEnabled(True)

        # debug spans
        video_min = float(np.nanmin(self.eye_frame_times))
        video_max = float(np.nanmax(self.eye_frame_times))

        time_arrays = [
            self.emg_rms_10hz_t,
            self.wheel_10hz_t,
            self.eeg_10hz_t,
            self.epoch_t,
            self.eeg_spectrogram_t,
            self.state_epoch_t,
            self.state_10hz_t,
        ]
        data_min = min(np.nanmin(a) for a in time_arrays if a.size > 0)
        data_max = max(np.nanmax(a) for a in time_arrays if a.size > 0)

        # slider over 10 Hz timeline
        self.total_frames = len(self.emg_rms_10hz_t)
        if self.total_frames <= 0:
            QMessageBox.critical(self, "Data Error", "emg_rms_10hz_t is empty.")
            return

        self.slider.setMinimum(0)
        self.slider.setMaximum(self.total_frames - 1)
        self.slider.setEnabled(True)
        self.setSelectionStartButton.setEnabled(True)
        self.setSelectionEndButton.setEnabled(True)
        self.playButton.setEnabled(True)
        self.stopButton.setEnabled(True)

        self.frameJumpEdit.setEnabled(True)
        self.centerViewBtn.setEnabled(True)
        self.frameJumpEdit.setText(f"{self.emg_rms_10hz_t[0]:.3f}")

        self.satPercentEdit.setEnabled(True)
        self.specRangeMinSlider.setEnabled(True)
        self.specRangeMaxSlider.setEnabled(True)
        self.locSdEdit.setEnabled(True)
        self.locomotionThresholdEdit.setEnabled(True)
        self.excludeLocomotionCheck.setEnabled(True)
        self.emgThresholdEdit.setEnabled(True)
        self.lowFreqThresholdEdit.setEnabled(True)
        self.ratioThresholdEdit.setEnabled(True)
        for btn in self._threshold_revert_buttons.values():
            btn.setEnabled(True)
        self.revertThresholdsButton.setEnabled(True)
        sat_pct = self._parse_saturation_percent()
        self.spec_range_manual = False
        self._set_spec_percentiles_from_saturation(sat_pct, update_sliders=True)
        self.modeThresholdButton.setEnabled(True)
        self.modeSelectionButton.setEnabled(True)
        self.modeSelectionButton.setChecked(True)
        self.autoRescoreCheck.setEnabled(True)
        self.autoRescoreCheck.setChecked(False)
        self.rescoreButton.setEnabled(True)
        self.histogramButton.setEnabled(True)
        self.saveButton.setEnabled(False)
        self.showVideosCheck.setEnabled(True)
        self.showOverlayCheck.setEnabled(True)
        self.showVideosCheck.blockSignals(True)
        self.showVideosCheck.setChecked(self.show_eye_videos)
        self.showVideosCheck.blockSignals(False)
        self.onShowVideosToggled(self.show_eye_videos)
        self.showOverlayCheck.blockSignals(True)
        self.showOverlayCheck.setChecked(self.show_pupil_overlay)
        self.showOverlayCheck.blockSignals(False)

        self.loaded = True
        self._update_pupil_scoring_controls()
        self._state_dirty = False
        self._capture_saved_threshold_values()
        self._sync_threshold_widgets_to_values()

        self._rebuild_epoch_features()

        # Older files may persist the artifact mode and mask before the
        # artifact-derived labels were applied.  Reconcile those labels on
        # load so the state plot is immediately consistent without requiring
        # a manual Rescore click.
        artifact_mask = np.asarray(self.artifact_epoch_mask, dtype=bool)
        if (
            self.exclude_broadband_artifacts
            and artifact_mask.size == self.epoch_t.size
            and np.any(artifact_mask)
            and self.state_epoch.size == artifact_mask.size
        ):
            locomotion_mask = build_locomotion_epoch_mask(
                self.epoch_features_data or {}, self.locomotion_threshold
            )
            expected_artifact_states = np.where(locomotion_mask, STATE_ACTIVE_WAKE, STATE_UNASSIGNED)
            if not np.array_equal(
                self.state_epoch[artifact_mask], expected_artifact_states[artifact_mask]
            ):
                self.rerun_classification()

        self._refresh_state_controls()
        self._update_save_button_state()
        self._reset_plot_view_on_next_refresh = True
        self.updateFrame()
        self.plotTraces()
        self._refresh_threshold_histogram_dialog()

    def _parse_band_entries(self):
        try:
            delta_low = float(self.deltaBandLowEdit.text())
            delta_high = float(self.deltaBandHighEdit.text())
            theta_low = float(self.thetaBandLowEdit.text())
            theta_high = float(self.thetaBandHighEdit.text())
            low_freq_max = float(self.lowFreqMaxEdit.text())
        except Exception:
            QMessageBox.warning(self, "Band input error", "Band values must be numeric.")
            return None

        if delta_low <= 0 or delta_high <= 0 or delta_high <= delta_low:
            QMessageBox.warning(self, "Band input error", "Delta band must be positive and low < high.")
            return None
        if theta_low <= 0 or theta_high <= 0 or theta_high <= theta_low:
            QMessageBox.warning(self, "Band input error", "Theta band must be positive and low < high.")
            return None
        if low_freq_max <= 0:
            QMessageBox.warning(self, "Band input error", "Low-freq max must be > 0.")
            return None

        return (delta_low, delta_high), (theta_low, theta_high), float(low_freq_max)

    def _reset_band_entries_to_defaults(self):
        """Reset fresh sleep scoring to the canonical spectral-band defaults."""
        self.deltaBandLowEdit.setText(f"{DEFAULT_DELTA_BAND[0]:.1f}")
        self.deltaBandHighEdit.setText(f"{DEFAULT_DELTA_BAND[1]:.1f}")
        self.thetaBandLowEdit.setText(f"{DEFAULT_THETA_BAND[0]:.1f}")
        self.thetaBandHighEdit.setText(f"{DEFAULT_THETA_BAND[1]:.1f}")
        self.lowFreqMaxEdit.setText(f"{DEFAULT_LOW_FREQ_MAX_HZ:.1f}")

    def _parse_classification_rule_entries(self):
        try:
            locomotion_threshold = float(self.locomotionThresholdEdit.text())
            min_sleep_state_sec = float(self.minSleepStateEdit.text())
        except Exception:
            QMessageBox.warning(self, "Classification input error", "Classification settings must be numeric.")
            return None

        if not np.isfinite(locomotion_threshold):
            QMessageBox.warning(self, "Classification input error", "Locomotion threshold must be finite.")
            return None
        if not np.isfinite(min_sleep_state_sec) or min_sleep_state_sec < 0:
            QMessageBox.warning(self, "Classification input error", "Min sleep duration must be >= 0.")
            return None

        return {
            "locomotion_threshold": float(locomotion_threshold),
            "min_sleep_state_sec": float(min_sleep_state_sec),
            "rem_only_from_nrem": bool(self.remOnlyFromNremCheck.isChecked()),
        }

    def _on_classification_rule_changed(self):
        settings = self._parse_classification_rule_entries()
        if settings is None:
            self.minSleepStateEdit.setText(f"{float(self.min_sleep_state_sec):.4g}")
            self.locomotionThresholdEdit.setText(f"{float(self.locomotion_threshold):.4g}")
            self.remOnlyFromNremCheck.blockSignals(True)
            self.remOnlyFromNremCheck.setChecked(bool(self.rem_only_from_nrem))
            self.remOnlyFromNremCheck.blockSignals(False)
            return

        self.locomotion_threshold = settings["locomotion_threshold"]
        self.min_sleep_state_sec = settings["min_sleep_state_sec"]
        self.rem_only_from_nrem = settings["rem_only_from_nrem"]

        if self.loaded:
            if self._threshold_outside_slider_ranges():
                self._rebuild_threshold_widgets_for_current_values()
            self._sync_threshold_widgets_to_values()
            self._state_dirty = True
            self._update_save_button_state()
            self.rerun_classification()
            self.plotTraces()
            self._refresh_threshold_histogram_dialog()

    def _bands_changed(self, delta_band, theta_band, low_freq_max_hz):
        tol = 1e-6
        def diff(a, b):
            return abs(a - b) > tol
        if (
            diff(delta_band[0], self.delta_band[0])
            or diff(delta_band[1], self.delta_band[1])
            or diff(theta_band[0], self.theta_band[0])
            or diff(theta_band[1], self.theta_band[1])
            or diff(float(low_freq_max_hz), float(self.low_freq_max_hz))
        ):
            return True
        return False

    def _run_full_rescore_with_new_bands(self, delta_band, theta_band, low_freq_max_hz):
        previous_mode = self.classification_mode
        previous_pupil_result = (
            copy.deepcopy(self.pupil_classifier_result)
            if isinstance(self.pupil_classifier_result, dict)
            else None
        )
        previous_review_decisions = copy.deepcopy(self.pupil_review_decisions)
        sleep_state = self._run_sleep_scoring_for_current_ids(
            delta_band=delta_band,
            theta_band=theta_band,
            low_freq_max_hz=low_freq_max_hz,
            save_output=False,
        )
        if sleep_state is None:
            return
        sleep_state_path = self._sleep_state_path()
        self._populate_from_sleep_state(sleep_state, sleep_state_path)
        if previous_pupil_result is not None:
            self.pupil_classifier_result = previous_pupil_result
            self.pupil_review_decisions = previous_review_decisions
            self.classification_mode = previous_mode
            self._apply_rescored_eeg_state(sleep_state["state_epoch"])
        self._state_dirty = True
        self._update_save_button_state()
        QMessageBox.information(
            self,
            "Sleep scoring",
            "Data reloaded with updated delta/theta bands and low-freq max.",
        )

    def runSleepScoringClicked(self):
        user_id = self.userIdEdit.text().strip()
        exp_id = self.expIdEdit.text().strip()
        if not user_id or not exp_id:
            QMessageBox.warning(self, "Input Error", "Please enter both User ID and Experiment ID")
            return

        try:
            paths.find_paths(user_id, exp_id)
        except Exception as e:
            QMessageBox.critical(self, "Path Error", f"Error resolving paths:\n{e}")
            return

        # A fresh run must not inherit spectral-band metadata loaded from an
        # older sleep_state file. Deliberate changes to an existing recording
        # remain available through the separate Rescore action.
        self._reset_band_entries_to_defaults()
        bands = self._parse_band_entries()
        if bands is None:
            return
        delta_band_vals, theta_band_vals, low_freq_max_hz = bands
        classification_settings = self._parse_classification_rule_entries()
        if classification_settings is None:
            return

        progress_dialog = ScoringProgressDialog(self)
        progress_dialog.show()
        QApplication.processEvents()

        success = False
        try:
            run_sleep_scoring(
                user_id,
                exp_id,
                delta_band=delta_band_vals,
                theta_band=theta_band_vals,
                low_freq_max_hz=low_freq_max_hz,
                locomotion_threshold=classification_settings["locomotion_threshold"],
                min_sleep_state_sec=classification_settings["min_sleep_state_sec"],
                rem_only_from_nrem=classification_settings["rem_only_from_nrem"],
                exclude_locomotion_epochs=bool(self.exclude_locomotion_epochs),
                exclude_broadband_artifacts=bool(self.exclude_broadband_artifacts),
                progress_callback=progress_dialog.update_progress,
                simulated_npz=self._simulation_npz_path(),
                filename_suffix=self._simulation_suffix(),
            )
            success = True
        except Exception as e:
            QMessageBox.critical(self, "Sleep scoring error", f"Error running sleep scoring:\n{e}")
        finally:
            progress_dialog.close()

        if success:
            QMessageBox.information(
                self,
                "Sleep scoring",
                "Sleep scoring finished successfully.\nYou can now press 'Load Data'.",
            )

    # -----------------------------
    # Timeline helpers
    # -----------------------------
    def _current_time(self, idx=None):
        if not self.loaded:
            return 0.0
        if idx is None:
            idx = self.slider.value()
        idx = max(0, min(int(idx), self.total_frames - 1))
        return float(self.emg_rms_10hz_t[idx])

    def _move_cursor_to_time(self, time_value):
        if not self.loaded or self.total_frames <= 0:
            return
        if not hasattr(self, "slider") or self.slider is None:
            return
        try:
            target = float(time_value)
        except Exception:
            return
        idx = int(np.argmin(np.abs(self.emg_rms_10hz_t - target)))
        idx = max(0, min(idx, self.total_frames - 1))
        self.slider.setValue(idx)

    def _update_current_state_label(self, timestamp):
        """Show the sleep state nearest to the current timeline timestamp."""
        state_times = np.asarray(getattr(self, "state_10hz_t", []), dtype=float)
        states = np.asarray(getattr(self, "state_10hz", []), dtype=int)
        n = min(state_times.size, states.size)
        if n == 0 or not np.isfinite(timestamp):
            state_text = "—"
        else:
            valid_times = state_times[:n]
            index = int(np.nanargmin(np.abs(valid_times - float(timestamp))))
            state_value = int(states[index])
            labels = self.state_label_map or {}
            state_text = labels.get(state_value, labels.get(str(state_value)))
            if state_text is None:
                state_text = {
                    STATE_UNASSIGNED: "unassigned",
                    STATE_ACTIVE_WAKE: "active wake",
                    STATE_QUIET_WAKE: "quiet wake",
                    STATE_NREM: "NREM",
                    STATE_REM: "REM",
                }.get(state_value, f"State {state_value}")

        self.currentStateLabel.setText(f"Sleep state: {state_text}")

    # -----------------------------
    # Video overlay
    # -----------------------------
    def overlay_plot(self, frame, position, eyeDat):
        if not self.show_pupil_overlay:
            return frame
        try:
            if (
                np.isnan(eyeDat['x'][position]) or
                np.isnan(eyeDat['y'][position]) or
                np.isnan(eyeDat['radius'][position])
            ):
                return frame
        except Exception:
            return frame

        color = (0, 0, 255)
        center = (int(eyeDat['x'][position]), int(eyeDat['y'][position]))
        radius = int(eyeDat['radius'][position])
        frame = cv2.circle(frame, center, radius, color, 2)
        return frame

    def playVideoFrame(self, frame_position, cap, eyedat, crop_rect=None):
        if cap is None or not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_position))
        ret, frame = cap.read()
        if not ret or frame is None:
            return None

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame[:, :, 0]
        p70 = np.percentile(frame, 70)
        frame[frame >= p70] = p70
        min_val = np.min(frame)
        max_val = np.max(frame)
        if max_val > min_val:
            frame = (frame - min_val) / (max_val - min_val) * 255
        frame = np.stack((frame,) * 3, axis=-1).astype(np.uint8)
        frame = self.overlay_plot(frame, int(frame_position), eyedat)
        sanitized_crop = self._sanitize_crop_rect(crop_rect, frame.shape)
        if sanitized_crop is not None:
            x, y, w, h = sanitized_crop
            frame = frame[y:y + h, x:x + w]
        return frame

    def onShowVideosToggled(self, checked):
        self.show_eye_videos = bool(checked)
        if hasattr(self, "leftVideoLabel") and self.leftVideoLabel is not None:
            self.leftVideoLabel.setVisible(self.show_eye_videos)
            if not self.show_eye_videos:
                self.leftVideoLabel.clear()
        if hasattr(self, "rightVideoLabel") and self.rightVideoLabel is not None:
            self.rightVideoLabel.setVisible(self.show_eye_videos)
            if not self.show_eye_videos:
                self.rightVideoLabel.clear()
        if self.show_eye_videos and self.loaded:
            self.updateFrame()

    def onOverlayToggled(self, checked):
        self.show_pupil_overlay = bool(checked)
        if self.show_eye_videos and self.loaded:
            self.updateFrame()

    def onMotionSmoothingChanged(self, value):
        try:
            self.motion_smoothing_secs = float(value)
        except Exception:
            self.motion_smoothing_secs = 0.5
        if self.loaded:
            self.plotTraces()

    def _is_line_visible(self, key):
        return bool(self.line_visibility.get(key, True))

    def _on_line_visibility_toggled(self, key, checked):
        self.line_visibility[key] = bool(checked)
        if self.loaded:
            self.plotTraces()

    def _sanitize_crop_rect(self, crop_rect, frame_shape):
        if crop_rect is None:
            return None
        try:
            x, y, w, h = crop_rect
            x = int(x)
            y = int(y)
            w = int(w)
            h = int(h)
        except Exception:
            return None
        if w <= 1 or h <= 1:
            return None
        frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
        x0 = max(0, min(x, frame_w - 1))
        y0 = max(0, min(y, frame_h - 1))
        x1 = max(x0 + 1, min(x0 + w, frame_w))
        y1 = max(y0 + 1, min(y0 + h, frame_h))
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, x1 - x0, y1 - y0

    @staticmethod
    def _coerce_crop_rect(crop_rect):
        if crop_rect is None:
            return None
        try:
            x, y, w, h = crop_rect
            x = int(x)
            y = int(y)
            w = int(w)
            h = int(h)
        except Exception:
            return None
        if w <= 1 or h <= 1:
            return None
        return (x, y, w, h)

    def onVideoLabelDoubleClicked(self, eye_key):
        if not self.loaded:
            return
        if eye_key not in ("left", "right"):
            return

        current_crop = self.left_video_crop if eye_key == "left" else self.right_video_crop
        if current_crop is not None:
            if eye_key == "left":
                self.left_video_crop = None
            else:
                self.right_video_crop = None
            self._state_dirty = True
            self._update_save_button_state()
            self.updateFrame()
            return

        t = self._current_time()
        if self.eye_frame_times is not None and self.eye_frame_times.size > 0:
            idx_frame = int(np.argmin(np.abs(self.eye_frame_times - t)))
        else:
            idx_frame = 0

        if eye_key == "left":
            sample_frame = self.playVideoFrame(idx_frame, self.left_video_cap, self.left_eyedat, crop_rect=None)
        else:
            sample_frame = self.playVideoFrame(idx_frame, self.right_video_cap, self.right_eyedat, crop_rect=None)

        if sample_frame is None:
            QMessageBox.warning(self, "Video crop", "Could not read a frame for crop selection.")
            return

        dialog = VideoCropDialog(sample_frame, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        selected = dialog.selected_rect()
        selected = self._sanitize_crop_rect(selected, sample_frame.shape)
        if selected is None:
            QMessageBox.warning(self, "Video crop", "Invalid crop selection.")
            return

        if eye_key == "left":
            self.left_video_crop = selected
        else:
            self.right_video_crop = selected
        self._state_dirty = True
        self._update_save_button_state()
        self.updateFrame()

    def _parse_saturation_percent(self):
        try:
            sat_pct = float(self.satPercentEdit.text())
        except Exception:
            sat_pct = 90.0
        sat_pct = min(max(sat_pct, 1.0), 99.0)
        return sat_pct

    def _update_spec_slider_labels(self):
        self.specMinLabel.setText(f"Spec min pct: {self.spec_min_percentile:.1f}")
        self.specMaxLabel.setText(f"Spec max pct: {self.spec_max_percentile:.1f}")

    def _set_spec_percentiles_from_saturation(self, sat_pct, update_sliders=True):
        low_p = (100.0 - float(sat_pct)) / 2.0
        high_p = 100.0 - low_p
        self.spec_min_percentile = min(max(low_p, 0.0), 100.0)
        self.spec_max_percentile = min(max(high_p, 0.0), 100.0)
        if self.spec_max_percentile <= self.spec_min_percentile:
            self.spec_max_percentile = min(100.0, self.spec_min_percentile + 0.1)
        if update_sliders:
            self._syncing_spec_sliders = True
            try:
                self.specRangeMinSlider.setValue(int(round(self.spec_min_percentile * 10.0)))
                self.specRangeMaxSlider.setValue(int(round(self.spec_max_percentile * 10.0)))
            finally:
                self._syncing_spec_sliders = False
        self._update_spec_slider_labels()

    def _on_sat_percent_changed(self):
        sat_pct = self._parse_saturation_percent()
        self.satPercentEdit.setText(f"{sat_pct:.1f}")
        # Editing saturation re-enables saturation-driven scaling.
        self.spec_range_manual = False
        self._set_spec_percentiles_from_saturation(sat_pct, update_sliders=True)
        if self.loaded:
            self.plotTraces()

    def _on_spec_min_slider_changed(self, raw_value):
        if self._syncing_spec_sliders:
            return
        new_min = float(raw_value) / 10.0
        max_p = float(self.spec_max_percentile)
        if new_min >= max_p:
            new_min = max(0.0, max_p - 0.1)
            self._syncing_spec_sliders = True
            try:
                self.specRangeMinSlider.setValue(int(round(new_min * 10.0)))
            finally:
                self._syncing_spec_sliders = False
        self.spec_min_percentile = new_min
        self.spec_range_manual = True
        self._update_spec_slider_labels()
        if self.loaded:
            self.plotTraces()

    def _on_spec_max_slider_changed(self, raw_value):
        if self._syncing_spec_sliders:
            return
        new_max = float(raw_value) / 10.0
        min_p = float(self.spec_min_percentile)
        if new_max <= min_p:
            new_max = min(100.0, min_p + 0.1)
            self._syncing_spec_sliders = True
            try:
                self.specRangeMaxSlider.setValue(int(round(new_max * 10.0)))
            finally:
                self._syncing_spec_sliders = False
        self.spec_max_percentile = new_max
        self.spec_range_manual = True
        self._update_spec_slider_labels()
        if self.loaded:
            self.plotTraces()

    def updateFrame(self):
        if not self.loaded:
            return

        start_total = time.perf_counter()
        timings = []
        last = start_total

        t = self._current_time()
        self._update_current_state_label(t)
        now = time.perf_counter()
        timings.append(("time_lookup", now - last))
        last = now

        if self.show_eye_videos:
            if self.eye_frame_times is not None and self.eye_frame_times.size > 0:
                idx_frame = int(np.argmin(np.abs(self.eye_frame_times - t)))
            else:
                idx_frame = 0

            frame_left = self.playVideoFrame(
                idx_frame,
                self.left_video_cap,
                self.left_eyedat,
                crop_rect=self.left_video_crop,
            )
            if frame_left is not None:
                frame_left_c = np.ascontiguousarray(frame_left)
                image_left = QtGui.QImage(
                    frame_left_c.data,
                    frame_left_c.shape[1],
                    frame_left_c.shape[0],
                    frame_left_c.strides[0],
                    QtGui.QImage.Format.Format_RGB888,
                ).copy()
                pixmap_left = QtGui.QPixmap.fromImage(image_left)
                self.leftVideoLabel.setPixmap(pixmap_left.scaled(self.leftVideoLabel.size(), Qt.AspectRatioMode.KeepAspectRatio))

            frame_right = self.playVideoFrame(
                idx_frame,
                self.right_video_cap,
                self.right_eyedat,
                crop_rect=self.right_video_crop,
            )
            if frame_right is not None:
                frame_right_c = np.ascontiguousarray(frame_right)
                image_right = QtGui.QImage(
                    frame_right_c.data,
                    frame_right_c.shape[1],
                    frame_right_c.shape[0],
                    frame_right_c.strides[0],
                    QtGui.QImage.Format.Format_RGB888,
                ).copy()
                pixmap_right = QtGui.QPixmap.fromImage(image_right)
                self.rightVideoLabel.setPixmap(pixmap_right.scaled(self.rightVideoLabel.size(), Qt.AspectRatioMode.KeepAspectRatio))

            video_end = time.perf_counter()
            timings.append(("video_render", video_end - last))
            last = video_end
        else:
            if self.leftVideoLabel is not None:
                self.leftVideoLabel.clear()
            if self.rightVideoLabel is not None:
                self.rightVideoLabel.clear()
            video_end = time.perf_counter()
            timings.append(("video_hidden", video_end - last))
            last = video_end

        if self.vlines:
            for vline in self.vlines:
                try:
                    vline.set_xdata([t, t])
                except Exception:
                    pass
            self.canvas.draw_idle()
        vline_end = time.perf_counter()
        timings.append(("vline_update", vline_end - last))
        last = vline_end

        if self.frameJumpEdit.isEnabled():
            self.frameJumpEdit.setText(f"{t:.3f}")
        frame_text_end = time.perf_counter()
        timings.append(("frame_text", frame_text_end - last))
        last = frame_text_end

        total_elapsed = time.perf_counter() - start_total

    def _close_eye_video_caps(self):
        for attr in ("left_video_cap", "right_video_cap"):
            cap = getattr(self, attr, None)
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
                setattr(self, attr, None)

    def _open_eye_video_caps(self):
        self._close_eye_video_caps()
        self.left_video_cap = cv2.VideoCapture(self.video_path_left)
        self.right_video_cap = cv2.VideoCapture(self.video_path_right)

        if (
            not self.left_video_cap.isOpened()
            or not self.right_video_cap.isOpened()
        ):
            QMessageBox.critical(
                self,
                "Video Error",
                "Unable to open one or both eye videos. Please verify the files.",
            )
            self._close_eye_video_caps()
            return False
        return True

    # -----------------------------
    # Playback
    # -----------------------------
    def startPlayback(self):
        if not self.loaded:
            return
        self.playing = True
        self.timer.start(33)

    def stopPlayback(self):
        self.playing = False
        self.timer.stop()

    def playFrame(self):
        if self.slider.value() < self.total_frames - 1:
            self.slider.setValue(self.slider.value() + 1)
        else:
            self.stopPlayback()

    def closeEvent(self, event):
        self._close_eye_video_caps()
        super().closeEvent(event)

    # -----------------------------
    # Navigation
    # -----------------------------
    def jumpToViewCenter(self):
        if not self.loaded or not self.figure.axes:
            return
        bottom_ax = self.figure.axes[-1]
        xmin, xmax = bottom_ax.get_xlim()
        center_time = 0.5 * (xmin + xmax)

        idx = int(np.argmin(np.abs(self.emg_rms_10hz_t - center_time)))
        idx = max(0, min(idx, self.total_frames - 1))
        self.slider.setValue(idx)

    def jumpToTypedFrame(self):
        if not self.loaded:
            return
        text = self.frameJumpEdit.text().strip()
        try:
            t = float(text)
        except ValueError:
            QMessageBox.warning(self, "Input Error", "Enter a valid time in seconds.")
            return

        idx = int(np.argmin(np.abs(self.emg_rms_10hz_t - t)))
        idx = max(0, min(idx, self.total_frames - 1))
        self.slider.setValue(idx)

    # -----------------------------
    # Span selection
    # -----------------------------
    def _selection_plot_axes(self):
        """Return the shared-time trace axes, excluding threshold sliders."""
        if self._axs is None:
            return []
        return [ax for ax in list(self._axs) if ax is not None]

    def _set_selection_endpoint_from_slider(self, is_start):
        if not self._selection_enabled():
            return
        current = self._snap_time_to_epoch_edge(self._current_time())
        if self.selection_range is None:
            start = end = current
        else:
            start, end = self.selection_range
        if is_start:
            start = current
        else:
            end = current
        self._set_selection_range(start, end, move_cursor=False)

    def _set_selection_start_from_slider(self):
        self._set_selection_endpoint_from_slider(is_start=True)

    def _set_selection_end_from_slider(self):
        self._set_selection_endpoint_from_slider(is_start=False)

    def _setup_span_selectors(self):
        for sp in self.span_selectors:
            try:
                sp.disconnect_events()
            except Exception:
                pass
        self.span_selectors = []

        def make_on_select(ax):
            def on_select(xmin, xmax):
                if not self.loaded or not self._selection_enabled():
                    return
                self._set_selection_range(xmin, xmax, patch_ax=ax)
            return on_select

        selector_props = dict(alpha=0.0, facecolor='none', edgecolor='none', linewidth=0)

        for ax in self.figure.axes:
            selector = SpanSelector(
                ax,
                make_on_select(ax),
                direction='horizontal',
                useblit=False,
                interactive=False,
                props=selector_props,
            )
            selector.set_active(self._selection_enabled())
            self.span_selectors.append(selector)

    def _normalize_selection_bounds(self, value_a, value_b):
        try:
            a_val = float(value_a)
            b_val = float(value_b)
        except Exception:
            return None
        start = min(a_val, b_val)
        end = max(a_val, b_val)
        if not np.isfinite(start) and np.isfinite(end):
            start = end
        if not np.isfinite(end) and np.isfinite(start):
            end = start
        if not np.isfinite(start):
            return None
        start = self._snap_time_to_epoch_edge(start)
        end = self._snap_time_to_epoch_edge(end)
        if start > end:
            end = start
        return start, end

    def _snap_time_to_epoch_edge(self, value):
        try:
            t = float(value)
        except Exception:
            return 0.0
        epoch_centers = getattr(self, "epoch_t", None)
        if epoch_centers is None or epoch_centers.size == 0:
            return t
        edges = self._compute_epoch_edges(epoch_centers)
        finite_edges = edges[np.isfinite(edges)]
        if finite_edges.size == 0:
            return t
        idx = int(np.argmin(np.abs(finite_edges - t)))
        return float(finite_edges[idx])

    def _create_selection_patch(self, ax, start, end):
        axes = self._selection_plot_axes()
        if not axes:
            return
        self._remove_selection_patch()
        for plot_ax in axes:
            try:
                patch = plot_ax.axvspan(start, end, color='yellow', alpha=0.3, zorder=5)
            except Exception:
                continue
            self.selection_patches.append(patch)
        self.selection_patch = self.selection_patches[0] if self.selection_patches else None
        self._selection_patch_axis_index = None

    def _remove_selection_patch(self):
        if self.selection_patches:
            for patch in self.selection_patches:
                try:
                    patch.remove()
                except Exception:
                    pass
        self.selection_patches = []
        if self.selection_patch is not None:
            try:
                self.selection_patch.remove()
            except Exception:
                pass
        self.selection_patch = None
        self._selection_patch_axis_index = None

    def _set_selection_range(self, start, end, patch_ax=None, move_cursor=True):
        bounds = self._normalize_selection_bounds(start, end)
        if bounds is None:
            return
        start, end = bounds
        xlim_snapshot = self._capture_axis_xlimits()
        self.selection_range = (start, end)
        self._create_selection_patch(patch_ax, start, end)
        self._sync_selection_lines_to_range()
        if move_cursor:
            self._move_cursor_to_time(start)
        self._restore_axis_xlimits(xlim_snapshot)
        if hasattr(self, "canvas") and self.canvas is not None:
            self.canvas.draw_idle()

    def _sync_selection_lines_to_range(self):
        if self.selection_range is None:
            base = self._snap_time_to_epoch_edge(self._current_time())
            start = end = base
        else:
            start, end = self.selection_range
        if self._selection_line_start is not None:
            self._selection_line_start.set_x(start, trigger_callback=False)
        if self._selection_line_end is not None:
            self._selection_line_end.set_x(end, trigger_callback=False)

    def _on_selection_line_changed(self, is_start, x):
        if not np.isfinite(x):
            return
        if self.selection_range is None:
            base = self._snap_time_to_epoch_edge(self._current_time())
            current_start = current_end = base
        else:
            current_start, current_end = self.selection_range
        if is_start:
            start = self._snap_time_to_epoch_edge(x)
            end = max(current_end, start)
        else:
            end = self._snap_time_to_epoch_edge(x)
            start = min(current_start, end)
        self._set_selection_range(start, end)

    def _setup_selection_vlines(self):
        self._remove_selection_vlines()
        axes = self._selection_plot_axes()
        if not axes:
            return
        if self.selection_range is not None:
            start, end = self.selection_range
        else:
            base = self._snap_time_to_epoch_edge(self._current_time())
            start = end = base
        self._selection_line_start = DraggableVLine(
            axes,
            start,
            color="cyan",
            linestyle="--",
            linewidth=1.5,
            tolerance_px=6,
            on_changed=lambda x: self._on_selection_line_changed(True, x),
            is_enabled_fn=self._selection_enabled,
        )
        self._selection_line_end = DraggableVLine(
            axes,
            end,
            color="magenta",
            linestyle="--",
            linewidth=1.5,
            tolerance_px=6,
            on_changed=lambda x: self._on_selection_line_changed(False, x),
            is_enabled_fn=self._selection_enabled,
        )
        self._sync_selection_lines_to_range()

    def _capture_axis_xlimits(self):
        axes = getattr(self.figure, "axes", None)
        if not axes:
            return None
        snapshot = []
        for ax in axes:
            try:
                snapshot.append((ax, ax.get_xlim()))
            except Exception:
                snapshot.append((ax, None))
        return snapshot

    def _restore_axis_xlimits(self, snapshot):
        if not snapshot:
            return
        for ax, limits in snapshot:
            if ax is None or limits is None:
                continue
            if len(limits) != 2:
                continue
            if not np.all(np.isfinite(limits)):
                continue
            try:
                ax.set_xlim(limits)
            except Exception:
                pass

    def _remove_selection_vlines(self):
        for vline in (self._selection_line_start, self._selection_line_end):
            if vline is not None:
                vline.disconnect()
        self._selection_line_start = None
        self._selection_line_end = None

    def _restore_selection_patch(self):
        if self.selection_range is None:
            return
        start, end = self.selection_range
        if not self._selection_plot_axes():
            return
        self._create_selection_patch(None, start, end)
        self._sync_selection_lines_to_range()
        if hasattr(self, "canvas") and self.canvas is not None:
            self.canvas.draw_idle()

    # -----------------------------
    # Helpers
    # -----------------------------
    @staticmethod
    def _zscore_safe(x):
        x = np.asarray(x, dtype=float)
        mu = np.nanmean(x)
        sigma = np.nanstd(x)
        if sigma == 0 or not np.isfinite(sigma):
            return np.zeros_like(x)
        return (x - mu) / sigma

    @staticmethod
    def _smooth_signal(x, window_samples):
        x = np.asarray(x, dtype=float)
        if window_samples <= 1 or x.size == 0:
            return x.copy()
        kernel = int(window_samples)
        if kernel <= 0:
            return x.copy()
        if kernel % 2 == 0:
            kernel += 1
        try:
            return signal.medfilt(x, kernel_size=kernel)
        except Exception:
            return x.copy()

    @staticmethod
    def _adaptive_savgol(x, base_window=11, poly=3):
        x = np.asarray(x, dtype=float)
        n = x.size
        if n < 3:
            return x.copy()
        win = min(int(base_window), n if n % 2 == 1 else n - 1)
        if win < poly + 2:
            return x.copy()
        return signal.savgol_filter(x, window_length=win, polyorder=poly, mode="nearest")

    def _compute_epoch_edges(self, epoch_centers):
        et = np.asarray(epoch_centers, dtype=float)
        n = et.size
        if n == 0:
            return np.array([0.0, 0.0], dtype=float)
        if n == 1:
            # arbitrary 10s width if only one epoch
            return np.array([et[0] - 5.0, et[0] + 5.0], dtype=float)

        mids = (et[:-1] + et[1:]) / 2.0
        first_edge = et[0] - (mids[0] - et[0])
        last_edge = et[-1] + (et[-1] - mids[-1])
        edges = np.concatenate(([first_edge], mids, [last_edge]))
        return edges

    def _epoch_mean_from_timeseries(self, t, x, epoch_centers):
        t = np.asarray(t, dtype=float)
        x = np.asarray(x, dtype=float)
        et = np.asarray(epoch_centers, dtype=float)

        edges = self._compute_epoch_edges(et)
        means = np.full(et.shape, np.nan, dtype=float)

        for i in range(et.size):
            t0, t1 = edges[i], edges[i + 1]
            mask = (t >= t0) & (t < t1) & np.isfinite(x)
            if np.any(mask):
                means[i] = float(np.mean(x[mask]))
        return means

    def _locomotion_epoch_mask(self):
        if not getattr(self, "exclude_locomotion_epochs", False):
            return np.zeros(np.asarray(getattr(self, "epoch_t", []), dtype=float).size, dtype=bool)
        features = getattr(self, "epoch_features_data", None) or {}
        return build_locomotion_epoch_mask(features, self.locomotion_threshold)

    def _selected_exclusion_epoch_mask(self):
        n = np.asarray(getattr(self, 'epoch_t', []), dtype=float).size
        if self.exclude_locomotion_epochs:
            features = getattr(self, 'epoch_features_data', None) or {}
            return build_locomotion_epoch_mask(features, self.locomotion_threshold)
        if self.exclude_broadband_artifacts and self.artifact_epoch_mask.size == n:
            return self.artifact_epoch_mask.copy()
        return np.zeros(n, dtype=bool)

    def _epoch_mask_for_times(self, times, epoch_mask):
        times = np.asarray(times, dtype=float)
        epoch_mask = np.asarray(epoch_mask, dtype=bool)
        if times.size == 0 or epoch_mask.size == 0:
            return np.zeros(times.size, dtype=bool)
        edges = self._compute_epoch_edges(np.asarray(self.epoch_t, dtype=float))
        if edges.size != epoch_mask.size + 1:
            return np.zeros(times.size, dtype=bool)
        indices = np.searchsorted(edges, times, side="right") - 1
        indices = np.clip(indices, 0, epoch_mask.size - 1)
        return epoch_mask[indices] & np.isfinite(times)

    def _threshold_distribution_values(self, data_attr):
        data = getattr(self, data_attr, None)
        values = np.asarray(data, dtype=float) if data is not None else np.array([], dtype=float)
        mask = self._selected_exclusion_epoch_mask()
        if mask.size == values.size and mask.size:
            values = values.copy()
            values[mask] = np.nan
        return values

    def _on_locomotion_mask_toggled(self, checked):
        self.exclude_locomotion_epochs = bool(checked)
        if checked:
            self.excludeBroadbandArtifactCheck.blockSignals(True)
            self.excludeBroadbandArtifactCheck.setChecked(False)
            self.excludeBroadbandArtifactCheck.blockSignals(False)
            self.exclude_broadband_artifacts = False
        if not self.loaded:
            return
        self._state_dirty = True
        self._update_save_button_state()
        self.rerun_classification()
        self.plotTraces()
        self._refresh_threshold_histogram_dialog()

    def _on_broadband_artifact_toggled(self, checked):
        self.exclude_broadband_artifacts = bool(checked)
        if checked:
            self.excludeLocomotionCheck.blockSignals(True)
            self.excludeLocomotionCheck.setChecked(False)
            self.excludeLocomotionCheck.blockSignals(False)
            self.exclude_locomotion_epochs = False
        if not self.loaded:
            return
        self._state_dirty = True
        self._update_save_button_state()
        self.rerun_classification()
        self.plotTraces()
        self._refresh_threshold_histogram_dialog()

    def _compute_epoch_motion_mask(self):
        """
        Masking only (existing behaviour).
        High = wheel_10hz > mean + N*std; any high sample in epoch marks moving.
        """
        if not hasattr(self, "wheel_10hz"):
            return np.zeros_like(self.epoch_t, dtype=bool)

        try:
            n_sd = float(self.locSdEdit.text())
        except Exception:
            n_sd = 10.0
        if n_sd < 0:
            n_sd = 0.0

        w = np.asarray(self.wheel_10hz, dtype=float)
        w_t = np.asarray(self.wheel_10hz_t, dtype=float)

        finite_mask = np.isfinite(w)
        if not np.any(finite_mask):
            return np.zeros_like(self.epoch_t, dtype=bool)

        mu = np.mean(w[finite_mask])
        sigma = np.std(w[finite_mask])
        if sigma <= 0 or not np.isfinite(sigma):
            return np.zeros_like(self.epoch_t, dtype=bool)

        thresh = mu + n_sd * sigma
        fast = np.zeros_like(w, dtype=bool)
        fast[finite_mask] = w[finite_mask] > thresh

        et = np.asarray(self.epoch_t, dtype=float)
        n_epoch = et.size
        epoch_moving = np.zeros(n_epoch, dtype=bool)
        if n_epoch == 0:
            return epoch_moving

        edges = self._compute_epoch_edges(et)
        for i in range(n_epoch):
            t0 = edges[i]
            t1 = edges[i + 1]
            mask = (w_t >= t0) & (w_t < t1)
            if np.any(fast[mask]):
                epoch_moving[i] = True

        return epoch_moving

    def _rebuild_epoch_features(self):
        """
        Build epoch-level features needed for interactive reclassification
        from the stored sleep_state fields.
        """
        stored = getattr(self, "epoch_features_data", None)
        if stored is not None:
            self.emg_rms_mean_by_epoch = np.asarray(
                stored.get("emg_rms_mean", []), dtype=float
            )
            self.wheel_speed_mean_by_epoch = np.asarray(
                stored.get("wheel_speed_mean", []), dtype=float
            )
            self.theta_delta_ratio_smoothed = np.asarray(
                stored.get("theta_delta_ratio_smoothed", []), dtype=float
            )
            self.delta_power_smoothed = np.asarray(
                stored.get("delta_power_smoothed", []), dtype=float
            )
            self.low_freq_power = np.asarray(
                stored.get("low_freq_power", []), dtype=float
            )
            self.low_freq_power_smoothed = np.asarray(
                stored.get("low_freq_power_smoothed", []), dtype=float
            )
            return

        # Epoch means for EMG RMS and wheel from 10Hz traces
        self.emg_rms_mean_by_epoch = self._epoch_mean_from_timeseries(
            self.emg_rms_10hz_t, self.emg_rms_10hz, self.epoch_t
        )
        self.wheel_speed_mean_by_epoch = self._epoch_mean_from_timeseries(
            self.wheel_10hz_t, self.wheel_10hz, self.epoch_t
        )

        theta_power = np.asarray(self.theta_power, dtype=float)
        delta_power = np.asarray(self.delta_power, dtype=float)

        ratio = theta_power / delta_power
        ratio[~np.isfinite(ratio)] = np.nan

        self.theta_delta_ratio_smoothed = self._adaptive_savgol(ratio, base_window=11)
        self.delta_power_smoothed = self._adaptive_savgol(delta_power, base_window=11)
        self.low_freq_power = np.array([], dtype=float)
        self.low_freq_power_smoothed = np.array([], dtype=float)

        self.epoch_features_data = build_epoch_feature_dict(
            self.epoch_t,
            theta_power,
            delta_power,
            self.emg_rms_mean_by_epoch,
            self.wheel_speed_mean_by_epoch,
            theta_delta_ratio=ratio,
            theta_delta_ratio_smoothed=self.theta_delta_ratio_smoothed,
            delta_power_smoothed=self.delta_power_smoothed,
        )
        self._refresh_threshold_histogram_dialog()

    # -----------------------------
    # Manual state assignment (no functionality loss)
    # -----------------------------
    def assign_state_key(self, state_value: int):
        if not self.loaded or self.selection_range is None:
            return
        if self.available_state_values and int(state_value) not in self.available_state_values:
            return
        tmin, tmax = self.selection_range

        mask_epoch = (self.state_epoch_t >= tmin) & (self.state_epoch_t <= tmax)
        self.state_epoch[mask_epoch] = int(state_value)

        mask_10 = (self.state_10hz_t >= tmin) & (self.state_10hz_t <= tmax)
        self.state_10hz[mask_10] = int(state_value)

        self._state_dirty = True
        self._update_save_button_state()

        self._update_state_axis_only()

    def rerun_classification(self):
        """
        Recompute state_epoch and state_10hz, then update only the state axis.
        """
        if not self.loaded:
            return
        if self.epoch_features_data is None:
            self._rebuild_epoch_features()
        thresholds = {
            "emg_rms_threshold": float(self.emg_rms_threshold),
            "theta_ratio_threshold": float(self.theta_delta_ratio_threshold),
            "theta_delta_ratio_threshold": float(self.theta_delta_ratio_threshold),
            "low_freq_threshold": float(self.low_freq_threshold),
            "delta_power_threshold": float(self.low_freq_threshold),
            "locomotion_threshold": float(self.locomotion_threshold),
        }
        try:
            state_epoch, _ = score_from_epoch_features(
                self.epoch_features_data,
                thresholds=thresholds,
                auto_thresholds=False,
                default_locomotion_threshold=float(self.locomotion_threshold),
                min_sleep_state_sec=float(self.min_sleep_state_sec),
                rem_only_from_nrem=bool(self.rem_only_from_nrem),
                exclude_locomotion_epochs=bool(self.exclude_locomotion_epochs),
                exclude_broadband_artifacts=bool(self.exclude_broadband_artifacts),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Rescore error", f"Error during rescoring:\n{exc}")
            return

        self._apply_rescored_eeg_state(state_epoch)

        self._state_dirty = True
        self._sync_threshold_widgets_to_values()
        self._update_state_axis_only()
        self._update_save_button_state()

    def _apply_rescored_eeg_state(self, state_epoch):
        """Update EEG/EMG state and rebuild the currently selected display mode."""
        eeg_epoch = np.asarray(state_epoch, dtype=np.int8).copy()
        eeg_10hz = interp1d(
            self.epoch_t,
            eeg_epoch,
            kind="nearest",
            bounds_error=False,
            fill_value=(eeg_epoch[0], eeg_epoch[-1]),
        )(self.state_10hz_t).astype(np.int8)
        self.eeg_emg_state_epoch = eeg_epoch.copy()
        self.eeg_emg_state_10hz = eeg_10hz.copy()

        result = self.pupil_classifier_result
        if not isinstance(result, dict):
            self.state_epoch = eeg_epoch
            self.state_10hz = eeg_10hz
            self.classification_mode = "eeg_emg"
            return

        result["eeg_state_epoch"] = eeg_epoch.copy()
        pupil_epoch = result.get("pupil_only_state_epoch")
        if pupil_epoch is None:
            self.state_epoch = eeg_epoch
            self.state_10hz = eeg_10hz
            self.classification_mode = "eeg_emg"
            return

        pupil_epoch = np.asarray(pupil_epoch, dtype=np.int8)
        fusion = combine_epoch_states(eeg_epoch, pupil_epoch)
        combined_epoch = np.asarray(fusion["state"], dtype=np.int8)
        reviewed_epoch = apply_epoch_review_decisions(
            combined_epoch,
            self.pupil_review_decisions,
        )
        result["combined_state_epoch"] = combined_epoch.copy()
        result["combined_disagreement_epoch"] = np.asarray(fusion["disagreement"], dtype=bool)
        result["combined_needs_review_epoch"] = np.asarray(fusion["needs_review"], dtype=bool)
        result["reviewed_combined_state_epoch"] = reviewed_epoch.copy()
        result["combined_state_10hz"] = interp1d(
            self.epoch_t,
            combined_epoch,
            kind="nearest",
            bounds_error=False,
            fill_value=(combined_epoch[0], combined_epoch[-1]),
        )(self.state_10hz_t).astype(np.int8)
        result["reviewed_combined_state_10hz"] = interp1d(
            self.epoch_t,
            reviewed_epoch,
            kind="nearest",
            bounds_error=False,
            fill_value=(reviewed_epoch[0], reviewed_epoch[-1]),
        )(self.state_10hz_t).astype(np.int8)

        if self.classification_mode == "pupil_only":
            return
        if self.classification_mode == "combined":
            self.state_epoch = combined_epoch
            self.state_10hz = result["combined_state_10hz"].copy()
        elif self.classification_mode == "reviewed_combined":
            self.state_epoch = reviewed_epoch
            self.state_10hz = result["reviewed_combined_state_10hz"].copy()
        else:
            self.state_epoch = eeg_epoch
            self.state_10hz = eeg_10hz
            self.classification_mode = "eeg_emg"

    def onRescoreClicked(self):
        if not self.loaded:
            return
        band_values = self._parse_band_entries()
        if band_values is None:
            return
        delta_band_vals, theta_band_vals, low_freq_max_hz = band_values
        saved_state = self.loaded_sleep_state if isinstance(self.loaded_sleep_state, dict) else {}
        saved_mask_setting = bool(saved_state.get("exclude_locomotion_epochs", False))
        try:
            saved_locomotion_threshold = float(
                saved_state.get("locomotion_threshold", self.locomotion_threshold)
            )
        except Exception:
            saved_locomotion_threshold = float(self.locomotion_threshold)
        cached_features = saved_state.get("epoch_features")
        feature_cache_needs_rebuild = not isinstance(cached_features, dict) or any(
            key not in cached_features
            for key in (
                "low_freq_power_smoothed_unmasked",
                "theta_delta_ratio_smoothed_unmasked",
            )
        )
        saved_artifact_setting = bool(saved_state.get('exclude_broadband_artifacts', False))
        feature_mask_changed = (
            saved_mask_setting != bool(self.exclude_locomotion_epochs)
            or saved_artifact_setting != bool(self.exclude_broadband_artifacts)
            or not np.isclose(
                saved_locomotion_threshold,
                float(self.locomotion_threshold),
                equal_nan=True,
            )
        )
        if (
            self._bands_changed(delta_band_vals, theta_band_vals, low_freq_max_hz)
            or feature_mask_changed
            or feature_cache_needs_rebuild
        ):
            self._run_full_rescore_with_new_bands(
                delta_band_vals, theta_band_vals, low_freq_max_hz
            )
        else:
            self.rerun_classification()

    def saveSleepScoring(self):
        if not self.loaded:
            return
        if not self.sleep_state_path:
            QMessageBox.warning(self, "Save error", "Sleep scoring path is unknown; load data first.")
            return

        sleep_state = dict(self.loaded_sleep_state) if isinstance(self.loaded_sleep_state, dict) else {}

        sleep_state["state_epoch"] = np.asarray(self.state_epoch, dtype=np.int8)
        sleep_state["state_epoch_t"] = np.asarray(self.state_epoch_t, dtype=np.float64)
        sleep_state["state_10hz"] = np.asarray(self.state_10hz, dtype=np.int8)
        sleep_state["state_10hz_t"] = np.asarray(self.state_10hz_t, dtype=np.float64)
        sleep_state["classification_mode"] = str(self.classification_mode)
        if self.eeg_emg_state_epoch is not None:
            sleep_state["eeg_emg_state_epoch"] = np.asarray(self.eeg_emg_state_epoch, dtype=np.int8)
        if self.eeg_emg_state_10hz is not None:
            sleep_state["eeg_emg_state_10hz"] = np.asarray(self.eeg_emg_state_10hz, dtype=np.int8)

        sleep_state["emg_rms_threshold"] = float(self.emg_rms_threshold)
        sleep_state["theta_ratio_threshold"] = float(self.theta_delta_ratio_threshold)
        sleep_state["theta_delta_ratio_threshold"] = float(self.theta_delta_ratio_threshold)
        sleep_state["low_freq_threshold"] = float(self.low_freq_threshold)
        sleep_state["delta_power_threshold"] = float(self.low_freq_threshold)
        sleep_state["locomotion_threshold"] = float(self.locomotion_threshold)
        sleep_state["exclude_locomotion_epochs"] = bool(self.exclude_locomotion_epochs)
        sleep_state["min_sleep_state_sec"] = float(self.min_sleep_state_sec)
        sleep_state["rem_only_from_nrem"] = bool(self.rem_only_from_nrem)
        sleep_state["low_freq_max_hz"] = float(self.low_freq_max_hz)
        sleep_state["left_video_crop"] = self._coerce_crop_rect(self.left_video_crop)
        sleep_state["right_video_crop"] = self._coerce_crop_rect(self.right_video_crop)

        sleep_state["pupil_nrem_scoring_created"] = bool(self.pupil_nrem_scoring_created)
        if self.pupil_nrem_scoring_created:
            pupil_analysis = self._compute_nrem_pupil_analysis(sleep_state)
            sleep_state["pupil_nrem_diameter"] = pupil_analysis["diameter"]
            sleep_state["pupil_nrem_category"] = pupil_analysis["category"]
            sleep_state["pupil_nrem_sextiles"] = pupil_analysis["sextiles"]
            sleep_state["pupil_nrem_category_labels"] = dict(NREMPupilDistributionDialog.CATEGORY_LABELS)
            sleep_state["pupil_nrem_analysis_version"] = 2

        if isinstance(self.pupil_classifier_result, dict):
            sleep_state["pupil_classifier"] = {
                key: (np.asarray(value) if isinstance(value, np.ndarray) else value)
                for key, value in self.pupil_classifier_result.items()
                if key != "review_records"
            }
            sleep_state["pupil_classifier"]["review_decisions"] = list(self.pupil_review_decisions)
            saved_cutoffs = sleep_state["pupil_classifier"].get("calibration", {}).get("applied_state_cutoffs")
            if saved_cutoffs is not None:
                sleep_state["pupil_state_cutoffs"] = list(saved_cutoffs)

        if self.epoch_features_data is not None:
            sleep_state["epoch_features"] = {
                key: np.asarray(val)
                for key, val in self.epoch_features_data.items()
            }

        try:
            with open(self.sleep_state_path, "wb") as f:
                pickle.dump(sleep_state, f)
        except Exception as e:
            base_name = self._sleep_state_basename()
            QMessageBox.critical(self, "Save error", f"Failed to save {base_name}:\n{e}")
            return False

        self.loaded_sleep_state = sleep_state
        self._capture_saved_threshold_values()
        self._state_dirty = False
        self._update_pupil_scoring_controls()
        self._update_save_button_state()
        QMessageBox.information(self, "Sleep scoring", "Updated sleep scoring data saved successfully.")
        return True

    # -----------------------------
    # Threshold widgets (drag + slider sync)
    # -----------------------------
    def _threshold_edit_enabled(self):
        if not self.modeThresholdButton.isEnabled():
            return False
        if not self.modeThresholdButton.isChecked():
            return False
        try:
            mode = getattr(self.toolbar, "mode", "")
            if isinstance(mode, str) and mode.strip():
                return False
        except Exception:
            pass
        return True

    def _auto_rescore_enabled(self):
        return (
            self.autoRescoreCheck.isEnabled()
            and self.autoRescoreCheck.isChecked()
            and self._threshold_edit_enabled()
        )

    def _handle_threshold_change(self):
        self._sync_threshold_text_boxes()
        self._state_dirty = True
        self._update_save_button_state()
        if self._auto_rescore_enabled():
            self.rerun_classification()

    def _sync_threshold_text_boxes(self):
        if hasattr(self, "emgThresholdEdit"):
            self.emgThresholdEdit.setText(f"{float(self.emg_rms_threshold):.4g}")
        if hasattr(self, "lowFreqThresholdEdit"):
            self.lowFreqThresholdEdit.setText(f"{float(self.low_freq_threshold):.4g}")
        if hasattr(self, "ratioThresholdEdit"):
            self.ratioThresholdEdit.setText(f"{float(self.theta_delta_ratio_threshold):.4g}")
        if hasattr(self, "locomotionThresholdEdit"):
            self.locomotionThresholdEdit.setText(f"{float(self.locomotion_threshold):.4g}")

    def _update_threshold_slider_captions(self):
        pairs = [
            (self._slider_emg, "EMG", self.emg_rms_threshold),
            (self._slider_wheel, "Locomotion", self.locomotion_threshold),
            (self._slider_low_freq, "Low-freq", self.low_freq_threshold),
            (self._slider_ratio, "Theta ratio", self.theta_delta_ratio_threshold),
        ]
        for slider, name, value in pairs:
            if slider is None:
                continue
            try:
                slider.label.set_text(f"{name}: {float(value):.4g}")
                slider.label.set_transform(slider.ax.transAxes)
                slider.label.set_position((0.0, 1.15))
                slider.label.set_ha("left")
                slider.label.set_va("bottom")
                slider.label.set_fontsize(8)
                slider.label.set_clip_on(False)
            except Exception:
                pass

    def _rebuild_threshold_widgets_for_current_values(self):
        if not self.loaded:
            return
        if self._axs is None:
            return
        self._setup_threshold_widgets()
        self.onModeToggled()

    def _threshold_outside_slider_ranges(self):
        checks = [
            (self._slider_emg, self.emg_rms_threshold),
            (self._slider_wheel, self.locomotion_threshold),
            (self._slider_low_freq, self.low_freq_threshold),
            (self._slider_ratio, self.theta_delta_ratio_threshold),
        ]
        for slider, value in checks:
            if slider is None:
                return True
            try:
                v = float(value)
                if not np.isfinite(v):
                    continue
                if v < float(slider.valmin) or v > float(slider.valmax):
                    return True
            except Exception:
                return True
        return False

    def _current_threshold_values(self):
        return {
            "emg_rms_threshold": float(self.emg_rms_threshold),
            "low_freq_threshold": float(self.low_freq_threshold),
            "theta_delta_ratio_threshold": float(self.theta_delta_ratio_threshold),
            "locomotion_threshold": float(self.locomotion_threshold),
        }

    def _capture_saved_threshold_values(self):
        self._saved_threshold_values = self._current_threshold_values()

    def _apply_threshold_values(self, values):
        self.emg_rms_threshold = float(values["emg_rms_threshold"])
        self.low_freq_threshold = float(values["low_freq_threshold"])
        self.theta_delta_ratio_threshold = float(values["theta_delta_ratio_threshold"])
        self.locomotion_threshold = float(values["locomotion_threshold"])

    def _on_threshold_text_edit_finished(self):
        if not self.loaded:
            if self.sender() is self.locomotionThresholdEdit:
                self._on_classification_rule_changed()
            return
        try:
            values = {
                "emg_rms_threshold": float(self.emgThresholdEdit.text()),
                "low_freq_threshold": float(self.lowFreqThresholdEdit.text()),
                "theta_delta_ratio_threshold": float(self.ratioThresholdEdit.text()),
                "locomotion_threshold": float(self.locomotionThresholdEdit.text()),
            }
        except Exception:
            self._sync_threshold_widgets_to_values()
            return
        self._apply_threshold_values(values)
        if self._threshold_outside_slider_ranges():
            self._rebuild_threshold_widgets_for_current_values()
        self._sync_threshold_widgets_to_values()
        self._handle_threshold_change()
        if not self._auto_rescore_enabled():
            self.rerun_classification()

    def _on_locomotion_threshold_changed(self):
        try:
            new_val = float(self.locomotionThresholdEdit.text())
        except Exception:
            return
        self.locomotion_threshold = new_val
        if self._threshold_outside_slider_ranges():
            self._rebuild_threshold_widgets_for_current_values()
        self._sync_threshold_widgets_to_values()
        self._handle_threshold_change()

    def revertThresholdsToSaved(self):
        if not self.loaded:
            return
        if not self._saved_threshold_values:
            return
        self._apply_threshold_values(self._saved_threshold_values)
        self._rebuild_threshold_widgets_for_current_values()
        self._sync_threshold_widgets_to_values()
        self.rerun_classification()

    def _revert_single_threshold(self, threshold_key):
        if not self.loaded:
            return
        if threshold_key not in self._saved_threshold_values:
            return
        saved_val = float(self._saved_threshold_values[threshold_key])
        if threshold_key == "emg_rms_threshold":
            self.emg_rms_threshold = saved_val
        elif threshold_key == "low_freq_threshold":
            self.low_freq_threshold = saved_val
        elif threshold_key == "theta_delta_ratio_threshold":
            self.theta_delta_ratio_threshold = saved_val
        elif threshold_key == "locomotion_threshold":
            self.locomotion_threshold = saved_val
        else:
            return

        if self._threshold_outside_slider_ranges():
            self._rebuild_threshold_widgets_for_current_values()
        self._sync_threshold_widgets_to_values()
        self._handle_threshold_change()
        if not self._auto_rescore_enabled():
            self.rerun_classification()

    def _compute_nrem_pupil_analysis(self, sleep_state, sextile_thresholds=None):
        eye_times = np.asarray(getattr(self, "eye_frame_times", []), dtype=float)
        left = np.asarray(getattr(self, "left_eyedat", {}).get("radius", []), dtype=float)
        right = np.asarray(getattr(self, "right_eyedat", {}).get("radius", []), dtype=float)
        n = min(eye_times.size, left.size, right.size) if left.size and right.size else min(eye_times.size, left.size or right.size)
        diameter = np.full(eye_times.size, np.nan, dtype=float)
        if n > 0:
            left_d = 2.0 * left[:n] if left.size else np.full(n, np.nan)
            right_d = 2.0 * right[:n] if right.size else np.full(n, np.nan)
            left_ok = np.isfinite(left_d) & (left_d > 0)
            right_ok = np.isfinite(right_d) & (right_d > 0)
            both = left_ok & right_ok
            diameter_n = np.full(n, np.nan, dtype=float)
            diameter_n[both] = (left_d[both] + right_d[both]) / 2.0
            diameter_n[left_ok & ~right_ok] = left_d[left_ok & ~right_ok]
            diameter_n[right_ok & ~left_ok] = right_d[right_ok & ~left_ok]
            diameter[:n] = diameter_n

        state_times = np.asarray(sleep_state.get("state_10hz_t", []), dtype=float)
        states = np.asarray(sleep_state.get("state_10hz", []), dtype=int)
        state_at_eye = np.full(eye_times.size, -1, dtype=int)
        if state_times.size and states.size:
            n_state = min(state_times.size, states.size)
            order = np.argsort(state_times[:n_state])
            times = state_times[:n_state][order]
            vals = states[:n_state][order]
            indices = np.searchsorted(times, eye_times, side="left").clip(0, times.size - 1)
            previous = np.maximum(indices - 1, 0)
            choose_previous = np.abs(eye_times - times[previous]) < np.abs(eye_times - times[indices])
            indices[choose_previous] = previous[choose_previous]
            in_range = np.isfinite(eye_times) & (eye_times >= times[0]) & (eye_times <= times[-1])
            state_at_eye[in_range] = vals[indices[in_range]]

        nrem_mask = (state_at_eye == STATE_NREM) & np.isfinite(diameter)
        nrem_diameters = diameter[nrem_mask]
        category = np.full(eye_times.size, -1, dtype=np.int8)
        if nrem_diameters.size:
            if sextile_thresholds is None:
                sextiles = np.percentile(nrem_diameters, [100 / 6, 200 / 6, 300 / 6, 400 / 6, 500 / 6]).astype(float)
            else:
                sextiles = np.asarray(sextile_thresholds, dtype=float)
                if sextiles.shape != (5,) or not np.all(np.isfinite(sextiles)):
                    raise ValueError("sextile thresholds must contain five finite values")
            category[nrem_mask & (diameter <= sextiles[0])] = 0
            category[nrem_mask & (diameter > sextiles[0]) & (diameter <= sextiles[1])] = 1
            category[nrem_mask & (diameter > sextiles[1]) & (diameter <= sextiles[3])] = 2
            category[nrem_mask & (diameter > sextiles[3]) & (diameter <= sextiles[4])] = 3
            category[nrem_mask & (diameter > sextiles[4])] = 4
            nrem_categories = category[nrem_mask]
            counts = [int(np.count_nonzero(nrem_categories == value)) for value in range(5)]
        else:
            sextiles = np.full(5, np.nan, dtype=float)
            nrem_categories = np.array([], dtype=np.int8)
            counts = [0, 0, 0, 0, 0]
        return {
            "diameter": diameter,
            "category": category,
            "sextiles": sextiles,
            "nrem_diameters": nrem_diameters,
            "nrem_categories": nrem_categories,
            "counts": counts,
            "state_at_eye": state_at_eye,
            "valid_mask": np.isfinite(diameter),
        }

    def _parse_nrem_pupil_group_ids(self, raw):
        ids = []
        duplicates = []
        for value in raw.replace(",", "\n").splitlines():
            exp_id = value.strip()
            if not exp_id:
                continue
            if exp_id in ids and exp_id not in duplicates:
                duplicates.append(exp_id)
            elif exp_id not in ids:
                ids.append(exp_id)
        current_id = str(getattr(self, "expID", "")).strip()
        if current_id and current_id not in ids:
            ids.insert(0, current_id)
        if duplicates:
            raise ValueError("Duplicate ExpID(s): " + ", ".join(duplicates))
        if not ids:
            raise ValueError("Enter at least one ExpID")
        return ids

    def _load_nrem_pupil_group(self, exp_ids):
        records = []
        reference_animal = None
        for exp_id in exp_ids:
            animal_id, _, _, processed, _ = paths.find_paths(self.userID, exp_id)
            animal_id = str(animal_id)
            if reference_animal is None:
                reference_animal = animal_id
            elif animal_id != reference_animal:
                raise ValueError(
                    "Selected ExpIDs must belong to the same animal; "
                    f"{exp_id} resolves to animal {animal_id}, while the first ExpID resolves to {reference_animal}."
                )
            recording_dir = os.path.join(processed, "recordings")
            sleep_path = os.path.join(processed, "sleep_score", self._sleep_state_basename())
            if not os.path.isfile(sleep_path):
                raise FileNotFoundError(f"{exp_id}: {os.path.basename(sleep_path)} not found")
            with open(sleep_path, "rb") as handle:
                sleep_state = pickle.load(handle)
            ok, error = self._validate_sleep_state_dict(sleep_state, sleep_path)
            if not ok:
                raise ValueError(error)
            with open(os.path.join(recording_dir, "dlcEyeLeft.pickle"), "rb") as handle:
                left = pickle.load(handle)
            with open(os.path.join(recording_dir, "dlcEyeRight.pickle"), "rb") as handle:
                right = pickle.load(handle)
            eye_times = np.load(os.path.join(recording_dir, "eye_frame_times.npy")).astype(float)
            records.append({"exp_id": exp_id, "animal_id": animal_id, "path": sleep_path, "state": sleep_state, "eye_times": eye_times, "left": left, "right": right})
        return records

    def _compute_nrem_pupil_record(self, record, sextile_thresholds=None):
        proxy = type("_PupilRecord", (), {})()
        proxy.eye_frame_times = record["eye_times"]
        proxy.left_eyedat = record["left"]
        proxy.right_eyedat = record["right"]
        return VideoAnalysisApp._compute_nrem_pupil_analysis(proxy, record["state"], sextile_thresholds)

    def _calculate_nrem_pupil_group(self, raw_ids):
        if self._state_dirty:
            reply = QMessageBox.question(
                self, "Save scoring first",
                "Sleep-state changes have not been saved. Save scoring before calculating the group preview?",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if reply != QMessageBox.StandardButton.Save or not self.saveSleepScoring():
                return None
        try:
            exp_ids = self._parse_nrem_pupil_group_ids(raw_ids)
            records = self._load_nrem_pupil_group(exp_ids)
            raw_analyses = [self._compute_nrem_pupil_record(record) for record in records]
            values = [analysis["nrem_diameters"] for analysis in raw_analyses if analysis["nrem_diameters"].size]
            pooled_values = np.concatenate(values) if values else np.array([], dtype=float)
            thresholds = (
                np.percentile(pooled_values, [100 / 6, 200 / 6, 300 / 6, 400 / 6, 500 / 6]).astype(float)
                if pooled_values.size else np.full(5, np.nan, dtype=float)
            )
            scored = []
            for record in records:
                scored.append(self._compute_nrem_pupil_record(record, thresholds) if pooled_values.size else self._compute_nrem_pupil_record(record))
            pooled_categories = np.concatenate([analysis["nrem_categories"] for analysis in scored]) if scored and pooled_values.size else np.array([], dtype=np.int8)
            pooled_analysis = {
                "nrem_diameters": pooled_values,
                "nrem_categories": pooled_categories,
                "sextiles": thresholds,
                "counts": [int(np.count_nonzero(pooled_categories == value)) for value in range(5)],
            }
            return {"exp_ids": exp_ids, "items": records, "analyses": scored, "sextiles": thresholds, "pooled_analysis": pooled_analysis}
        except Exception as exc:
            QMessageBox.critical(self, "NREM pupil group", f"Could not calculate the selected ExpIDs:\n{exc}")
            return None

    def _apply_nrem_pupil_scoring_for_group(self, result):
        if self._state_dirty:
            QMessageBox.warning(self, "NREM pupil scoring", "Save or discard current sleep-state edits, then recalculate the group preview.")
            return False
        current_record = next((record for record in result["items"] if record["exp_id"] == self.expID), None)
        current_analysis = next((analysis for record, analysis in zip(result["items"], result["analyses"]) if record["exp_id"] == self.expID), None)
        if current_record is None or current_analysis is None:
            QMessageBox.warning(self, "NREM pupil scoring", "The current ExpID is not included in the selected group.")
            return False
        state = dict(current_record["state"])
        state["pupil_nrem_scoring_created"] = True
        state["pupil_nrem_diameter"] = current_analysis["diameter"]
        state["pupil_nrem_category"] = current_analysis["category"]
        state["pupil_nrem_sextiles"] = result["sextiles"]
        state["pupil_nrem_category_labels"] = dict(NREMPupilDistributionDialog.CATEGORY_LABELS)
        state["pupil_nrem_analysis_version"] = 2
        self._populate_from_sleep_state(state, self.sleep_state_path)
        self._state_dirty = True
        self._update_pupil_scoring_controls()
        self._update_save_button_state()
        return True

    def _save_nrem_pupil_scoring_for_group(self, result):
        temp_paths = []
        try:
            for record, analysis in zip(result["items"], result["analyses"]):
                state = dict(record["state"])
                state["pupil_nrem_scoring_created"] = True
                state["pupil_nrem_diameter"] = analysis["diameter"]
                state["pupil_nrem_category"] = analysis["category"]
                state["pupil_nrem_sextiles"] = result["sextiles"]
                state["pupil_nrem_category_labels"] = dict(NREMPupilDistributionDialog.CATEGORY_LABELS)
                state["pupil_nrem_analysis_version"] = 2
                directory = os.path.dirname(record["path"])
                fd, temp_path = tempfile.mkstemp(prefix=".nrem_pupil_", suffix=".pickle", dir=directory)
                os.close(fd)
                with open(temp_path, "wb") as handle:
                    pickle.dump(state, handle)
                temp_paths.append((temp_path, record["path"], record["exp_id"], state))
            for temp_path, path, _, _ in temp_paths:
                os.replace(temp_path, path)
            current = next((state for _, _, exp_id, state in temp_paths if exp_id == self.expID), None)
            if current is not None:
                self._populate_from_sleep_state(current, self.sleep_state_path)
                self._state_dirty = False
                self._update_save_button_state()
            QMessageBox.information(self, "NREM pupil scoring", f"Saved NREM pupil scoring for {len(temp_paths)} ExpIDs.")
            return True
        except Exception as exc:
            for temp_path, _, _, _ in temp_paths:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
            QMessageBox.critical(self, "NREM pupil group", f"Failed to save scoring: {exc}")
            return False

    def _pupil_quality_summary(self):
        analysis = self._compute_nrem_pupil_analysis(self.loaded_sleep_state)
        eye_times = np.asarray(self.eye_frame_times, dtype=float)
        left = np.asarray(self.left_eyedat.get("radius", []), dtype=float)
        right = np.asarray(self.right_eyedat.get("radius", []), dtype=float)
        n = eye_times.size
        left_valid = np.zeros(n, dtype=bool)
        right_valid = np.zeros(n, dtype=bool)
        left_valid[:min(n, left.size)] = np.isfinite(left[:n]) & (left[:n] > 0)
        right_valid[:min(n, right.size)] = np.isfinite(right[:n]) & (right[:n] > 0)
        state_at_eye = analysis["state_at_eye"]
        nrem = state_at_eye == STATE_NREM
        valid = analysis["valid_mask"]
        def pct(value, total):
            return 100.0 * value / total if total else 0.0
        return {
            "total_frames": n,
            "left_valid": int(left_valid.sum()),
            "right_valid": int(right_valid.sum()),
            "any_valid": int((left_valid | right_valid).sum()),
            "left_percent": pct(int(left_valid.sum()), n),
            "right_percent": pct(int(right_valid.sum()), n),
            "any_percent": pct(int((left_valid | right_valid).sum()), n),
            "nrem_frames": int(nrem.sum()),
            "nrem_valid": int((nrem & valid).sum()),
            "nrem_missing": int((nrem & ~valid).sum()),
            "nrem_percent": pct(int((nrem & valid).sum()), int(nrem.sum())),
        }

    def _has_saved_pupil_calibration(self):
        result = self.pupil_classifier_result
        if not isinstance(result, dict):
            return False
        calibration = result.get("calibration", {})
        if not isinstance(calibration, dict):
            return False
        cutoffs = calibration.get("applied_state_cutoffs", calibration.get("state_cutoffs"))
        return self._valid_pupil_state_cutoffs(cutoffs) is not None

    def open_or_run_pupil_addon(self):
        if self._has_saved_pupil_calibration():
            self.show_pupil_addon_review_dialog()
            return True
        return self.run_pupil_classifier_addon()

    def _update_pupil_scoring_controls(self):
        loaded = bool(getattr(self, "loaded", False))
        created = loaded and bool(getattr(self, "pupil_nrem_scoring_created", False))
        self.nremPupilScoringButton.setEnabled(loaded)
        if hasattr(self, "pupilClassifierButton"):
            self.pupilClassifierButton.setText(
                "Pupil calibration" if self._has_saved_pupil_calibration() else "Run pupil calibration"
            )
            self.pupilClassifierButton.setEnabled(loaded)
        if hasattr(self, "sleepStateReviewButton"):
            self.sleepStateReviewButton.setEnabled(
                loaded and isinstance(self.pupil_classifier_result, dict)
            )
        if hasattr(self, "classificationModeCombo"):
            self.classificationModeCombo.blockSignals(True)
            mode_index = {"eeg_emg": 0, "pupil_only": 1, "combined": 2, "reviewed_combined": 3}.get(self.classification_mode, 0)
            self.classificationModeCombo.setCurrentIndex(mode_index)
            self.classificationModeCombo.blockSignals(False)
            self.classificationModeCombo.setEnabled(loaded)

    def _pupil_context_state_arrays(self):
        if self.classification_mode in {"pupil_only", "combined", "reviewed_combined"} and self.eeg_emg_state_epoch is not None and self.eeg_emg_state_10hz is not None:
            return self.eeg_emg_state_epoch, self.eeg_emg_state_10hz
        return self.state_epoch, self.state_10hz

    @staticmethod
    def _state_at_eye_times(eye_times, state_t, state_values):
        eye_times = np.asarray(eye_times, dtype=float)
        state_t = np.asarray(state_t, dtype=float)
        state_values = np.asarray(state_values, dtype=int)
        out = np.full(eye_times.size, STATE_UNASSIGNED, dtype=int)
        n = min(state_t.size, state_values.size)
        if n == 0 or eye_times.size == 0:
            return out
        indices = np.searchsorted(state_t[:n], eye_times, side="left").clip(0, n - 1)
        previous = np.maximum(indices - 1, 0)
        use_previous = np.abs(eye_times - state_t[:n][previous]) < np.abs(eye_times - state_t[:n][indices])
        indices[use_previous] = previous[use_previous]
        in_range = np.isfinite(eye_times) & (eye_times >= state_t[0]) & (eye_times <= state_t[n - 1])
        out[in_range] = state_values[:n][indices[in_range]]
        return out

    def _current_pupil_review_record(self):
        state = self.loaded_sleep_state if isinstance(getattr(self, "loaded_sleep_state", None), dict) else {}
        record = {
            "exp_id": str(getattr(self, "expID", "")),
            "eye_times": np.asarray(self.eye_frame_times, dtype=float),
            "left": self.left_eyedat,
            "right": self.right_eyedat,
            "state": state,
        }
        calibration = self.pupil_classifier_result.get("calibration", {}) if isinstance(self.pupil_classifier_result, dict) else {}
        return self._make_pupil_review_record(record, calibration, self.pupil_classifier_result)

    def _make_pupil_review_record(self, record, calibration, current_result=None):
        eye_times = np.asarray(record["eye_times"], dtype=float)
        combined = combine_pupil_radius(
            eye_times,
            np.asarray(record["left"].get("radius", []), dtype=float),
            np.asarray(record["right"].get("radius", []), dtype=float),
        )
        state = record["state"]
        state_at_eye = self._state_at_eye_times(
            eye_times,
            state.get("state_10hz_t", []),
            state.get("state_10hz", []),
        )
        radius = combined["radius"]
        velocity = combined["velocity"]
        quality = combined["quality"]
        rem_threshold = float(calibration.get("rem_cutoff", calibration.get("rem_radius_threshold", np.nan)))
        velocity_threshold = float(calibration.get("velocity_threshold", np.nan))
        rem_candidate = (
            (quality == 0)
            & np.isfinite(radius)
            & np.isfinite(rem_threshold)
            & (radius <= rem_threshold)
            & np.isin(state_at_eye, [STATE_NREM, STATE_REM])
        )
        if current_result is not None and str(record.get("exp_id", "")) == str(self.expID):
            rem_candidate = np.asarray(current_result.get("rem_candidate_eye", rem_candidate), dtype=bool)
        return {
            "exp_id": str(record.get("exp_id", "")),
            "eye_times": eye_times,
            "radius": radius,
            "velocity": velocity,
            "quality": quality,
            "state_at_eye": state_at_eye,
            "rem_candidate": rem_candidate,
            "disagreement": rem_candidate & (state_at_eye != STATE_REM),
            "state_epoch_t": np.asarray(state.get("state_epoch_t", []), dtype=float),
            "state_epoch": np.asarray(state.get("state_epoch", []), dtype=int),
        }

    def _build_pooled_pupil_arrays(self, records):
        """Build pooled calibration samples with provenance for every ExpID."""
        pooled = {key: [] for key in ("radius", "velocity", "state_labels", "times", "exp_ids", "quality")}
        for record in records:
            combined = combine_pupil_radius(
                record["eye_times"],
                np.asarray(record["left"].get("radius", []), dtype=float),
                np.asarray(record["right"].get("radius", []), dtype=float),
            )
            times = np.asarray(record["eye_times"], dtype=float)
            pooled["radius"].append(combined["radius"])
            pooled["velocity"].append(combined["velocity"])
            pooled["times"].append(times)
            pooled["exp_ids"].append(np.full(times.size, str(record.get("exp_id", "")), dtype=object))
            pooled["quality"].append(combined["quality"])
            state = record["state"]
            pooled["state_labels"].append(self._state_at_eye_times(
                times, state.get("state_10hz_t", []), state.get("state_10hz", [])
            ))
        output = {}
        for key, values in pooled.items():
            dtype = object if key == "exp_ids" else (np.int8 if key == "quality" or key == "state_labels" else float)
            output[key] = np.concatenate(values) if values else np.array([], dtype=dtype)
        return output

    def _classify_current_pupil_result(self, calibration):
        context_epoch, context_10hz = self._pupil_context_state_arrays()
        result = classify_pupil_sleep(
            self.eye_frame_times,
            np.asarray(self.left_eyedat.get("radius", []), dtype=float),
            np.asarray(self.right_eyedat.get("radius", []), dtype=float),
            self.state_10hz_t,
            context_10hz,
            self.state_epoch_t,
            context_epoch,
            calibration,
            min_sleep_state_sec=float(self.min_sleep_state_sec),
            epoch_len_sec=10.0,
            nrem_sextiles=self.pupil_nrem_sextiles,
        )
        pupil_only = classify_pupil_only(
            self.eye_frame_times,
            np.asarray(self.left_eyedat.get("radius", []), dtype=float),
            np.asarray(self.right_eyedat.get("radius", []), dtype=float),
            self.epoch_t,
            output_10hz_t=self.state_10hz_t,
            calibration=calibration,
            wheel_t=self.wheel_10hz_t,
            wheel=self.wheel_10hz,
            face_motion_t=self.face_motion_10hz_t,
            face_motion=self.face_motion_10hz,
            locomotion_threshold=float(self.locomotion_threshold),
            min_sleep_state_sec=float(self.min_sleep_state_sec),
            epoch_len_sec=10.0,
        )
        result["pupil_only_state_10hz"] = pupil_only["state_10hz"]
        result["pupil_only_state_epoch"] = pupil_only["state_epoch"]
        eeg_epoch = np.asarray(self.eeg_emg_state_epoch if self.eeg_emg_state_epoch is not None else self.state_epoch, dtype=np.int8)
        fusion = combine_epoch_states(eeg_epoch, pupil_only["state_epoch"])
        result["eeg_state_epoch"] = eeg_epoch.copy()
        result["combined_state_epoch"] = fusion["state"]
        result["combined_disagreement_epoch"] = fusion["disagreement"]
        result["combined_needs_review_epoch"] = fusion["needs_review"]
        result["reviewed_combined_state_epoch"] = fusion["state"].copy()
        # Reapply epoch-level review decisions after recalculation (for example
        # after changing calibration cut-offs), while ignoring legacy pupil-bout
        # decisions that do not carry an epoch index.
        result["reviewed_combined_state_epoch"] = apply_epoch_review_decisions(
            result["reviewed_combined_state_epoch"],
            self.pupil_review_decisions,
        )
        if self.state_epoch_t.size and self.state_10hz_t.size:
            combined_10hz = interp1d(self.state_epoch_t, fusion["state"], kind="nearest", bounds_error=False, fill_value=(fusion["state"][0], fusion["state"][-1]))(self.state_10hz_t).astype(np.int8)
            result["combined_state_10hz"] = combined_10hz
            result["reviewed_combined_state_10hz"] = interp1d(
                self.state_epoch_t,
                result["reviewed_combined_state_epoch"],
                kind="nearest",
                bounds_error=False,
                fill_value=(
                    result["reviewed_combined_state_epoch"][0],
                    result["reviewed_combined_state_epoch"][-1],
                ),
            )(self.state_10hz_t).astype(np.int8)
        result["pupil_only_confidence_10hz"] = pupil_only["confidence_10hz"]
        result["pupil_only_quality_10hz"] = pupil_only["quality_10hz"]
        result["pupil_wheel_active_10hz"] = pupil_only["wheel_active_10hz"]
        result["pupil_face_motion_10hz"] = pupil_only["face_motion_10hz"]
        result["pupil_movement_flag_10hz"] = pupil_only["movement_flag_10hz"]
        result["pupil_only_unassigned_reason_10hz"] = pupil_only["unassigned_reason_10hz"]
        result["rem_candidate_eye"] = pupil_only["rem_candidate_eye"]
        result["radius_band"] = pupil_only["radius_band"]
        return result

    def _prompt_for_pupil_calibration_exp_ids(self):
        current_id = str(getattr(self, "expID", "")).strip()
        remembered = self.active_pupil_calibration_exp_ids or []
        default_ids = "\n".join(remembered) if remembered else current_id
        raw_ids, accepted = QInputDialog.getMultiLineText(
            self,
            "Pupil calibration ExpIDs",
            "Same-animal sleep ExpIDs (one per line or comma-separated):",
            default_ids,
        )
        if not accepted:
            return None
        return self._parse_nrem_pupil_group_ids(raw_ids)

    def _resolve_pupil_calibration_exp_ids(self):
        current_id = str(getattr(self, "expID", "")).strip()
        remembered = [str(value).strip() for value in (self.active_pupil_calibration_exp_ids or []) if str(value).strip()]
        remembered = list(dict.fromkeys(remembered))
        if current_id and current_id in remembered:
            return remembered

        calibration = self.pupil_classifier_calibration
        saved_group = calibration.get("exp_ids", []) if isinstance(calibration, dict) else []
        saved_group = [str(value).strip() for value in saved_group if str(value).strip()]
        if current_id and current_id in saved_group:
            self.active_pupil_calibration_exp_ids = list(dict.fromkeys(saved_group))
            return self.active_pupil_calibration_exp_ids

        # Stored cut-offs prove that this ExpID has already been calibrated, but
        # they do not identify the original pooled group. Use this ExpID alone
        # until the user explicitly chooses a new pooled group.
        stored_cutoffs = self._valid_pupil_state_cutoffs(
            calibration.get("applied_state_cutoffs", calibration.get("state_cutoffs"))
            if isinstance(calibration, dict) else None
        )
        if current_id and stored_cutoffs is not None:
            self.active_pupil_calibration_exp_ids = [current_id]
            return [current_id]
        return self._prompt_for_pupil_calibration_exp_ids()

    def change_pupil_calibration_group(self):
        if not self.loaded:
            return False
        try:
            exp_ids = self._prompt_for_pupil_calibration_exp_ids()
        except Exception as exc:
            QMessageBox.critical(self, "Pupil addon", f"Could not read calibration ExpIDs:\n{exc}")
            return False
        if exp_ids is None:
            return False
        return self.run_pupil_classifier_addon(exp_ids=exp_ids)

    def run_pupil_classifier_addon(self, exp_ids=None):
        """Calculate pooled pupil calibration and open its distribution review."""
        if not self.loaded:
            QMessageBox.warning(self, "Pupil addon", "Load sleep scoring data first.")
            return False
        explicitly_changed_group = exp_ids is not None
        if exp_ids is None:
            try:
                exp_ids = self._resolve_pupil_calibration_exp_ids()
            except Exception as exc:
                QMessageBox.critical(self, "Pupil addon", f"Could not read calibration ExpIDs:\n{exc}")
                return False
        if not exp_ids:
            return False
        try:
            records = self._load_nrem_pupil_group(exp_ids)
        except Exception as exc:
            QMessageBox.critical(self, "Pupil addon", f"Could not load calibration ExpIDs:\n{exc}")
            return False

        eye_times = np.asarray(self.eye_frame_times, dtype=float)
        left = np.asarray(self.left_eyedat.get("radius", []), dtype=float)
        right = np.asarray(self.right_eyedat.get("radius", []), dtype=float)
        if eye_times.size == 0 or (left.size == 0 and right.size == 0):
            QMessageBox.warning(self, "Pupil addon", "No pupil-radius data are available.")
            return False

        pooled = self._build_pooled_pupil_arrays(records)
        pooled_radius = pooled["radius"]
        pooled_velocity = pooled["velocity"]
        pooled_states = pooled["state_labels"]
        pooled_times = pooled["times"]
        pooled_exp_ids = pooled["exp_ids"]
        pooled_quality = pooled["quality"]
        try:
            calibration = build_pupil_calibration(
                pooled_radius,
                pooled_velocity,
                state_labels=pooled_states,
                exp_ids=exp_ids,
                animal_id=getattr(self, "animalID", None),
            )
            calibration["calculated_state_cutoffs"] = list(calibration.get("state_cutoffs", []))
            calibration["calibration_source"] = "pooled_labelled_state_boundaries"
            saved_cutoffs = (
                None
                if explicitly_changed_group
                else self._find_saved_pupil_state_cutoffs(records)
            )
            if saved_cutoffs is not None:
                calibration = apply_state_cutoffs(calibration, saved_cutoffs)
                calibration["calibration_source"] = "saved_pupil_state_cutoffs"
            result = self._classify_current_pupil_result(calibration)
        except Exception as exc:
            QMessageBox.critical(self, "Pupil addon", f"Could not classify pupil data:\n{exc}")
            return False

        self.active_pupil_calibration_exp_ids = list(dict.fromkeys(str(value) for value in exp_ids))
        was_pupil_only = self.classification_mode == "pupil_only"
        result["pooled_radius"] = pooled_radius
        result["pooled_velocity"] = pooled_velocity
        result["pooled_state_labels"] = pooled_states
        result["pooled_times"] = pooled_times
        result["pooled_exp_ids"] = pooled_exp_ids
        result["pooled_quality"] = pooled_quality
        result["review_decisions"] = list(self.pupil_review_decisions)
        self.pupil_classifier_calibration = calibration
        self.pupil_classifier_result = result
        self.pupil_review_records = [self._make_pupil_review_record(record, calibration, result) for record in records]
        if was_pupil_only:
            self.apply_pupil_only_classification()
        else:
            self.classification_mode = "eeg_emg"
            self._state_dirty = True
            self._update_pupil_scoring_controls()
            self._update_save_button_state()
        self._update_save_button_state()
        self.show_pupil_addon_review_dialog()
        return True

    @staticmethod
    def _valid_pupil_state_cutoffs(values):
        try:
            values = np.asarray(values, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            return None
        if values.size != 3 or not np.all(np.isfinite(values)):
            return None
        if np.any(values <= 0) or np.any(np.diff(values) <= 0):
            return None
        return values.tolist()

    def _find_saved_pupil_state_cutoffs(self, records):
        """Return shared manual cut-offs, if any selected ExpID has them."""
        candidates = []
        current_result = self.pupil_classifier_result
        if isinstance(current_result, dict):
            calibration = current_result.get("calibration", {})
            values = self._valid_pupil_state_cutoffs(calibration.get("applied_state_cutoffs"))
            if values is not None:
                candidates.append(values)

        for record in records:
            state = record.get("state", {}) if isinstance(record, dict) else {}
            classifier = state.get("pupil_classifier", {}) if isinstance(state, dict) else {}
            calibration = classifier.get("calibration", {}) if isinstance(classifier, dict) else {}
            values = self._valid_pupil_state_cutoffs(state.get("pupil_state_cutoffs"))
            if values is None:
                values = self._valid_pupil_state_cutoffs(calibration.get("applied_state_cutoffs"))
            if values is not None:
                candidates.append(values)

        if not candidates:
            return None
        reference = np.asarray(candidates[0], dtype=float)
        if any(not np.allclose(reference, candidate) for candidate in candidates[1:]):
            QMessageBox.warning(
                self,
                "Pupil cut-offs",
                "Selected ExpIDs contain different saved pupil cut-offs. "
                "Using the current/first selected ExpID values for the pooled addon.",
            )
        return candidates[0]

    def _save_pupil_calibration_for_group(self, calibration):
        """Persist shared pupil calibration metadata to every selected ExpID."""
        records = [record for record in self.pupil_review_records if record]
        # Review records contain derived arrays but not the canonical sleep-state
        # file path. Reload the group records before writing the batch.
        if not records or any("path" not in record for record in records):
            exp_ids = calibration.get("exp_ids", []) if isinstance(calibration, dict) else []
            if exp_ids:
                records = self._load_nrem_pupil_group(exp_ids)
        if not records or any("path" not in record for record in records):
            raise ValueError("No pupil calibration ExpIDs are available to save")

        temp_paths = []
        try:
            for record in records:
                state = dict(record.get("state", {}))
                classifier = state.get("pupil_classifier", {})
                classifier = dict(classifier) if isinstance(classifier, dict) else {}
                classifier["calibration"] = dict(calibration)
                classifier["review_decisions"] = list(
                    state.get("pupil_classifier", {}).get("review_decisions", [])
                    if isinstance(state.get("pupil_classifier"), dict)
                    else []
                )
                state["pupil_classifier"] = classifier
                state["pupil_state_cutoffs"] = list(calibration.get("state_cutoffs", []))
                directory = os.path.dirname(record["path"])
                fd, temp_path = tempfile.mkstemp(prefix=".pupil_calibration_", suffix=".pickle", dir=directory)
                os.close(fd)
                with open(temp_path, "wb") as handle:
                    pickle.dump(state, handle)
                temp_paths.append((temp_path, record["path"], record.get("exp_id", ""), state))
            for temp_path, saved_path, _, _ in temp_paths:
                os.replace(temp_path, saved_path)
            current_state = next(
                (state for _, _, exp_id, state in temp_paths if str(exp_id) == str(self.expID)),
                None,
            )
            if current_state is not None:
                self.loaded_sleep_state = current_state
            return len(temp_paths)
        except Exception:
            for temp_path, _, _, _ in temp_paths:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
            raise

    def apply_pupil_state_cutoffs(self, cutoffs):
        if not isinstance(self.pupil_classifier_result, dict):
            return False
        try:
            calibration = apply_state_cutoffs(
                self.pupil_classifier_result.get("calibration", {}), cutoffs
            )
            saved_count = self._save_pupil_calibration_for_group(calibration)
            result = self._classify_current_pupil_result(calibration)
            previous = self.pupil_classifier_result
            for key in ("pooled_radius", "pooled_velocity", "pooled_state_labels", "pooled_times", "pooled_exp_ids", "pooled_quality"):
                result[key] = previous.get(key, np.array([], dtype=object if key == "pooled_exp_ids" else float))
            result["review_decisions"] = list(self.pupil_review_decisions)
            self.pupil_classifier_calibration = calibration
            self.pupil_classifier_result = result
            if self.pupil_review_records:
                records = []
                for record in self.pupil_review_records:
                    updated = dict(record)
                    radius = np.asarray(updated.get("radius", []), dtype=float)
                    quality = np.asarray(updated.get("quality", []), dtype=int)
                    state = np.asarray(updated.get("state_at_eye", []), dtype=int)
                    n = min(radius.size, quality.size, state.size)
                    rem_candidate = np.zeros(radius.size, dtype=bool)
                    rem_candidate[:n] = (
                        (quality[:n] == 0) & np.isfinite(radius[:n])
                        & (radius[:n] <= float(cutoffs[0]))
                        & np.isin(state[:n], [STATE_NREM, STATE_REM])
                    )
                    updated["rem_candidate"] = rem_candidate
                    disagreement = np.zeros(radius.size, dtype=bool)
                    disagreement[:n] = rem_candidate[:n] & (state[:n] != STATE_REM)
                    updated["disagreement"] = disagreement
                    records.append(updated)
                self.pupil_review_records = records
            if self.classification_mode == "pupil_only":
                self.apply_pupil_only_classification()
            else:
                self._state_dirty = True
                self._update_save_button_state()
            self._last_pupil_calibration_save_count = saved_count
            if self._sleep_state_review_dialog is not None:
                self._sleep_state_review_dialog.refresh()
            return True
        except Exception as exc:
            QMessageBox.warning(self, "Pupil cut-offs", f"Could not apply and save state cut-offs:\n{exc}")
            return False

    def apply_pupil_cutoffs(self, cutoffs):
        if not isinstance(self.pupil_classifier_result, dict):
            return False
        try:
            calibration = apply_radius_cutoffs(
                self.pupil_classifier_result.get("calibration", {}),
                self.pupil_classifier_result.get("pooled_radius", []),
                self.pupil_classifier_result.get("pooled_state_labels", []),
                cutoffs,
            )
            result = self._classify_current_pupil_result(calibration)
            result["pooled_radius"] = self.pupil_classifier_result.get("pooled_radius", np.array([]))
            result["pooled_velocity"] = self.pupil_classifier_result.get("pooled_velocity", np.array([]))
            result["pooled_state_labels"] = self.pupil_classifier_result.get("pooled_state_labels", np.array([]))
            result["pooled_times"] = self.pupil_classifier_result.get("pooled_times", np.array([]))
            result["pooled_exp_ids"] = self.pupil_classifier_result.get("pooled_exp_ids", np.array([], dtype=object))
            result["pooled_quality"] = self.pupil_classifier_result.get("pooled_quality", np.array([]))
            result["review_decisions"] = list(self.pupil_review_decisions)
            self.pupil_classifier_calibration = calibration
            self.pupil_classifier_result = result
            if self.pupil_review_records:
                records = []
                for record in self.pupil_review_records:
                    record = dict(record)
                    record["radius_band"] = assign_radius_bands(record.get("radius", []), calibration["radius_cutoffs"])
                    records.append(record)
                self.pupil_review_records = records
            if self.classification_mode == "pupil_only":
                self.apply_pupil_only_classification()
            else:
                self._state_dirty = True
                self._update_save_button_state()
            return True
        except Exception as exc:
            QMessageBox.warning(self, "Pupil cut-offs", f"Could not apply cut-offs:\n{exc}")
            return False

    def apply_pupil_rem_threshold(self, threshold):
        if not isinstance(self.pupil_classifier_result, dict):
            return False
        try:
            calibration = apply_rem_threshold(
                self.pupil_classifier_result.get("calibration", {}), threshold
            )
            result = self._classify_current_pupil_result(calibration)
            previous = self.pupil_classifier_result
            for key in ("pooled_radius", "pooled_velocity", "pooled_state_labels", "pooled_times", "pooled_exp_ids", "pooled_quality"):
                result[key] = previous.get(key, np.array([], dtype=object if key == "pooled_exp_ids" else float))
            result["review_decisions"] = list(self.pupil_review_decisions)
            self.pupil_classifier_calibration = calibration
            self.pupil_classifier_result = result
            if self.pupil_review_records:
                records = []
                for record in self.pupil_review_records:
                    updated = dict(record)
                    radius = np.asarray(updated.get("radius", []), dtype=float)
                    quality = np.asarray(updated.get("quality", []), dtype=int)
                    state = np.asarray(updated.get("state_at_eye", []), dtype=int)
                    n = min(radius.size, quality.size, state.size)
                    candidate = (quality[:n] == 0) & np.isfinite(radius[:n]) & (radius[:n] <= float(threshold)) & np.isin(state[:n], [STATE_NREM, STATE_REM])
                    rem_candidate = np.zeros(radius.size, dtype=bool)
                    rem_candidate[:n] = candidate
                    updated["rem_candidate"] = rem_candidate
                    disagreement = np.zeros(radius.size, dtype=bool)
                    disagreement[:n] = rem_candidate[:n] & (state[:n] != STATE_REM)
                    updated["disagreement"] = disagreement
                    records.append(updated)
                self.pupil_review_records = records
            if self.classification_mode == "pupil_only":
                self.apply_pupil_only_classification()
            else:
                self._state_dirty = True
                self._update_save_button_state()
            return True
        except Exception as exc:
            QMessageBox.warning(self, "REM threshold", f"Could not apply REM threshold:\n{exc}")
            return False

    def record_pupil_review_decision(self, exp_id, start_idx, end_idx, confirmed):
        if str(exp_id) != str(getattr(self, "expID", "")):
            QMessageBox.information(self, "Pupil review", "Manual REM decisions can only be applied to the currently loaded ExpID.")
            return False
        times = np.asarray(self.eye_frame_times, dtype=float)
        if start_idx < 0 or end_idx >= times.size or start_idx > end_idx:
            return False
        start_time, end_time = float(times[start_idx]), float(times[end_idx])
        decision = {
            "exp_id": str(exp_id),
            "start_time": start_time,
            "end_time": end_time,
            "confirmed_rem": bool(confirmed),
        }
        self.pupil_review_decisions.append(decision)
        if isinstance(self.pupil_classifier_result, dict):
            self.pupil_classifier_result["review_decisions"] = list(self.pupil_review_decisions)
        if confirmed:
            epoch_mask = (self.epoch_t >= start_time) & (self.epoch_t <= end_time)
            ten_hz_mask = (self.state_10hz_t >= start_time) & (self.state_10hz_t <= end_time)
            self.state_epoch[epoch_mask] = STATE_REM
            self.state_10hz[ten_hz_mask] = STATE_REM
            self._update_state_axis_only()
        self._state_dirty = True
        self._update_save_button_state()
        return True

    def _load_pupil_video_assets(self, exp_id):
        """Load video/pupil arrays for detached review without changing the main experiment."""
        _, _, _, processed, exp_dir_raw = paths.find_paths(self.userID, exp_id)
        recording_dir = os.path.join(processed, "recordings")
        left_video = os.path.join(processed, f"{exp_id}_eye1_left.avi")
        right_video = os.path.join(processed, f"{exp_id}_eye1_right.avi")
        if not os.path.isfile(left_video):
            left_video = os.path.join(exp_dir_raw, f"{exp_id}_eye1_left.avi")
        if not os.path.isfile(right_video):
            right_video = os.path.join(exp_dir_raw, f"{exp_id}_eye1_right.avi")
        if not os.path.isfile(left_video) or not os.path.isfile(right_video):
            raise FileNotFoundError("eye video file is missing")
        with open(os.path.join(recording_dir, "dlcEyeLeft.pickle"), "rb") as handle:
            left = pickle.load(handle)
        with open(os.path.join(recording_dir, "dlcEyeRight.pickle"), "rb") as handle:
            right = pickle.load(handle)
        eye_times = np.load(os.path.join(recording_dir, "eye_frame_times.npy")).astype(float)
        return {"left_video": left_video, "right_video": right_video, "left": left, "right": right, "eye_times": eye_times}

    def show_pupil_video_review(self, exp_id, start_time, end_time):
        if self._pupil_video_review_window is None:
            self._pupil_video_review_window = PupilVideoReviewWindow(self)
        self._pupil_video_review_window.select_bout(exp_id, start_time, end_time)

    def show_sleep_state_confirmation_dialog(self):
        self.show_sleep_state_review_dialog()

    def show_sleep_state_review_dialog(self):
        if not isinstance(self.pupil_classifier_result, dict):
            QMessageBox.information(self, "Sleep-state review", "Run pupil calibration first.")
            return
        if self._sleep_state_review_dialog is None:
            self._sleep_state_review_dialog = SleepStateReviewDialog(self)
        self._sleep_state_review_dialog.refresh()
        self._sleep_state_review_dialog.show()
        self._sleep_state_review_dialog.raise_()
        self._sleep_state_review_dialog.activateWindow()

    def show_pupil_addon_review_dialog(self):
        if not isinstance(self.pupil_classifier_result, dict):
            QMessageBox.warning(self, "Pupil addon", "Run the pupil addon first.")
            return
        exp_ids = self.pupil_classifier_result.get("calibration", {}).get("exp_ids", [])
        if exp_ids:
            try:
                records = self._load_nrem_pupil_group(exp_ids)
                calibration = self.pupil_classifier_result.get("calibration", {})
                self.pupil_review_records = [
                    self._make_pupil_review_record(record, calibration, self.pupil_classifier_result)
                    for record in records
                ]
                pooled = self._build_pooled_pupil_arrays(records)
                result = self.pupil_classifier_result
                lengths = [np.asarray(result.get("pooled_" + key, [])).size for key in ("radius", "velocity", "state_labels", "times", "exp_ids", "quality")]
                saved_exp_ids = {str(value) for value in np.asarray(result.get("pooled_exp_ids", []), dtype=object)}
                requested_exp_ids = {str(value) for value in exp_ids}
                needs_pool_rebuild = (
                    not lengths or len(set(lengths)) != 1 or lengths[0] == 0
                    or saved_exp_ids != requested_exp_ids
                )
                if needs_pool_rebuild:
                    result["pooled_radius"] = pooled["radius"]
                    result["pooled_velocity"] = pooled["velocity"]
                    result["pooled_state_labels"] = pooled["state_labels"]
                    result["pooled_times"] = pooled["times"]
                    result["pooled_exp_ids"] = pooled["exp_ids"]
                    result["pooled_quality"] = pooled["quality"]
            except Exception:
                # Keep the current-ExpID fallback available for incomplete files.
                self.pupil_review_records = []
        if self._pupil_addon_review_dialog is None:
            self._pupil_addon_review_dialog = PupilAddonReviewDialog(self)
        self._pupil_addon_review_dialog.refresh()
        self._pupil_addon_review_dialog.show()
        self._pupil_addon_review_dialog.raise_()
        self._pupil_addon_review_dialog.activateWindow()

    def _on_classification_mode_changed(self, index):
        if not self.loaded:
            return
        if int(index) == 0:
            self.restore_eeg_emg_classification()
            return
        if not isinstance(self.pupil_classifier_result, dict):
            QMessageBox.information(self, "Classification mode", "Run the pupil addon first, then select a pupil or combined mode.")
            self.classificationModeCombo.blockSignals(True)
            self.classificationModeCombo.setCurrentIndex(0)
            self.classificationModeCombo.blockSignals(False)
            return
        if int(index) == 1:
            self.apply_pupil_only_classification()
        elif int(index) == 2:
            self.apply_combined_classification()
        else:
            self.apply_reviewed_combined_classification()

    def apply_combined_classification(self):
        result = self.pupil_classifier_result if isinstance(self.pupil_classifier_result, dict) else {}
        epoch = result.get("combined_state_epoch")
        hz = result.get("combined_state_10hz")
        if epoch is None or hz is None:
            QMessageBox.warning(self, "Combined classification", "Run the pupil addon first.")
            return False
        self.state_epoch = np.asarray(epoch, dtype=np.int8).copy()
        self.state_10hz = np.asarray(hz, dtype=np.int8).copy()
        self.classification_mode = "combined"
        self._state_dirty = True
        self._update_pupil_scoring_controls()
        self._update_state_axis_only()
        self._update_save_button_state()
        return True

    def apply_reviewed_combined_classification(self):
        result = self.pupil_classifier_result if isinstance(self.pupil_classifier_result, dict) else {}
        epoch = result.get("reviewed_combined_state_epoch")
        hz = result.get("reviewed_combined_state_10hz")
        if epoch is None or hz is None:
            return self.apply_combined_classification()
        self.state_epoch = np.asarray(epoch, dtype=np.int8).copy()
        self.state_10hz = np.asarray(hz, dtype=np.int8).copy()
        self.classification_mode = "reviewed_combined"
        self._state_dirty = True
        self._update_pupil_scoring_controls()
        self._update_state_axis_only()
        self._update_save_button_state()
        return True

    def _pan_graphs_to_time(self, timestamp):
        """Move all main-viewer graphs while preserving their current zoom."""
        axes = list(getattr(self.figure, "axes", []))
        if not axes:
            return
        finite_times = np.asarray(self.emg_rms_10hz_t, dtype=float)
        if finite_times.size == 0:
            finite_times = np.asarray(getattr(self, "epoch_t", []), dtype=float)
        finite_times = finite_times[np.isfinite(finite_times)]
        if finite_times.size == 0:
            return
        data_min, data_max = float(np.min(finite_times)), float(np.max(finite_times))
        target = float(timestamp)
        for ax in axes:
            try:
                current = np.asarray(ax.get_xlim(), dtype=float)
                if current.size != 2 or not np.all(np.isfinite(current)):
                    continue
                reverse = bool(current[1] < current[0])
                left, right = (float(current[1]), float(current[0])) if reverse else (float(current[0]), float(current[1]))
                span = right - left
                if not np.isfinite(span) or span <= 0:
                    continue
                data_span = data_max - data_min
                if data_span <= span:
                    new_left, new_right = data_min, data_max
                else:
                    new_left = target - span / 2.0
                    new_left = min(max(new_left, data_min), data_max - span)
                    new_right = new_left + span
                ax.set_xlim((new_right, new_left) if reverse else (new_left, new_right))
            except Exception:
                continue
        self.canvas.draw_idle()

    def show_review_epoch(self, timestamp):
        if not self.loaded or self.emg_rms_10hz_t.size == 0:
            return
        timestamp = float(timestamp)
        idx = int(np.argmin(np.abs(self.emg_rms_10hz_t - timestamp)))
        self.slider.setValue(max(0, min(idx, self.total_frames - 1)))
        self.updateFrame()
        self._pan_graphs_to_time(timestamp)

    def record_epoch_review_decision(self, epoch_index, source, state=None):
        result = self.pupil_classifier_result
        if not isinstance(result, dict):
            return False
        eeg = np.asarray(result.get("eeg_state_epoch", []), dtype=np.int8)
        pupil = np.asarray(result.get("pupil_only_state_epoch", []), dtype=np.int8)
        combined = np.asarray(result.get("reviewed_combined_state_epoch", result.get("combined_state_epoch", [])), dtype=np.int8).copy()
        idx = int(epoch_index)
        if idx < 0 or idx >= combined.size or idx >= eeg.size or idx >= pupil.size:
            return False
        values = {"eeg": int(eeg[idx]), "pupil": int(pupil[idx]), "unassigned": STATE_UNASSIGNED}
        if source == "manual":
            valid_states = {STATE_ACTIVE_WAKE, STATE_QUIET_WAKE, STATE_NREM, STATE_REM}
            if state is None or int(state) not in valid_states:
                return False
            values[source] = int(state)
        if source not in values:
            return False
        combined[idx] = values[source]
        result["reviewed_combined_state_epoch"] = combined
        if self.state_epoch_t.size and self.state_10hz_t.size:
            result["reviewed_combined_state_10hz"] = interp1d(self.state_epoch_t, combined, kind="nearest", bounds_error=False, fill_value=(combined[0], combined[-1]))(self.state_10hz_t).astype(np.int8)
        decisions = [d for d in self.pupil_review_decisions if d.get("epoch_index") != idx]
        decisions.append({"epoch_index": idx, "epoch_time": float(self.epoch_t[idx]) if idx < self.epoch_t.size else float("nan"), "source": source, "state": int(combined[idx])})
        self.pupil_review_decisions = decisions
        result["review_decisions"] = list(decisions)
        self.apply_reviewed_combined_classification()
        return True

    def apply_pupil_only_classification(self):
        if not isinstance(self.pupil_classifier_result, dict):
            QMessageBox.warning(self, "Pupil-only classification", "Run the pupil addon first.")
            return False
        pupil_epoch = self.pupil_classifier_result.get("pupil_only_state_epoch")
        pupil_10hz = self.pupil_classifier_result.get("pupil_only_state_10hz")
        if pupil_epoch is None or pupil_10hz is None:
            QMessageBox.warning(self, "Pupil-only classification", "No pupil-only result is available.")
            return False
        if self.eeg_emg_state_epoch is None:
            self.eeg_emg_state_epoch = np.asarray(self.state_epoch, dtype=np.int8).copy()
            self.eeg_emg_state_10hz = np.asarray(self.state_10hz, dtype=np.int8).copy()
        self.state_epoch = np.asarray(pupil_epoch, dtype=np.int8).copy()
        self.state_10hz = np.asarray(pupil_10hz, dtype=np.int8).copy()
        self.classification_mode = "pupil_only"
        self._state_dirty = True
        self._update_pupil_scoring_controls()
        self._update_state_axis_only()
        self._update_save_button_state()
        return True

    def restore_eeg_emg_classification(self):
        if self.eeg_emg_state_epoch is None or self.eeg_emg_state_10hz is None:
            QMessageBox.warning(self, "Restore EEG/EMG", "No archived EEG/EMG classification is available.")
            return False
        self.state_epoch = np.asarray(self.eeg_emg_state_epoch, dtype=np.int8).copy()
        self.state_10hz = np.asarray(self.eeg_emg_state_10hz, dtype=np.int8).copy()
        self.classification_mode = "eeg_emg"
        self._state_dirty = True
        self._update_pupil_scoring_controls()
        self._update_state_axis_only()
        self._update_save_button_state()
        return True

    def _create_nrem_pupil_scoring(self):
        if not self.loaded:
            return False
        if self._state_dirty:
            reply = QMessageBox.question(
                self,
                "Save scoring first",
                "Sleep-state changes have not been saved. Save scoring before creating NREM pupil scoring?",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if reply != QMessageBox.StandardButton.Save or not self.saveSleepScoring():
                return False
        self.pupil_nrem_scoring_created = True
        self._state_dirty = True
        self._update_pupil_scoring_controls()
        self._update_save_button_state()
        return True

    def show_nrem_pupil_scoring_dialog(self):
        if not self.loaded:
            QMessageBox.warning(self, "NREM pupil scoring", "Load sleep scoring data first.")
            return
        if self._nrem_pupil_scoring_dialog is None:
            self._nrem_pupil_scoring_dialog = NREMPupilScoringDialog(self)
        self._nrem_pupil_scoring_dialog.refresh()
        self._nrem_pupil_scoring_dialog.show()
        self._nrem_pupil_scoring_dialog.raise_()
        self._nrem_pupil_scoring_dialog.activateWindow()

    def _saved_nrem_pupil_analysis(self, include_state=False):
        if not self.loaded or not isinstance(self.loaded_sleep_state, dict) or not self.pupil_nrem_scoring_created:
            empty = {"nrem_diameters": np.array([]), "nrem_categories": np.array([], dtype=np.int8), "sextiles": np.full(5, np.nan), "counts": [0, 0, 0, 0, 0], "category": np.array([], dtype=np.int8), "state_at_eye": np.array([], dtype=int)}
            return empty
        result = self._compute_nrem_pupil_analysis(self.loaded_sleep_state)
        return result

    def show_nrem_pupil_dialog(self):
        if not self.loaded or not self.pupil_nrem_scoring_created:
            QMessageBox.warning(self, "NREM pupil distribution", "Create NREM pupil scoring before viewing the distribution.")
            return
        if self._state_dirty:
            reply = QMessageBox.question(
                self,
                "Save scoring first",
                "Sleep-state changes have not been saved. Save scoring before opening the NREM pupil distribution?",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if reply != QMessageBox.StandardButton.Save or not self.saveSleepScoring():
                return
        if self._nrem_pupil_dialog is None:
            self._nrem_pupil_dialog = NREMPupilDistributionDialog(self)
        self._nrem_pupil_dialog.refresh()
        self._nrem_pupil_dialog.show()
        self._nrem_pupil_dialog.raise_()
        self._nrem_pupil_dialog.activateWindow()

    def show_nrem_pupil_review_dialog(self):
        if not self.loaded or not self.pupil_nrem_scoring_created:
            QMessageBox.warning(self, "Review NREM pupil substates", "Create NREM pupil scoring before reviewing substates.")
            return
        if self._nrem_pupil_review_dialog is None:
            self._nrem_pupil_review_dialog = NREMPupilReviewDialog(self)
        self._nrem_pupil_review_dialog.refresh()
        self._nrem_pupil_review_dialog.show()
        self._nrem_pupil_review_dialog.raise_()
        self._nrem_pupil_review_dialog.activateWindow()

    def show_threshold_histogram_dialog(self):
        if not self.loaded:
            QMessageBox.warning(self, "Threshold histograms", "Load sleep scoring data before viewing distributions.")
            return
        if self._histogram_dialog is None:
            self._histogram_dialog = ThresholdHistogramDialog(self)
        self._histogram_dialog.refresh()
        self._histogram_dialog.show()
        self._histogram_dialog.raise_()
        self._histogram_dialog.activateWindow()
        self._histogram_dialog.canvas.draw()
        QApplication.processEvents()

    def _apply_threshold_from_histogram(self, metric_key, value):
        attr_map = {
            "emg": "emg_rms_threshold",
            "ratio": "theta_delta_ratio_threshold",
            "low_freq": "low_freq_threshold",
        }
        attr = attr_map.get(metric_key)
        if attr is None:
            return
        try:
            new_val = float(value)
        except Exception:
            return

        setattr(self, attr, new_val)
        auto_enabled = self._auto_rescore_enabled()
        self._sync_threshold_widgets_to_values()
        self._handle_threshold_change()
        if not auto_enabled:
            self.rerun_classification()
        if self._histogram_dialog is not None:
            self._histogram_dialog.update_metric_text(metric_key, new_val)

    def _sync_threshold_histogram_dialog(self):
        dialog = getattr(self, "_histogram_dialog", None)
        if dialog is None or not dialog.isVisible():
            return
        dialog.sync_thresholds()

    def _refresh_threshold_histogram_dialog(self):
        dialog = getattr(self, "_histogram_dialog", None)
        if dialog is None:
            return
        dialog.sync_locomotion_checkbox()
        if not dialog.isVisible():
            return
        dialog.refresh()

    def apply_group_result(self, group_result, exp_ids):
        """Apply one shared PCA result and common thresholds atomically."""
        source_states = group_result.get("source_states", [])
        source_paths = group_result.get("source_paths", [])
        experiments = group_result.get("experiments", [])
        if not (len(source_states) == len(source_paths) == len(experiments) == len(exp_ids)):
            raise ValueError("group result is incomplete")

        thresholds = {
            "emg_rms_threshold": float(self.emg_rms_threshold),
            "theta_ratio_threshold": float(self.theta_delta_ratio_threshold),
            "theta_delta_ratio_threshold": float(self.theta_delta_ratio_threshold),
            "low_freq_threshold": float(self.low_freq_threshold),
            "delta_power_threshold": float(self.low_freq_threshold),
            "locomotion_threshold": float(self.locomotion_threshold),
        }
        updated_states = []
        temp_paths = []
        try:
            for exp_id, source, path, projected in zip(exp_ids, source_states, source_paths, experiments):
                state = dict(source)
                features = {
                    key: np.asarray(value).copy()
                    for key, value in dict(source["epoch_features"]).items()
                }
                epoch_count = np.asarray(source["epoch_t"]).size
                for key in ("low_freq_power", "low_freq_power_smoothed", "low_freq_power_smoothed_unmasked"):
                    value = np.asarray(projected[key], dtype=float)
                    if value.size != epoch_count:
                        raise ValueError(f"{exp_id}: shared feature length does not match epoch count")
                    features[key] = value
                state["epoch_features"] = features
                state["low_freq_power"] = np.asarray(projected["low_freq_power"], dtype=np.float32)
                state["low_freq_power_smoothed"] = np.asarray(projected["low_freq_power_smoothed"], dtype=np.float32)
                state["low_freq_power_timeseries"] = np.asarray(projected["low_freq_series"], dtype=np.float32)
                state["low_freq_power_timeseries_t"] = np.asarray(projected["low_freq_series_t"], dtype=np.float64)
                state["low_freq_pca"] = {
                    "frequency_bins": np.asarray(group_result["pca_frequency_bins"], dtype=np.float32),
                    "frequency_mean": np.asarray(group_result["pca_frequency_mean"], dtype=np.float32),
                    "frequency_std": np.asarray(group_result["pca_frequency_std"], dtype=np.float32),
                    "weights": np.asarray(group_result["pca_weights"], dtype=np.float32),
                    "exp_ids": list(exp_ids),
                    "version": 1,
                }
                state["threshold_distribution_exp_ids"] = list(exp_ids)
                state["threshold_distribution_mode"] = "shared_low_freq_pca"
                state.update(thresholds)
                state["exclude_locomotion_epochs"] = bool(self.exclude_locomotion_epochs)
                state["exclude_broadband_artifacts"] = bool(self.exclude_broadband_artifacts)
                state["broadband_artifact_mask"] = np.asarray(features.get("broadband_artifact_mask", []), dtype=bool)
                state["min_sleep_state_sec"] = float(self.min_sleep_state_sec)
                state["rem_only_from_nrem"] = bool(self.rem_only_from_nrem)
                state_epoch, _ = score_from_epoch_features(
                    features,
                    thresholds=thresholds,
                    auto_thresholds=False,
                    default_locomotion_threshold=float(self.locomotion_threshold),
                    min_sleep_state_sec=float(self.min_sleep_state_sec),
                    rem_only_from_nrem=bool(self.rem_only_from_nrem),
                    exclude_locomotion_epochs=bool(self.exclude_locomotion_epochs),
                    exclude_broadband_artifacts=bool(self.exclude_broadband_artifacts),
                )
                eeg_epoch = np.asarray(state_epoch, dtype=np.int8)
                state["state_epoch_t"] = np.asarray(source["state_epoch_t"], dtype=np.float64)
                state["state_10hz_t"] = np.asarray(source["state_10hz_t"], dtype=np.float64)
                state["eeg_emg_state_epoch"] = eeg_epoch.copy()
                eeg_interp = interp1d(
                    state["state_epoch_t"], eeg_epoch, kind="nearest",
                    bounds_error=False,
                    fill_value=(eeg_epoch[0], eeg_epoch[-1]),
                )
                state["eeg_emg_state_10hz"] = eeg_interp(state["state_10hz_t"]).astype(np.int8)

                classifier = state.get("pupil_classifier")
                mode = str(state.get("classification_mode", "eeg_emg"))
                display_epoch = eeg_epoch
                if isinstance(classifier, dict) and classifier.get("pupil_only_state_epoch") is not None:
                    classifier = dict(classifier)
                    pupil_epoch = np.asarray(classifier["pupil_only_state_epoch"], dtype=np.int8)
                    fusion = combine_epoch_states(eeg_epoch, pupil_epoch)
                    combined_epoch = np.asarray(fusion["state"], dtype=np.int8)
                    reviewed_epoch = apply_epoch_review_decisions(
                        combined_epoch,
                        classifier.get("review_decisions", []),
                    )
                    classifier["eeg_state_epoch"] = eeg_epoch.copy()
                    classifier["combined_state_epoch"] = combined_epoch.copy()
                    classifier["combined_disagreement_epoch"] = np.asarray(fusion["disagreement"], dtype=bool)
                    classifier["combined_needs_review_epoch"] = np.asarray(fusion["needs_review"], dtype=bool)
                    classifier["reviewed_combined_state_epoch"] = reviewed_epoch.copy()
                    classifier["combined_state_10hz"] = interp1d(
                        state["state_epoch_t"], combined_epoch, kind="nearest",
                        bounds_error=False,
                        fill_value=(combined_epoch[0], combined_epoch[-1]),
                    )(state["state_10hz_t"]).astype(np.int8)
                    classifier["reviewed_combined_state_10hz"] = interp1d(
                        state["state_epoch_t"], reviewed_epoch, kind="nearest",
                        bounds_error=False,
                        fill_value=(reviewed_epoch[0], reviewed_epoch[-1]),
                    )(state["state_10hz_t"]).astype(np.int8)
                    state["pupil_classifier"] = classifier
                    if mode == "combined":
                        display_epoch = combined_epoch
                    elif mode == "reviewed_combined":
                        display_epoch = reviewed_epoch
                    elif mode == "pupil_only":
                        display_epoch = np.asarray(source["state_epoch"], dtype=np.int8)
                state["state_epoch"] = np.asarray(display_epoch, dtype=np.int8)
                interp = interp1d(
                    state["state_epoch_t"], state["state_epoch"], kind="nearest",
                    bounds_error=False,
                    fill_value=(state["state_epoch"][0], state["state_epoch"][-1]),
                )
                state["state_10hz"] = interp(state["state_10hz_t"]).astype(np.int8)
                updated_states.append(state)

            for path, state in zip(source_paths, updated_states):
                directory = os.path.dirname(path)
                fd, temp_path = tempfile.mkstemp(prefix=".sleep_state_group_", suffix=".pickle", dir=directory)
                os.close(fd)
                temp_paths.append(temp_path)
                with open(temp_path, "wb") as handle:
                    pickle.dump(state, handle)
            for temp_path, path in zip(temp_paths, source_paths):
                os.replace(temp_path, path)
            temp_paths.clear()
        finally:
            for temp_path in temp_paths:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass

        current_index = exp_ids.index(self.expID)
        self._populate_from_sleep_state(updated_states[current_index], source_paths[current_index])
        self._state_dirty = False
        self._capture_saved_threshold_values()
        self._update_save_button_state()

    def _update_save_button_state(self):
        if hasattr(self, "saveButton") and self.saveButton is not None:
            self.saveButton.setEnabled(self.loaded and self._state_dirty)

    def _selection_enabled(self):
        return self.loaded and self.modeSelectionButton.isChecked()

    def onModeToggled(self, *_):
        selection_active = self._selection_enabled()
        if hasattr(self, "setSelectionStartButton"):
            self.setSelectionStartButton.setEnabled(selection_active)
            self.setSelectionEndButton.setEnabled(selection_active)
        for selector in self.span_selectors:
            try:
                selector.set_active(selection_active)
            except Exception:
                pass
        if not selection_active:
            self._clear_selection_visuals()
        slider_active = self._threshold_edit_enabled()
        for slider in [self._slider_emg, self._slider_wheel, self._slider_low_freq, self._slider_ratio]:
            if slider is not None:
                try:
                    slider.set_active(slider_active)
                except Exception:
                    pass

    def _clear_selection_visuals(self):
        self._remove_selection_patch()
        self.selection_range = None
        self._sync_selection_lines_to_range()
        if hasattr(self, "canvas") and self.canvas is not None:
            self.canvas.draw_idle()

    def _clear_layout(self, layout):
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            child_layout = item.layout()
            if widget is not None:
                widget.deleteLater()
            elif child_layout is not None:
                self._clear_layout(child_layout)

    def _refresh_state_controls(self):
        self._clear_layout(self.stateButtonsLayout)
        self.state_buttons = []
        for sc in self.state_shortcuts:
            try:
                sc.activated.disconnect()
            except Exception:
                pass
            sc.setParent(None)
        self.state_shortcuts = []
        self.state_shortcut_map = {}
        self.available_state_values = set()

        if not self.loaded:
            return

        if self.state_label_map:
            keys = sorted(int(k) for k in self.state_label_map.keys())
            state_items = []
            for key in keys:
                label = self.state_label_map.get(key)
                if label is None:
                    label = self.state_label_map.get(str(key), f"State {key}")
                state_items.append((key, label))
        else:
            unique_states = np.unique(self.state_epoch) if hasattr(self, "state_epoch") else []
            state_items = [(int(val), f"State {int(val)}") for val in unique_states]
            if not state_items:
                state_items = [(0, "State 0")]

        self.available_state_values = {state_id for state_id, _ in state_items}

        for idx, (state_id, label) in enumerate(state_items):
            btn = QPushButton(f"{idx}: {label}")
            btn.clicked.connect(lambda _, sid=state_id: self.assign_state_key(sid))
            self.stateButtonsLayout.addWidget(btn)
            self.state_buttons.append(btn)

            shortcut_key = str(idx)
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(shortcut_key), self)
            shortcut.activated.connect(lambda sid=state_id: self.assign_state_key(sid))
            self.state_shortcuts.append(shortcut)
            self.state_shortcut_map[shortcut_key] = state_id

    def _sync_threshold_widgets_to_values(self):
        self._syncing_slider = True
        try:
            self._sync_threshold_text_boxes()

            if self._thr_drag_emg is not None:
                self._thr_drag_emg.set_y(float(self.emg_rms_threshold), trigger_callback=False)
            if self._slider_emg is not None:
                self._slider_emg.set_val(float(self.emg_rms_threshold))

            if self._thr_drag_wheel is not None:
                self._thr_drag_wheel.set_y(float(self.locomotion_threshold), trigger_callback=False)
            if self._slider_wheel is not None:
                self._slider_wheel.set_val(float(self.locomotion_threshold))

            if self._thr_drag_low_freq is not None:
                self._thr_drag_low_freq.set_y(float(self.low_freq_threshold), trigger_callback=False)
            if self._slider_low_freq is not None:
                self._slider_low_freq.set_val(float(self.low_freq_threshold))

            if self._thr_drag_ratio is not None:
                self._thr_drag_ratio.set_y(float(self.theta_delta_ratio_threshold), trigger_callback=False)
            if self._slider_ratio is not None:
                self._slider_ratio.set_val(float(self.theta_delta_ratio_threshold))
            self._update_threshold_slider_captions()
        except Exception:
            pass
        finally:
            self._syncing_slider = False
        self._sync_threshold_histogram_dialog()

    def _disconnect_threshold_widgets(self):
        for obj in [self._thr_drag_emg, self._thr_drag_wheel, self._thr_drag_low_freq, self._thr_drag_ratio]:
            if obj is not None:
                try:
                    obj.disconnect()
                except Exception:
                    pass
        self._thr_drag_emg = None
        self._thr_drag_wheel = None
        self._thr_drag_low_freq = None
        self._thr_drag_ratio = None
        self._slider_emg = None
        self._slider_wheel = None
        self._slider_low_freq = None
        self._slider_ratio = None
        for ax in self._threshold_slider_axes:
            try:
                ax.remove()
            except Exception:
                pass
        self._threshold_slider_axes = []

    def _setup_threshold_widgets(self):
        """
        Create draggable lines + sliders AFTER axes exist.
        Sliders live in reserved bottom space.
        """
        self._disconnect_threshold_widgets()

        if self._ax_emg is None or self._ax_ratio is None or self._ax_low_freq is None or self._ax_wheel is None:
            return

        fig = self.figure

        # Reserve space at bottom for sliders
        fig.subplots_adjust(bottom=0.08, top=0.87, left=0.07, right=0.98, hspace=0.12)

        # Slider axes (normalized figure coords)
        ax_s_emg = fig.add_axes([0.03, 0.91, 0.17, 0.03])
        ax_s_wheel = fig.add_axes([0.27, 0.91, 0.17, 0.03])
        ax_s_low_freq = fig.add_axes([0.51, 0.91, 0.17, 0.03])
        ax_s_ratio = fig.add_axes([0.75, 0.91, 0.17, 0.03])
        self._threshold_slider_axes = [ax_s_emg, ax_s_wheel, ax_s_low_freq, ax_s_ratio]

        # Data-driven slider ranges
        emg_vals = self.emg_rms_mean_by_epoch
        if emg_vals is None:
            emg_vals = np.asarray(self.emg_rms_10hz, dtype=float)
        emg_finite = emg_vals[np.isfinite(emg_vals)]
        if emg_finite.size > 0:
            emg_max = float(np.nanmax(emg_finite))
        else:
            emg_max = max(1.0, float(self.emg_rms_threshold))
        emg_min = 0.0
        if np.isfinite(self.emg_rms_threshold):
            emg_min = min(emg_min, float(self.emg_rms_threshold))
            emg_max = max(emg_max, float(self.emg_rms_threshold))
        emg_max = max(emg_max * 1.05, emg_min + 1e-6)

        low_freq_vals = self.low_freq_power
        if low_freq_vals is None or low_freq_vals.size == 0:
            low_freq_vals = np.asarray(self.low_freq_power_smoothed, dtype=float)
        low_freq_finite = low_freq_vals[np.isfinite(low_freq_vals)]
        if low_freq_finite.size > 0:
            low_freq_min = float(np.nanmin(low_freq_finite))
            low_freq_max = float(np.nanmax(low_freq_finite))
        else:
            fallback_span = abs(float(self.low_freq_threshold)) if np.isfinite(self.low_freq_threshold) else 1.0
            low_freq_min = -fallback_span
            low_freq_max = fallback_span
        if np.isfinite(self.low_freq_threshold):
            low_freq_min = min(low_freq_min, float(self.low_freq_threshold))
            low_freq_max = max(low_freq_max, float(self.low_freq_threshold))
        low_freq_max = max(low_freq_max, low_freq_min + 1e-6)
        span = low_freq_max - low_freq_min
        if span <= 0:
            low_freq_max = low_freq_min + 1e-6

        ratio_vals = np.asarray(self.theta_delta_ratio_smoothed, dtype=float)
        ratio_finite = ratio_vals[np.isfinite(ratio_vals)]
        if ratio_finite.size > 0:
            ratio_max = float(np.nanmax(ratio_finite))
        else:
            ratio_max = max(1.0, float(self.theta_delta_ratio_threshold))
        ratio_min = 0.0
        if np.isfinite(self.theta_delta_ratio_threshold):
            ratio_min = min(ratio_min, float(self.theta_delta_ratio_threshold))
            ratio_max = max(ratio_max, float(self.theta_delta_ratio_threshold))
        ratio_max = max(ratio_max * 1.05, ratio_min + 1e-6)

        # Wheel slider range
        wheel_vals = np.asarray(self.wheel_10hz, dtype=float)
        wheel_finite = wheel_vals[np.isfinite(wheel_vals)]
        if wheel_finite.size > 0:
            wheel_max = float(np.nanmax(np.abs(wheel_finite)))
        else:
            wheel_max = max(1.0, abs(float(self.locomotion_threshold)))
        if np.isfinite(self.locomotion_threshold):
            wheel_max = max(wheel_max, abs(float(self.locomotion_threshold)))
        wheel_min = -wheel_max
        wheel_max = max(wheel_max * 1.05, wheel_min + 1e-6)

        # --- Drag callbacks (update slider + rerun classification) ---
        def on_emg_drag(y):
            if self._syncing_slider:
                return
            self.emg_rms_threshold = float(y)
            self._update_threshold_slider_captions()
            if self._slider_emg is not None:
                self._syncing_slider = True
                try:
                    self._slider_emg.set_val(float(y))
                finally:
                    self._syncing_slider = False
            self._handle_threshold_change()

        def on_low_freq_drag(y):
            if self._syncing_slider:
                return
            self.low_freq_threshold = float(y)
            self._update_threshold_slider_captions()
            if self._slider_low_freq is not None:
                self._syncing_slider = True
                try:
                    self._slider_low_freq.set_val(float(y))
                finally:
                    self._syncing_slider = False
            self._handle_threshold_change()

        def on_ratio_drag(y):
            if self._syncing_slider:
                return
            self.theta_delta_ratio_threshold = float(y)
            self._update_threshold_slider_captions()
            if self._slider_ratio is not None:
                self._syncing_slider = True
                try:
                    self._slider_ratio.set_val(float(y))
                finally:
                    self._syncing_slider = False
            self._handle_threshold_change()

        def on_wheel_drag(y):
            if self._syncing_slider:
                return
            self.locomotion_threshold = float(y)
            self._update_threshold_slider_captions()
            if self._slider_wheel is not None:
                self._syncing_slider = True
                try:
                    self._slider_wheel.set_val(float(y))
                finally:
                    self._syncing_slider = False
            self._handle_threshold_change()

        # Create draggable lines (each owns its line)
        self._thr_drag_emg = DraggableHLine(
            self._ax_emg,
            float(self.emg_rms_threshold),
            color="tab:blue",
            linestyle="--",
            linewidth=1.5,
            tolerance_px=7,
            on_changed=on_emg_drag,
            is_enabled_fn=self._threshold_edit_enabled,
        )

        self._thr_drag_low_freq = DraggableHLine(
            self._ax_low_freq,
            float(self.low_freq_threshold),
            color="tab:orange",
            linestyle="--",
            linewidth=1.5,
            tolerance_px=7,
            on_changed=on_low_freq_drag,
            is_enabled_fn=self._threshold_edit_enabled,
        )

        self._thr_drag_wheel = DraggableHLine(
            self._ax_wheel,
            float(self.locomotion_threshold),
            color="tab:orange",
            linestyle="--",
            linewidth=1.5,
            tolerance_px=7,
            on_changed=on_wheel_drag,
            is_enabled_fn=self._threshold_edit_enabled,
        )

        self._thr_drag_ratio = DraggableHLine(
            self._ax_ratio,
            float(self.theta_delta_ratio_threshold),
            color="r",
            linestyle="--",
            linewidth=1.5,
            tolerance_px=7,
            on_changed=on_ratio_drag,
            is_enabled_fn=self._threshold_edit_enabled,
        )

        # Slider callbacks (update draggable line; draggable callback does rerun)
        def on_emg_slider(val):
            if self._syncing_slider:
                return
            if not self._threshold_edit_enabled():
                self._syncing_slider = True
                try:
                    if self._slider_emg is not None:
                        self._slider_emg.set_val(float(self.emg_rms_threshold))
                finally:
                    self._syncing_slider = False
                return
            self._syncing_slider = True
            try:
                new_val = float(val)
                self.emg_rms_threshold = new_val
                if self._thr_drag_emg is not None:
                    self._thr_drag_emg.set_y(new_val, trigger_callback=False)
                self._update_threshold_slider_captions()
            finally:
                self._syncing_slider = False
            self._handle_threshold_change()

        def on_low_freq_slider(val):
            if self._syncing_slider:
                return
            if not self._threshold_edit_enabled():
                self._syncing_slider = True
                try:
                    if self._slider_low_freq is not None:
                        self._slider_low_freq.set_val(float(self.low_freq_threshold))
                finally:
                    self._syncing_slider = False
                return
            self._syncing_slider = True
            try:
                new_val = float(val)
                self.low_freq_threshold = new_val
                if self._thr_drag_low_freq is not None:
                    self._thr_drag_low_freq.set_y(new_val, trigger_callback=False)
                self._update_threshold_slider_captions()
            finally:
                self._syncing_slider = False
            self._handle_threshold_change()

        def on_wheel_slider(val):
            if self._syncing_slider:
                return
            if not self._threshold_edit_enabled():
                self._syncing_slider = True
                try:
                    if self._slider_wheel is not None:
                        self._slider_wheel.set_val(float(self.locomotion_threshold))
                finally:
                    self._syncing_slider = False
                return
            self._syncing_slider = True
            try:
                new_val = float(val)
                self.locomotion_threshold = new_val
                if self._thr_drag_wheel is not None:
                    self._thr_drag_wheel.set_y(new_val, trigger_callback=False)
                self._update_threshold_slider_captions()
            finally:
                self._syncing_slider = False
            self._handle_threshold_change()

        def on_ratio_slider(val):
            if self._syncing_slider:
                return
            if not self._threshold_edit_enabled():
                self._syncing_slider = True
                try:
                    if self._slider_ratio is not None:
                        self._slider_ratio.set_val(float(self.theta_delta_ratio_threshold))
                finally:
                    self._syncing_slider = False
                return
            self._syncing_slider = True
            try:
                new_val = float(val)
                self.theta_delta_ratio_threshold = new_val
                if self._thr_drag_ratio is not None:
                    self._thr_drag_ratio.set_y(new_val, trigger_callback=False)
                self._update_threshold_slider_captions()
            finally:
                self._syncing_slider = False
            self._handle_threshold_change()

        # Create sliders
        self._slider_emg = Slider(ax_s_emg, "EMG", emg_min, emg_max, valinit=float(self.emg_rms_threshold))
        self._slider_wheel = Slider(ax_s_wheel, "Locomotion", wheel_min, wheel_max, valinit=float(self.locomotion_threshold))
        self._slider_low_freq = Slider(
            ax_s_low_freq,
            "Low-freq",
            low_freq_min,
            low_freq_max,
            valinit=float(self.low_freq_threshold),
        )
        self._slider_ratio = Slider(ax_s_ratio, "Theta ratio", ratio_min, ratio_max, valinit=float(self.theta_delta_ratio_threshold))

        for sl in [self._slider_emg, self._slider_wheel, self._slider_low_freq, self._slider_ratio]:
            try:
                sl.valtext.set_visible(False)
            except Exception:
                pass
        self._update_threshold_slider_captions()

        self._slider_emg.on_changed(on_emg_slider)
        self._slider_wheel.on_changed(on_wheel_slider)
        self._slider_low_freq.on_changed(on_low_freq_slider)
        self._slider_ratio.on_changed(on_ratio_slider)

    # -----------------------------
    # Plotting
    # -----------------------------
    def plotTraces(self):
        if not hasattr(self, "emg_rms_10hz"):
            return

        # Preserve current zoom/pan limits when redrawing the figure.
        prev_limits = None
        if (
            not self._reset_plot_view_on_next_refresh
            and isinstance(self._axs, np.ndarray)
            and self._axs.size >= 8
        ):
            prev_limits = []
            for ax in self._axs[:8]:
                try:
                    prev_limits.append((ax.get_xlim(), ax.get_ylim()))
                except Exception:
                    prev_limits.append((None, None))

        # saturation percentage
        sat_pct = self._parse_saturation_percent()
        if not self.spec_range_manual:
            self._set_spec_percentiles_from_saturation(sat_pct, update_sliders=True)

        # masking (existing behaviour)
        epoch_moving = self._compute_epoch_motion_mask()
        selected_exclusion_mask = self._selected_exclusion_epoch_mask()
        plot_epoch_mask = epoch_moving | selected_exclusion_mask
        eeg_time_mask = self._epoch_mask_for_times(self.eeg_10hz_t, selected_exclusion_mask)
        spectrogram_time_mask = self._epoch_mask_for_times(self.eeg_spectrogram_t, selected_exclusion_mask)
        ratio_masked = np.asarray(self.theta_delta_ratio_smoothed, dtype=float)
        if ratio_masked.size > 0:
            ratio_masked = ratio_masked.copy()
            if plot_epoch_mask.size == ratio_masked.size:
                ratio_masked[plot_epoch_mask] = np.nan
        else:
            ratio_masked = np.full_like(self.epoch_t, np.nan, dtype=float)

        # Full rebuild
        self.figure.clear()

        axs = self.figure.subplots(
            8, 1, sharex=True,
            gridspec_kw={'height_ratios': [1, 1, 1, 1, 3, 1, 1, 1]}
        )
        self._axs = axs

        # Colors
        emg_color = 'tab:blue'
        wheel_color = 'tab:orange'

        # 1) Pupil diameter
        ax0 = axs[0]
        eye_t = np.asarray(self.eye_frame_times, dtype=float) if self.eye_frame_times is not None else np.array([], dtype=float)
        if eye_t.size > 0:
            if self._is_line_visible("pupil_left"):
                try:
                    left_r = np.asarray(self.left_eyedat.get("radius", []), dtype=float)
                    n = min(eye_t.size, left_r.size)
                    if n > 0:
                        left_d = left_r[:n]
                        finite_left = left_d[np.isfinite(left_d)]
                        if finite_left.size > 0:
                            left_cap = float(np.percentile(finite_left, 80.0))
                            left_d = np.minimum(left_d, left_cap)
                        ax0.plot(eye_t[:n], left_d, color="tab:red", linewidth=1.0, label="Left pupil")
                except Exception:
                    pass
            if self._is_line_visible("pupil_right"):
                try:
                    right_r = np.asarray(self.right_eyedat.get("radius", []), dtype=float)
                    n = min(eye_t.size, right_r.size)
                    if n > 0:
                        right_d = right_r[:n]
                        finite_right = right_d[np.isfinite(right_d)]
                        if finite_right.size > 0:
                            right_cap = float(np.percentile(finite_right, 80.0))
                            right_d = np.minimum(right_d, right_cap)
                        ax0.plot(eye_t[:n], right_d, color="tab:purple", linewidth=1.0, label="Right pupil")
                except Exception:
                    pass
        ax0.set_ylabel("Pupil\nradius")
        ax0.spines['top'].set_visible(False)
        ax0.spines['right'].set_visible(False)
        ax0.tick_params(axis='x', labelbottom=False)
        if self._is_line_visible("pupil_left") or self._is_line_visible("pupil_right"):
            try:
                ax0.legend(loc="upper right", fontsize=7, frameon=False)
            except Exception:
                pass

        # 2) EMG RMS
        ax1 = axs[1]
        if self._is_line_visible("emg"):
            ax1.plot(self.emg_rms_10hz_t, self.emg_rms_10hz, color=emg_color, label="EMG RMS")
        ax1.set_ylabel("EMG\nRMS", color=emg_color)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        ax1.tick_params(axis='y', labelcolor=emg_color)
        ax1.tick_params(axis='x', labelbottom=False)
        ax1.spines['left'].set_color(emg_color)

        # 3) Wheel
        ax2 = axs[2]
        if self._is_line_visible("wheel"):
            ax2.plot(self.wheel_10hz_t, self.wheel_10hz, color=wheel_color, label="Wheel")
        ax2.set_ylabel("Wheel", color=wheel_color)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.tick_params(axis='y', labelcolor=wheel_color)
        ax2.spines['left'].set_color(wheel_color)
        ax2.tick_params(axis='x', labelbottom=False)
        try:
            ax2.patch.set_alpha(0.0)
        except Exception:
            pass
        finite_wheel = np.asarray(self.wheel_10hz, dtype=float)
        finite_wheel = finite_wheel[np.isfinite(finite_wheel)]
        if finite_wheel.size > 0:
            max_abs_wheel = max(np.max(np.abs(finite_wheel)), abs(self.locomotion_threshold), 1e-6)
            ax2.set_ylim(-max_abs_wheel, max_abs_wheel)
        else:
            span = max(abs(self.locomotion_threshold), 1.0)
            ax2.set_ylim(-span, span)
        ax2.axhline(0, color="0.7", linestyle="--", linewidth=0.8)
        if (
            isinstance(self.face_motion_10hz, np.ndarray)
            and isinstance(self.face_motion_10hz_t, np.ndarray)
            and self.face_motion_10hz.size > 0
        ):
            motion_ax = ax2.twinx()
            motion_signal = self.face_motion_10hz
            window_samples = max(1, int(round(self.motion_smoothing_secs * 10)))
            if window_samples > 1:
                motion_signal = self._smooth_signal(motion_signal, window_samples)
            motion_vals = self._zscore_safe(motion_signal)
            if self._is_line_visible("motion"):
                motion_ax.plot(
                    self.face_motion_10hz_t,
                    motion_vals,
                    color="0.4",
                    linewidth=1.0,
                    label="Motion",
                    zorder=4,
                )
            motion_ax.set_ylabel("Motion", color="0.4")
            motion_ax.tick_params(axis='y', labelcolor="0.4")
            motion_ax.spines['top'].set_visible(False)
            motion_ax.spines['right'].set_color("0.4")
            finite_motion = motion_vals[np.isfinite(motion_vals)]
            if finite_motion.size > 0:
                max_abs_motion = max(np.max(np.abs(finite_motion)), 1e-6)
                motion_ax.set_ylim(-max_abs_motion, max_abs_motion)
            if self._is_line_visible("motion"):
                motion_ax.axhline(0, color="0.6", linestyle="--", linewidth=0.8)
            try:
                motion_ax.set_zorder(1)
                ax2.set_zorder(2)
                motion_ax.patch.set_alpha(0.0)
                ax2.patch.set_alpha(0.0)
            except Exception:
                pass

        # 4) EEG 10 Hz
        ax3 = axs[3]
        if self._is_line_visible("eeg"):
            eeg_display = np.asarray(self.eeg_10hz, dtype=float).copy()
            if eeg_display.size == eeg_time_mask.size:
                eeg_display[eeg_time_mask] = np.nan
            ax3.plot(self.eeg_10hz_t, eeg_display)
        ax3.set_ylabel("EEG")
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)
        ax3.tick_params(axis='x', labelbottom=False)

        # 5) EEG spectrogram, 0–20 Hz, saturation, pixelated
        ax4 = axs[4]
        max_freq = 20.0
        if (
            self.eeg_spectrogram.size > 0 and
            self.eeg_spectrogram_freqs.size == self.eeg_spectrogram.shape[0]
        ):
            freqs = self.eeg_spectrogram_freqs.astype(float)
            spec = self.eeg_spectrogram

            band_mask = (freqs >= 0) & (freqs <= max_freq)
            if np.any(band_mask):
                freqs_band = freqs[band_mask]
                spec_band = np.asarray(spec[band_mask, :], dtype=float).copy()
                if spec_band.shape[1] == spectrogram_time_mask.size:
                    spec_band[:, spectrogram_time_mask] = np.nan

                t0 = float(self.eeg_spectrogram_t[0])
                t1 = float(self.eeg_spectrogram_t[-1])

                vals = spec_band[np.isfinite(spec_band)]
                vmin = vmax = None
                if vals.size > 0:
                    low_p = float(self.spec_min_percentile)
                    high_p = float(self.spec_max_percentile)
                    vmin = np.percentile(vals, low_p)
                    vmax = np.percentile(vals, high_p)
                    if vmin == vmax:
                        vmin -= 1e-6
                        vmax += 1e-6

                im_args = dict(
                    aspect="auto",
                    origin="lower",
                    extent=[t0, t1, float(freqs_band[0]), float(freqs_band[-1])],
                    interpolation='nearest'
                )
                if vmin is not None and vmax is not None:
                    im_args["vmin"] = vmin
                    im_args["vmax"] = vmax

                ax4.imshow(spec_band, **im_args)
                ax4.set_ylim(0, max_freq)

        delta_low, delta_high = self.delta_band
        theta_low, theta_high = self.theta_band
        for y, color in [
            (delta_low, 'white'),
            (delta_high, 'white'),
            (theta_low, 'cyan'),
            (theta_high, 'cyan'),
        ]:
            ax4.axhline(y=y, color=color, linestyle=':', linewidth=1)

        ax4.set_ylabel("Freq (Hz)")
        ax4.spines['top'].set_visible(False)
        ax4.spines['right'].set_visible(False)
        ax4.tick_params(axis='x', labelbottom=False)

        # 6) Low-frequency power
        ax5 = axs[5]
        low_freq_source = (
            self.low_freq_power_smoothed
            if isinstance(self.low_freq_power_smoothed, np.ndarray) and self.low_freq_power_smoothed.size > 0
            else self.low_freq_power
        )
        low_freq_vals = np.asarray(low_freq_source, dtype=float)
        if low_freq_vals.size > 0:
            lf_masked = low_freq_vals.copy()
            if lf_masked.size == plot_epoch_mask.size:
                lf_masked[plot_epoch_mask] = np.nan
        else:
            lf_masked = np.full_like(self.epoch_t, np.nan, dtype=float)
        if self._is_line_visible("low_freq"):
            ax5.plot(self.epoch_t, lf_masked, color='tab:orange', label="Low-freq power")
        ax5.set_ylabel("Low freq\npower")
        ax5.spines['top'].set_visible(False)
        ax5.spines['right'].set_visible(False)
        ax5.tick_params(axis='x', labelbottom=False)
        # 7) Ratio plot
        ax6 = axs[6]
        if self._is_line_visible("ratio"):
            ax6.plot(self.epoch_t, ratio_masked, color='tab:green')
        ax6.set_ylabel("θ/δ")
        ax6.spines['top'].set_visible(False)
        ax6.spines['right'].set_visible(False)
        ax6.tick_params(axis='x', labelbottom=False)

        # 8) State axis (epoch-level)
        ax7 = axs[7]
        ax7.set_ylabel("State")
        ax7.set_xlabel("Time (s)")
        ax7.spines['top'].set_visible(False)
        ax7.spines['right'].set_visible(False)

        self._ax_emg = ax1
        self._ax_wheel = ax2
        self._ax_low_freq = ax5
        self._ax_ratio = ax6
        self._ax_state = ax7

        # Draw state once (from current arrays)
        self._draw_state_axis(ax7)

        self._setup_selection_vlines()

        # Vertical lines (current playhead)
        self.vlines = []
        current_time = self._current_time()
        for ax in axs:
            vline = ax.axvline(x=current_time, color='k', linestyle='--')
            self.vlines.append(vline)

        self._setup_span_selectors()
        self._restore_selection_patch()

        # Threshold widgets (draggable lines + sliders)
        self._setup_threshold_widgets()
        self.onModeToggled()

        if prev_limits is not None and len(prev_limits) == 8:
            for ax, (xlim, ylim) in zip(self._axs[:8], prev_limits):
                if xlim is not None:
                    try:
                        if len(xlim) == 2 and np.all(np.isfinite(xlim)):
                            ax.set_xlim(xlim)
                    except Exception:
                        pass
                if ylim is not None:
                    try:
                        if len(ylim) == 2 and np.all(np.isfinite(ylim)):
                            ax.set_ylim(ylim)
                    except Exception:
                        pass

        self.canvas.draw()
        self._reset_plot_view_on_next_refresh = False

    def _draw_state_axis(self, ax6, preserve_xlim=None):
        if preserve_xlim is not None:
            try:
                x_limits = tuple(preserve_xlim)
            except Exception:
                x_limits = None
        else:
            x_limits = None

        ax6.cla()
        ax6.set_ylabel("State")
        ax6.set_xlabel("Time (s)")
        ax6.spines['top'].set_visible(False)
        ax6.spines['right'].set_visible(False)

        t = np.asarray(self.state_epoch_t, dtype=float)
        s = np.asarray(self.state_epoch, dtype=int)

        color_map = {-1: 'tab:red', 0: 'k', 1: '0.5', 2: 'tab:blue', 3: 'tab:green'}

        if self._is_line_visible("state"):
            for state_val, col in color_map.items():
                mask = (s == state_val)
                y = np.where(mask, s, np.nan)
                ax6.step(t, y, where="post", color=col, linewidth=1.5)

        if self.state_label_map is not None:
            try:
                keys = sorted({int(k) for k in self.state_label_map.keys()} | {-1})
                labels = [self.state_label_map.get(k, self.state_label_map.get(str(k), 'unassigned' if k == -1 else f'State {k}')) for k in keys]
                ax6.set_yticks(keys)
                ax6.set_yticklabels(labels)
                for tick, key in zip(ax6.get_yticklabels(), keys):
                    tick.set_color(color_map.get(key, 'k'))
            except Exception:
                pass
        else:
            ticks = [-1, 0, 1, 2, 3]
            labels = ['unassigned', 'active wake', 'quiet wake', 'nrem', 'rem']
            ax6.set_yticks(ticks)
            ax6.set_yticklabels(labels)
            for tick, key in zip(ax6.get_yticklabels(), ticks):
                tick.set_color(color_map.get(key, 'k'))

        if x_limits is not None and len(x_limits) == 2:
            try:
                if np.all(np.isfinite(x_limits)):
                    ax6.set_xlim(x_limits)
            except Exception:
                pass

    def _update_state_axis_only(self):
        if self._ax_state is None:
            return

        x_limits = None
        try:
            x_limits = self._ax_state.get_xlim()
        except Exception:
            x_limits = None

        self._draw_state_axis(self._ax_state, preserve_xlim=x_limits)

        # restore vertical line in state axis and keep others untouched
        current_time = self._current_time()
        try:
            self._ax_state.axvline(x=current_time, color='k', linestyle='--')
        except Exception:
            pass

        # Redrawing the state axis removes its old artists, including the
        # selection overlays. Rebuild both overlay types on all trace axes.
        self._setup_selection_vlines()
        self._restore_selection_patch()

        self.canvas.draw_idle()

    # -----------------------------
    # Main
    # -----------------------------
if __name__ == "__main__":
    # Prefer software GL on X11 to avoid noisy GLX FBConfig/XVisual fallback warnings.
    os.environ.setdefault("QT_OPENGL", "software")
    os.environ.setdefault("QT_XCB_GL_INTEGRATION", "none")
    QtCore.QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseSoftwareOpenGL, True)
    app = QApplication(sys.argv)
    win = VideoAnalysisApp()
    win.showMaximized()
    sys.exit(app.exec())
