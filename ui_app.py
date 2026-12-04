"""
Main UI Application - Calorie Predictor
Optimized for 800x480 4.3" touch display on Raspberry Pi 5.
"""

import os
import cv2
from datetime import datetime

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGraphicsDropShadowEffect,
)
from PySide6.QtCore import (
    Qt, QThread, QThreadPool, QPropertyAnimation, QEasingCurve,
    QRect, QTimer,
)
from PySide6.QtGui import (
    QPixmap, QImage, QFont, QColor, QPainter, QPen, QBrush,
    QLinearGradient,
)

from camera_worker import CameraWorker
from gemini_client import GeminiScanWorker
from config import COLORS, DISPLAY_WIDTH, DISPLAY_HEIGHT

# ── Debug helper ──────────────────────────────────────────────────────────────
def ui_dbg(msg):
    print(f"[UI DEBUG] {msg}", flush=True)


class CalorieApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(DISPLAY_WIDTH, DISPLAY_HEIGHT)
        self.setWindowTitle("NutriScan AI")
        self.setStyleSheet(f"background-color: {COLORS['bg_dark']};")
        self.current_frame_bgr = None
        self.is_scanning = False
        self.scan_dots = 0
        self._last_snapshot_path = ""
        ui_dbg("CalorieApp.__init__() — building UI")
        self._build_ui()
        self._start_camera()
        self._setup_animations()

    def _build_ui(self):
        # Live camera feed (always behind everything)
        self.camera_label = QLabel(self)
        self.camera_label.setGeometry(0, 0, DISPLAY_WIDTH, DISPLAY_HEIGHT)
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setStyleSheet("background-color: #0a1018;")

        # Frozen snapshot shown during / after scanning
        self.snapshot_label = QLabel(self)
        self.snapshot_label.setGeometry(0, 0, DISPLAY_WIDTH, DISPLAY_HEIGHT)
        self.snapshot_label.setAlignment(Qt.AlignCenter)
        self.snapshot_label.setStyleSheet("background-color: #0a1018;")
        self.snapshot_label.hide()

        self._build_status_bar()
        self._build_scan_button()
        self._build_results_overlay()
        self._build_loading_overlay()

    def _build_status_bar(self):
        self.status_bar = QWidget(self)
        self.status_bar.setGeometry(0, 0, DISPLAY_WIDTH, 44)
        self.status_bar.setStyleSheet(
            "background-color: rgba(15, 25, 35, 180);"
            "border-bottom: 1px solid rgba(0, 212, 255, 40);"
        )
        layout = QHBoxLayout(self.status_bar)
        layout.setContentsMargins(16, 0, 16, 0)
        title = QLabel("⚡ NutriScan AI")
        title.setFont(QFont("Segoe UI", 13, QFont.Bold))
        title.setStyleSheet(f"color: {COLORS['accent_blue']}; background: transparent;")
        self.status_label = QLabel("● Starting...")
        self.status_label.setFont(QFont("Segoe UI", 10))
        self.status_label.setStyleSheet(f"color: {COLORS['text_secondary']}; background: transparent;")
        self.status_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(title)
        layout.addStretch()
        layout.addWidget(self.status_label)

    def _build_scan_button(self):
        container = QWidget(self)
        container.setGeometry(0, DISPLAY_HEIGHT - 88, DISPLAY_WIDTH, 88)
        container.setStyleSheet("background: transparent;")
        layout = QHBoxLayout(container)
        layout.setContentsMargins(24, 8, 24, 18)
        self.scan_btn = QPushButton("📷  SCAN FOOD")
        self.scan_btn.setFixedHeight(58)
        self.scan_btn.setCursor(Qt.PointingHandCursor)
        self.scan_btn.setFont(QFont("Segoe UI", 15, QFont.Bold))
        self.scan_btn.setStyleSheet(
            "QPushButton { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,"
            "stop:0 #00b4d8, stop:1 #0077b6); color: white; border: none;"
            "border-radius: 16px; padding: 0 40px; }"
            "QPushButton:pressed { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,"
            f"stop:0 #0096c7, stop:1 #005f8a); }}"
            f"QPushButton:disabled {{ background: {COLORS['bg_card']}; color: {COLORS['text_muted']}; }}"
        )
        self.scan_btn.clicked.connect(self._on_scan_clicked)
        glow = QGraphicsDropShadowEffect()
        glow.setColor(QColor(0, 180, 216, 120))
        glow.setBlurRadius(28)
        glow.setOffset(0, 0)
        self.scan_btn.setGraphicsEffect(glow)
        layout.addWidget(self.scan_btn)
        self.scan_btn_container = container

    def _build_loading_overlay(self):
        self.loading_overlay = QWidget(self)
        self.loading_overlay.setGeometry(0, 0, DISPLAY_WIDTH, DISPLAY_HEIGHT)
        self.loading_overlay.setStyleSheet("background-color: rgba(10,16,24,200);")
        self.loading_overlay.hide()
        layout = QVBoxLayout(self.loading_overlay)
        layout.setAlignment(Qt.AlignCenter)
        self.loading_label = QLabel("🔍 Analyzing food...")
        self.loading_label.setFont(QFont("Segoe UI", 18, QFont.Bold))
        self.loading_label.setStyleSheet(f"color: {COLORS['accent_blue']}; background: transparent;")
        self.loading_label.setAlignment(Qt.AlignCenter)
        sub = QLabel("Gemini AI is identifying nutrients")
        sub.setFont(QFont("Segoe UI", 10))
        sub.setStyleSheet(f"color: {COLORS['text_secondary']}; background: transparent;")
        sub.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.loading_label)
        layout.addSpacing(6)
        layout.addWidget(sub)
        self.loading_timer = QTimer()
        self.loading_timer.timeout.connect(self._animate_dots)

    def _build_results_overlay(self):
        self.results_panel = QWidget(self)
        self.results_panel.setGeometry(0, DISPLAY_HEIGHT, DISPLAY_WIDTH, DISPLAY_HEIGHT)
        self.results_panel.setStyleSheet(
            "background: qlineargradient(x1:0,y1:0,x2:0,y2:1,"
            "stop:0 rgba(15,25,35,248), stop:1 rgba(10,18,28,255));"
        )
        ml = QVBoxLayout(self.results_panel)
        ml.setContentsMargins(20, 10, 20, 14)
        ml.setSpacing(6)
        # header
        hl = QHBoxLayout()
        self.food_name_label = QLabel("Food Name")
        self.food_name_label.setFont(QFont("Segoe UI", 17, QFont.Bold))
        self.food_name_label.setStyleSheet(f"color: {COLORS['text_primary']}; background: transparent;")
        self.food_name_label.setWordWrap(True)
        self.confidence_badge = QLabel("95%")
        self.confidence_badge.setFixedSize(50, 26)
        self.confidence_badge.setAlignment(Qt.AlignCenter)
        self.confidence_badge.setFont(QFont("Segoe UI", 9, QFont.Bold))
        self.confidence_badge.setStyleSheet(
            f"background-color: rgba(0,212,255,30); color: {COLORS['accent_blue']};"
            "border: 1px solid rgba(0,212,255,80); border-radius: 13px;"
        )
        hl.addWidget(self.food_name_label, 1)
        hl.addWidget(self.confidence_badge)
        ml.addLayout(hl)
        self.serving_label = QLabel("Serving: ~1 plate")
        self.serving_label.setFont(QFont("Segoe UI", 9))
        self.serving_label.setStyleSheet(f"color: {COLORS['text_secondary']}; background: transparent;")
        ml.addWidget(self.serving_label)
        # stats
        sl = QHBoxLayout()
        sl.setSpacing(12)
        self.calorie_widget = CalorieCircle()
        self.calorie_widget.setFixedSize(120, 120)
        sl.addWidget(self.calorie_widget)
        macros_l = QVBoxLayout()
        macros_l.setSpacing(8)
        self.protein_bar = MacroBar("Protein", COLORS["protein_color"])
        self.carbs_bar = MacroBar("Carbs", COLORS["carbs_color"])
        self.fat_bar = MacroBar("Fat", COLORS["fat_color"])
        macros_l.addWidget(self.protein_bar)
        macros_l.addWidget(self.carbs_bar)
        macros_l.addWidget(self.fat_bar)
        macros_l.addStretch()
        sl.addLayout(macros_l, 1)
        ml.addLayout(sl, 1)
        # health + insight
        il = QHBoxLayout()
        il.setSpacing(10)
        self.health_badge = HealthBadge()
        self.health_badge.setFixedSize(56, 56)
        il.addWidget(self.health_badge)
        self.insight_label = QLabel("")
        self.insight_label.setFont(QFont("Segoe UI", 9))
        self.insight_label.setStyleSheet(f"color: {COLORS['text_secondary']}; background: transparent;")
        self.insight_label.setWordWrap(True)
        il.addWidget(self.insight_label, 1)
        ml.addLayout(il)
        # rescan button
        self.rescan_btn = QPushButton("🔄  SCAN AGAIN")
        self.rescan_btn.setFixedHeight(50)
        self.rescan_btn.setCursor(Qt.PointingHandCursor)
        self.rescan_btn.setFont(QFont("Segoe UI", 13, QFont.Bold))
        self.rescan_btn.setStyleSheet(
            "QPushButton { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,"
            "stop:0 #00b4d8, stop:1 #0077b6); color: white; border: none;"
            "border-radius: 14px; }"
            "QPushButton:pressed { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,"
            "stop:0 #0096c7, stop:1 #005f8a); }"
        )
        self.rescan_btn.clicked.connect(self._on_rescan)
        ml.addWidget(self.rescan_btn)

    def _setup_animations(self):
        self.slide_in = QPropertyAnimation(self.results_panel, b"geometry")
        self.slide_in.setDuration(400)
        self.slide_in.setEasingCurve(QEasingCurve.OutCubic)
        self.slide_out = QPropertyAnimation(self.results_panel, b"geometry")
        self.slide_out.setDuration(300)
        self.slide_out.setEasingCurve(QEasingCurve.InCubic)

    def _show_results(self):
        self.slide_in.setStartValue(QRect(0, DISPLAY_HEIGHT, DISPLAY_WIDTH, DISPLAY_HEIGHT))
        self.slide_in.setEndValue(QRect(0, 0, DISPLAY_WIDTH, DISPLAY_HEIGHT))
        self.results_panel.show()
        self.results_panel.raise_()
        self.slide_in.start()

    def _hide_results(self):
        self.slide_out.setStartValue(QRect(0, 0, DISPLAY_WIDTH, DISPLAY_HEIGHT))
        self.slide_out.setEndValue(QRect(0, DISPLAY_HEIGHT, DISPLAY_WIDTH, DISPLAY_HEIGHT))
        self.slide_out.start()

    def _animate_dots(self):
        self.scan_dots = (self.scan_dots + 1) % 4
        self.loading_label.setText(f"🔍 Analyzing food{'.' * self.scan_dots}")

    def _start_camera(self):
        self.camera_thread = QThread()
        self.camera_worker = CameraWorker()
        self.camera_worker.moveToThread(self.camera_thread)
        self.camera_thread.started.connect(self.camera_worker.start)
        self.camera_worker.frame_ready.connect(self._on_frame)
        self.camera_worker.frame_bgr_ready.connect(self._on_bgr)
        self.camera_worker.status_changed.connect(self._on_status)
        self.camera_worker.finished.connect(self.camera_thread.quit)
        self.camera_thread.start()

    def _on_frame(self, qimg: QImage):
        pm = QPixmap.fromImage(qimg).scaled(
            DISPLAY_WIDTH, DISPLAY_HEIGHT, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation
        )
        if pm.width() > DISPLAY_WIDTH or pm.height() > DISPLAY_HEIGHT:
            x = (pm.width() - DISPLAY_WIDTH) // 2
            y = (pm.height() - DISPLAY_HEIGHT) // 2
            pm = pm.copy(x, y, DISPLAY_WIDTH, DISPLAY_HEIGHT)
        self.camera_label.setPixmap(pm)

    def _on_bgr(self, frame):
        self.current_frame_bgr = frame

    def _on_status(self, s):
        ok = "ready" in s.lower() or "online" in s.lower()
        c = COLORS["accent_green"] if ok else COLORS["accent_orange"]
        self.status_label.setText(f"● {s}")
        self.status_label.setStyleSheet(f"color: {c}; background: transparent;")

    def _on_scan_clicked(self):
        ui_dbg("Scan button clicked")

        # ── Guard checks ───────────────────────────────────────────────────────
        if self.current_frame_bgr is None:
            ui_dbg("ERROR: current_frame_bgr is None — camera has not delivered "
                   "a frame yet. Check camera_worker logs above.")
            self._on_status("No camera frame yet — check camera")
            return
        if self.is_scanning:
            ui_dbg("Already scanning — ignoring click")
            return

        frame = self.current_frame_bgr.copy()
        h, w = frame.shape[:2]
        ui_dbg(f"Captured frame: {w}x{h} pixels")

        # ── Verify this is NOT a fake simulation frame ─────────────────────────
        # Simulation frames are solid gradient — check corner pixel variance
        sample = frame[0:50, 0:50].astype(float)
        variance = float(sample.std())
        ui_dbg(f"Frame corner variance: {variance:.2f}  "
               f"(low = possible simulation frame)")
        if variance < 3.0:
            ui_dbg("WARNING: Frame looks like a simulation / blank image!")

        # ── Save snapshot to disk ──────────────────────────────────────────────
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshots")
        os.makedirs(snap_dir, exist_ok=True)
        snap_path = os.path.join(snap_dir, f"snap_{ts}.jpg")

        ok = cv2.imwrite(snap_path, frame)
        ui_dbg(f"Snapshot save: {'OK' if ok else 'FAILED'} → {snap_path}")
        if ok:
            size_kb = os.path.getsize(snap_path) // 1024
            ui_dbg(f"Snapshot size on disk: {size_kb} KB")
        self._last_snapshot_path = snap_path if ok else ""

        # ── Resize debug: verify 128×128 ───────────────────────────────────────
        import cv2 as _cv2
        resized_check = _cv2.resize(frame, (128, 128))
        ui_dbg(f"128×128 resize check: shape={resized_check.shape}  "
               f"dtype={resized_check.dtype}")

        # ── Display frozen snapshot in UI ──────────────────────────────────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        pm = QPixmap.fromImage(qimg).scaled(
            DISPLAY_WIDTH, DISPLAY_HEIGHT,
            Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation
        )
        if pm.width() > DISPLAY_WIDTH or pm.height() > DISPLAY_HEIGHT:
            x = (pm.width() - DISPLAY_WIDTH) // 2
            y = (pm.height() - DISPLAY_HEIGHT) // 2
            pm = pm.copy(x, y, DISPLAY_WIDTH, DISPLAY_HEIGHT)
        self.snapshot_label.setPixmap(pm)
        self.snapshot_label.show()
        self.snapshot_label.raise_()
        ui_dbg("Frozen snapshot displayed in UI")

        # ── Start Gemini scan ─────────────────────────────────────────────────
        self.is_scanning = True
        self.scan_btn.setEnabled(False)
        self.scan_dots = 0
        self.loading_overlay.show()
        self.loading_overlay.raise_()
        self.loading_timer.start(400)

        ui_dbg(f"Launching GeminiScanWorker with image_path='{snap_path}'")
        worker = GeminiScanWorker(frame, image_path=snap_path if ok else "")
        worker.signals.success.connect(self._on_success)
        worker.signals.error.connect(self._on_error)
        QThreadPool.globalInstance().start(worker)

    def _on_success(self, data: dict):
        self.is_scanning = False
        self.loading_timer.stop()
        self.loading_overlay.hide()

        food  = data.get("food_name", "Unknown")
        conf  = data.get("confidence", "?")
        cal   = data.get("calories", 0)
        p     = data.get("protein", 0)
        c     = data.get("carbs", 0)
        f     = data.get("fat", 0)
        hs    = data.get("health_score", 50)

        ui_dbg("=" * 50)
        ui_dbg("SCAN SUCCESS — results received:")
        ui_dbg(f"  Predicted class : {food}")
        ui_dbg(f"  Confidence      : {conf}%")
        ui_dbg(f"  Calories        : {cal} kcal")
        ui_dbg(f"  Protein         : {p} g")
        ui_dbg(f"  Carbs           : {c} g")
        ui_dbg(f"  Fat             : {f} g")
        ui_dbg(f"  Health score    : {hs}/100")
        ui_dbg(f"  Insight         : {data.get('insight', '')}")
        ui_dbg(f"  Snapshot used   : {self._last_snapshot_path or '(memory only)'}")
        ui_dbg("=" * 50)

        self.food_name_label.setText(food)
        self.serving_label.setText(f"Serving: {data.get('serving', 'N/A')}")
        self.confidence_badge.setText(f"{conf}%")
        self.calorie_widget.set_value(cal)
        self.protein_bar.set_value(p, self._pct(p, 4, cal))
        self.carbs_bar.set_value(c, self._pct(c, 4, cal))
        self.fat_bar.set_value(f, self._pct(f, 9, cal))
        self.health_badge.set_score(hs)
        self.insight_label.setText(data.get("insight", ""))
        self._show_results()

    def _pct(self, g, cpg, tot):
        return min(100, int((g * cpg / max(1, tot)) * 100))

    def _on_error(self, msg):
        ui_dbg(f"SCAN ERROR: {msg}")
        self.is_scanning = False
        self.scan_btn.setEnabled(True)
        self.loading_timer.stop()
        self.loading_overlay.hide()
        # Return to live feed
        self.snapshot_label.hide()
        self._on_status(f"Error: {msg[:50]}")

    def _on_rescan(self):
        self.scan_btn.setEnabled(True)
        # Show live feed again
        self.snapshot_label.hide()
        self._hide_results()

    def closeEvent(self, event):
        if hasattr(self, "camera_worker"):
            self.camera_worker.stop()
        if hasattr(self, "camera_thread"):
            self.camera_thread.quit()
            self.camera_thread.wait(2000)
        event.accept()


class CalorieCircle(QWidget):
    def __init__(self):
        super().__init__()
        self._cal = 0
        self._anim = 0
        self._t = QTimer()
        self._t.timeout.connect(self._step)

    def set_value(self, v):
        self._cal = v
        self._anim = 0
        self._t.start(16)

    def _step(self):
        s = max(1, (self._cal - self._anim) // 8)
        self._anim = min(self._cal, self._anim + s)
        if self._anim >= self._cal:
            self._anim = self._cal
            self._t.stop()
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w // 2, h // 2
        r = min(w, h) // 2 - 6
        p.setPen(QPen(QColor(COLORS["border"]), 5))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(cx - r, cy - r, r * 2, r * 2)
        arc = min(360, int((self._anim / max(1, 800)) * 360))
        g = QLinearGradient(0, 0, w, h)
        g.setColorAt(0.0, QColor("#00d4ff"))
        g.setColorAt(0.5, QColor("#00e676"))
        g.setColorAt(1.0, QColor("#ffab40"))
        pen = QPen(QBrush(g), 6)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.drawArc(cx - r, cy - r, r * 2, r * 2, 90 * 16, -arc * 16)
        p.setPen(QColor(COLORS["text_primary"]))
        p.setFont(QFont("Segoe UI", 24, QFont.Bold))
        p.drawText(QRect(0, cy - 24, w, 36), Qt.AlignCenter, str(self._anim))
        p.setFont(QFont("Segoe UI", 8))
        p.setPen(QColor(COLORS["text_secondary"]))
        p.drawText(QRect(0, cy + 12, w, 16), Qt.AlignCenter, "kcal")
        p.end()


class MacroBar(QWidget):
    def __init__(self, name, color):
        super().__init__()
        self._name = name
        self._color = color
        self._val = 0
        self._pct = 0
        self._apct = 0
        self._t = QTimer()
        self._t.timeout.connect(self._step)
        self.setFixedHeight(30)

    def set_value(self, v, pct):
        self._val = v
        self._pct = pct
        self._apct = 0
        self._t.start(16)

    def _step(self):
        s = max(1, (self._pct - self._apct) // 6)
        self._apct = min(self._pct, self._apct + s)
        if self._apct >= self._pct:
            self._apct = self._pct
            self._t.stop()
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.setPen(QColor(COLORS["text_secondary"]))
        p.setFont(QFont("Segoe UI", 8))
        p.drawText(0, 11, self._name)
        p.setPen(QColor(self._color))
        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        p.drawText(QRect(0, 0, w - 2, 14), Qt.AlignRight | Qt.AlignVCenter,
                   f"{self._val}g ({self._pct}%)")
        by, bh = 16, 9
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(COLORS["bg_card_light"]))
        p.drawRoundedRect(0, by, w, bh, 4, 4)
        fw = max(0, int(w * self._apct / 100))
        if fw > 0:
            g = QLinearGradient(0, 0, fw, 0)
            bc = QColor(self._color)
            g.setColorAt(0.0, bc.lighter(130))
            g.setColorAt(1.0, bc)
            p.setBrush(QBrush(g))
            p.drawRoundedRect(0, by, fw, bh, 4, 4)
        p.end()


class HealthBadge(QWidget):
    def __init__(self):
        super().__init__()
        self._score = 0

    def set_score(self, s):
        self._score = max(0, min(100, s))
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w // 2, h // 2
        r = min(w, h) // 2 - 3
        if self._score >= 70:
            c = QColor(COLORS["accent_green"])
        elif self._score >= 40:
            c = QColor(COLORS["accent_orange"])
        else:
            c = QColor(COLORS["accent_red"])
        p.setPen(QPen(c.darker(200), 3))
        p.setBrush(QColor(c.red(), c.green(), c.blue(), 30))
        p.drawEllipse(cx - r, cy - r, r * 2, r * 2)
        p.setPen(c)
        p.setFont(QFont("Segoe UI", 13, QFont.Bold))
        p.drawText(QRect(0, cy - 12, w, 18), Qt.AlignCenter, str(self._score))
        p.setFont(QFont("Segoe UI", 6))
        p.drawText(QRect(0, cy + 6, w, 12), Qt.AlignCenter, "health")
        p.end()
