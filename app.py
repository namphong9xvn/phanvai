import multiprocessing
import sys
multiprocessing.freeze_support()
import torch  # phải nạp trước PySide6 để tránh lỗi DLL trên Windows
from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QApplication, QCheckBox, QFileDialog, QHBoxLayout, QHeaderView,
                               QLineEdit, QMainWindow, QMessageBox, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)
import core


class Worker(QThread):
    log, done, fail = Signal(str), Signal(object, str), Signal(str)

    def __init__(self, *args):
        super().__init__()
        self.args = args

    def run(self):
        try:
            self.done.emit(*core.process(*self.args, self.log.emit))
        except Exception as e:
            self.fail.emit(f"{type(e).__name__}: {e}")


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lọc sub tiếng Trung")
        self.resize(1200, 700)
        self.media = self.srt = ""
        self.rows, self.stop_at = [], 0
        self.player, self.output = QMediaPlayer(), QAudioOutput()
        self.player.setAudioOutput(self.output)
        self.player.positionChanged.connect(
            lambda p: p >= self.stop_at and self.player.pause())

        bar = QHBoxLayout()

        def button(label, fn):
            b = QPushButton(label)
            b.clicked.connect(fn)
            bar.addWidget(b)
            return b

        self.b_media = button("Chọn video/âm thanh", self.pick_media)
        self.b_srt = button("Chọn file SRT", self.pick_srt)
        self.junk = QLineEdit()
        self.junk.setPlaceholderText("Chữ rác cần xoá, cách nhau bằng dấu phẩy")
        bar.addWidget(self.junk, 1)
        self.llm = QCheckBox("Dùng AI (Ollama)")
        self.llm.setChecked(True)
        bar.addWidget(self.llm)
        self.b_run = button("Xử lý", self.run)
        button("Đổi A↔B", self.swap)
        button("Xuất SRT", self.export)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Giây", "Sub gốc", "Máy nghe", "Kết quả (sửa được)", "A/B", "Ghi chú", "Nghe"])
        self.table.setWordWrap(True)
        head = self.table.horizontalHeader()
        for c in (1, 2, 3, 5):
            head.setSectionResizeMode(c, QHeaderView.Stretch)
        self.table.cellClicked.connect(self.play)

        box = QWidget()
        layout = QVBoxLayout(box)
        layout.addLayout(bar)
        layout.addWidget(self.table)
        self.setCentralWidget(box)

    def pick_media(self):
        f = QFileDialog.getOpenFileName(self, "Video hoặc âm thanh")[0]
        if f:
            self.media = f
            self.b_media.setText(QUrl.fromLocalFile(f).fileName())

    def pick_srt(self):
        f = QFileDialog.getOpenFileName(self, "File sub", "", "SubRip (*.srt)")[0]
        if f:
            self.srt = f
            self.b_srt.setText(QUrl.fromLocalFile(f).fileName())

    def run(self):
        if not (self.media and self.srt):
            return QMessageBox.information(self, "Thiếu file", "Chọn video/âm thanh và file SRT.")
        junk = [x.strip() for x in self.junk.text().replace("，", ",").split(",") if x.strip()]
        self.b_run.setEnabled(False)
        self.worker = Worker(self.media, self.srt, junk, self.llm.isChecked())
        self.worker.log.connect(self.statusBar().showMessage)
        self.worker.done.connect(self.show_rows)
        self.worker.fail.connect(lambda m: QMessageBox.critical(self, "Lỗi", m))
        self.worker.finished.connect(lambda: self.b_run.setEnabled(True))
        self.worker.start()

    def show_rows(self, rows, wav):
        self.rows = rows
        self.player.setSource(QUrl.fromLocalFile(wav))
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            values = [f"{r['start']:.1f}", r["raw"], r["heard"], r["text"],
                      r["spk"], r["note"], "▶"]
            for c, v in enumerate(values):
                item = QTableWidgetItem(v)
                if c not in (3, 4):
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if r["note"]:
                    item.setBackground(QColor("#fff3b0"))
                    item.setForeground(QColor("black"))
                self.table.setItem(i, c, item)
        self.table.resizeRowsToContents()
        self.statusBar().showMessage(f"Xong: {len(rows)} câu. Dòng vàng cần xem lại.")

    def play(self, row, col):
        if col != 6:
            return
        r = self.rows[row]
        self.player.pause()
        self.stop_at = 10 ** 12
        self.player.setPosition(int(r["start"] * 1000))
        self.stop_at = int(r["end"] * 1000)
        self.player.play()

    def swap(self):
        for i in range(self.table.rowCount()):
            item = self.table.item(i, 4)
            item.setText({"A": "B", "B": "A"}.get(item.text(), item.text()))

    def export(self):
        if not self.rows:
            return
        f = QFileDialog.getSaveFileName(self, "Lưu sub", "sub_da_loc.srt", "SubRip (*.srt)")[0]
        if f:
            for i, r in enumerate(self.rows):
                r["text"] = self.table.item(i, 3).text()
                r["spk"] = self.table.item(i, 4).text().strip().upper()
            core.write_srt(f, self.rows)


if "--selftest" in sys.argv:  # GitHub dùng để kiểm tra bản exe
    import imageio_ffmpeg
    import numpy as np
    from funasr import AutoModel
    from pypinyin import lazy_pinyin
    x = np.random.default_rng(0).normal(0, 0.1, 16000).astype("float32")
    AutoModel(model="paraformer-zh", device="cpu", disable_update=True).generate(input=x, fs=16000)
    AutoModel(model="cam++", device="cpu", disable_update=True).generate(input=x)
    core.pitch(x)
    lazy_pinyin("中")
    imageio_ffmpeg.get_ffmpeg_exe()
    print("SELFTEST OK")
    sys.exit(0)

app = QApplication(sys.argv)
window = Main()
window.show()
sys.exit(app.exec())
