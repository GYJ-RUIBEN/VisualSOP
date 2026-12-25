"""
文件名称：pointer_test.py
文件作用：在被测显示器呈现真实指针和定位标记
主要输入：系统实际指针及标定边距
主要输出：全屏测试图与物理显示像素尺寸
依赖模块：PyQt6、tools.project
在整个项目中的位置：被测端独立入口
"""
import argparse
import sys

from tools.project import configure_process, load_config

configure_process()
from PyQt6.QtCore import QPointF, Qt, QTimer
from PyQt6.QtGui import QColor, QCursor, QPainter
from PyQt6.QtWidgets import QApplication, QWidget


class PointerWindow(QWidget):
    def __init__(self, inset):
        super().__init__()
        self.inset = inset
        self.armed = False
        self.setWindowTitle("VisualSOP · PointerTest")
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(16)

    def layout_info(self):
        ratio = self.devicePixelRatioF()
        return ratio, round(self.width() * ratio), round(self.height() * ratio)

    def reset_position(self):
        """仅在未进入测试时把系统指针移到左侧安全位置。"""
        if self.armed:
            return
        point = QPointF((self.inset + 42) / self.devicePixelRatioF(), self.height() / 2).toPoint()
        QCursor.setPos(self.mapToGlobal(point))

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        elif event.key() == Qt.Key.Key_Space:
            self.armed = not self.armed
            self.update()
        elif event.key() == Qt.Key.Key_R:
            self.reset_position()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0d121b"))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        ratio, width, height = self.layout_info()
        inset = self.inset / ratio
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#ff00ff"))
        for x, y in [(inset, inset), (self.width() - inset, inset),
                     (self.width() - inset, self.height() - inset), (inset, self.height() - inset)]:
            painter.drawEllipse(QPointF(x, y), 9 / ratio, 9 / ratio)
        pointer = self.mapFromGlobal(QCursor.pos())
        if self.rect().contains(pointer):
            painter.setBrush(QColor("#00ff00"))
            painter.drawEllipse(QPointF(pointer), 11 / ratio, 11 / ratio)
        painter.setPen(QColor("#bdc7d3"))
        mode = "测试中 · Space 结束" if self.armed else "R 重置 · Space 进入测试"
        painter.drawText(int(inset + 12), int(inset + 36),
                         f"{width} × {height} px  |  标记边距 {self.inset} px  |  {mode}  |  Esc 退出")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    app = QApplication([sys.argv[0]])
    config = load_config("Station")
    window = PointerWindow(config["marker_inset_px"])
    window.showFullScreen()

    def ready():
        _, width, height = window.layout_info()
        print(f"有效显示 {width} × {height} 物理像素", flush=True)
        if args.self_check:
            app.quit()
        else:
            window.reset_position()

    QTimer.singleShot(200, ready)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
