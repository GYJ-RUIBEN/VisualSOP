"""
文件名称：Main.py
文件作用：启动桌面工作台
主要输入：命令行参数和工位配置
主要输出：PyQt 主窗口或离屏自检状态
依赖模块：PyQt6、Database、UI
在整个项目中的位置：应用入口
"""
import argparse
import logging
import sys

from Project import ROOT, configure_process


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check", action="store_true", help="打开并关闭界面，不访问摄像头")
    args = parser.parse_args()
    configure_process()
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication
    from Database.Database import Database
    from UI.MainWindow import MainWindow

    logging.basicConfig(filename=ROOT / "Logs" / "station.log", encoding="utf-8", level=logging.INFO)
    app = QApplication([sys.argv[0]])
    app.setApplicationName("VisualSOP")
    database = Database(ROOT / "Cache" / "ui-self-check.db" if args.self_check else None)
    window = MainWindow(database)
    window.show()
    if args.self_check:
        QTimer.singleShot(200, app.quit)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
