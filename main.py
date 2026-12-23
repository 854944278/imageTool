"""
Entry point for the OpenCV Image Processing and Pixel Inspector Application.
"""

import sys
import os
from pathlib import Path

# Ensure the project directory is on sys.path regardless of directory name
project_dir = Path(__file__).resolve().parent
if str(project_dir) not in sys.path:
    sys.path.insert(0, str(project_dir))

from PyQt6.QtWidgets import QApplication
from PyQt6.QtGui import QFont

from gui.main_window import MainWindow


DARK_STYLESHEET = """
QMainWindow {
    background-color: #181a1f;
    color: #e2e6ee;
}

QWidget {
    background-color: #181a1f;
    color: #d8dde6;
    font-size: 12px;
}

QLabel {
    background-color: transparent;
}

QMenuBar {
    background-color: #1f2228;
    color: #dfe4ec;
    border-bottom: 1px solid #2d313a;
    padding: 1px 4px;
}

QMenuBar::item {
    background: transparent;
    padding: 5px 10px;
    border-radius: 4px;
}

QMenuBar::item:selected {
    background-color: #2f3440;
}

QMenu {
    background-color: #22252c;
    color: #e2e6ee;
    border: 1px solid #383d48;
    padding: 4px;
}

QMenu::item {
    padding: 6px 22px 6px 14px;
    border-radius: 4px;
}

QMenu::item:selected {
    background-color: #2563eb;
    color: #ffffff;
}

QMenu::separator {
    height: 1px;
    background-color: #343944;
    margin: 4px 6px;
}

QToolBar {
    background-color: #1f2228;
    border-bottom: 1px solid #2d313a;
    spacing: 4px;
    padding: 4px 8px;
}

QToolBar::separator {
    background-color: #323742;
    width: 1px;
    margin: 4px 6px;
}

QToolButton {
    background-color: transparent;
    color: #d8dde6;
    border: 1px solid transparent;
    padding: 5px 10px;
    border-radius: 5px;
    font-weight: 500;
}

QToolButton:hover {
    background-color: #2b303a;
    border-color: #3a404d;
}

QToolButton:pressed {
    background-color: #1d4ed8;
    border-color: #2563eb;
    color: #ffffff;
}

QToolButton:checked {
    background-color: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
    font-weight: 600;
}

QToolButton:checked:hover {
    background-color: #1d4ed8;
}

QToolButton:disabled {
    color: #5c6370;
    background-color: transparent;
    border-color: transparent;
}

QStatusBar {
    background-color: #14161a;
    color: #9aa3b2;
    border-top: 1px solid #282c34;
    font-size: 12px;
}

QStatusBar QLabel {
    padding: 0 6px;
    color: #9aa3b2;
}

QSplitter::handle {
    background-color: #262932;
    width: 3px;
}

QSplitter::handle:hover {
    background-color: #3b82f6;
}

/* 顶部主选项卡 */
QTabWidget::pane {
    border: 1px solid #2e323c;
    background-color: #20232a;
    border-radius: 6px;
    top: -1px;
}

QTabBar::tab {
    background-color: #181a1f;
    color: #9aa3b2;
    padding: 7px 14px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    border: 1px solid transparent;
    border-bottom: none;
    margin-right: 3px;
    font-weight: 500;
}

QTabBar::tab:selected {
    background-color: #20232a;
    color: #60a5fa;
    border-color: #2e323c;
    font-weight: 600;
}

QTabBar::tab:hover:!selected {
    background-color: #242830;
    color: #e2e6ee;
}

/* 卡片容器与分节标题 */
QFrame[card="true"] {
    background-color: #252830;
    border: 1px solid #323744;
    border-radius: 6px;
}

QWidget[tabPage="true"] {
    background-color: #20232a;
}

QWidget[transparentBg="true"] {
    background-color: transparent;
}

QLabel[sectionTitle="true"] {
    color: #7cb3ff;
    font-weight: 600;
    font-size: 12px;
    padding: 0;
}

QLabel[muted="true"] {
    color: #8f98a8;
    font-size: 11px;
}

QFrame[divider="true"] {
    background-color: #323744;
    max-height: 1px;
    min-height: 1px;
}

QGroupBox {
    background-color: #252830;
    border: 1px solid #323744;
    border-radius: 6px;
    margin-top: 8px;
    padding-top: 10px;
    font-weight: 600;
    color: #7cb3ff;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
    background-color: #20232a;
}

QScrollArea {
    background-color: transparent;
    border: none;
}

QScrollArea > QWidget > QWidget {
    background-color: #20232a;
}

/* 按钮层级：常规 / 主动作 / 分段切换 / 轻量链接 */
QPushButton {
    background-color: #2b2f3a;
    color: #e2e6ee;
    border: 1px solid #3d4352;
    padding: 5px 10px;
    border-radius: 5px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #353b48;
    border-color: #4f576a;
}

QPushButton:pressed {
    background-color: #1d4ed8;
    border-color: #2563eb;
    color: #ffffff;
}

QPushButton:disabled {
    background-color: #1e2027;
    color: #5a616e;
    border-color: #2a2e38;
}

QPushButton[primary="true"] {
    background-color: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
    font-weight: 600;
}

QPushButton[primary="true"]:hover {
    background-color: #1d4ed8;
    border-color: #60a5fa;
}

QPushButton[primary="true"]:disabled {
    background-color: #1e2a40;
    border-color: #243554;
    color: #687b9c;
}

QPushButton[segmented="true"] {
    background-color: #1b1d23;
    border: 1px solid #323744;
    color: #9aa3b2;
    padding: 5px 6px;
    border-radius: 4px;
    font-weight: 500;
}

QPushButton[segmented="true"]:hover {
    background-color: #282c36;
    color: #e2e6ee;
}

QPushButton[segmented="true"]:checked {
    background-color: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
    font-weight: 600;
}

QPushButton[ghost="true"] {
    background-color: transparent;
    border: 1px solid transparent;
    color: #9aa3b2;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 11px;
}

QPushButton[ghost="true"]:hover {
    background-color: #2f3440;
    color: #e2e6ee;
}

/* 滑块、输入框、下拉框、数值框 */
QSlider {
    background-color: transparent;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #323744;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #3b82f6;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #e2e6ee;
    border: 1px solid #5c6578;
    width: 13px;
    margin-top: -5px;
    margin-bottom: -5px;
    border-radius: 6px;
}

QSlider::handle:horizontal:hover {
    background: #ffffff;
    border-color: #3b82f6;
}

QComboBox, QSpinBox, QLineEdit {
    background-color: #1b1e24;
    color: #e6eaf2;
    border: 1px solid #3a404f;
    border-radius: 4px;
    padding: 3px 6px;
    min-height: 20px;
}

QComboBox:hover, QSpinBox:hover, QLineEdit:hover {
    border-color: #525b70;
}

QComboBox:focus, QSpinBox:focus, QLineEdit:focus {
    border-color: #3b82f6;
}

QComboBox:disabled, QSpinBox:disabled, QLineEdit:disabled {
    background-color: #191b20;
    color: #646c7a;
    border-color: #2a2e38;
}

QComboBox::drop-down {
    border: none;
    width: 18px;
}

QComboBox QAbstractItemView {
    background-color: #22252c;
    color: #e2e6ee;
    border: 1px solid #3d4352;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
}

QCheckBox {
    background-color: transparent;
    color: #d8dde6;
    spacing: 6px;
}

QCheckBox:disabled {
    color: #606775;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #4c5366;
    background-color: #1b1e24;
}

QCheckBox::indicator:checked {
    background-color: #2563eb;
    border-color: #3b82f6;
}

/* 表格 */
QTableWidget {
    background-color: #1b1e24;
    alternate-background-color: #20242c;
    color: #dde2ec;
    gridline-color: #2c303a;
    border: 1px solid #323744;
    border-radius: 4px;
    selection-background-color: #1e3a6e;
    selection-color: #ffffff;
}

QHeaderView::section {
    background-color: #252830;
    color: #9aa3b2;
    border: none;
    border-bottom: 1px solid #323744;
    border-right: 1px solid #2c303a;
    padding: 4px 6px;
    font-weight: 600;
    font-size: 11px;
}

/* 滚动条 */
QScrollBar:vertical {
    border: none;
    background: transparent;
    width: 8px;
    margin: 2px 0;
}

QScrollBar::handle:vertical {
    background: #3a404e;
    min-height: 24px;
    border-radius: 4px;
}

QScrollBar::handle:vertical:hover {
    background: #525a6e;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QScrollBar:horizontal {
    border: none;
    background: transparent;
    height: 8px;
    margin: 0 2px;
}

QScrollBar::handle:horizontal {
    background: #3a404e;
    min-width: 24px;
    border-radius: 4px;
}

QScrollBar::handle:horizontal:hover {
    background: #525a6e;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}
"""


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("OpenCV Image Inspector")
    app.setStyleSheet(DARK_STYLESHEET)

    # Clean default font
    font = QFont("Segoe UI", 9)
    font.setStyleHint(QFont.StyleHint.SansSerif)
    app.setFont(font)

    window = MainWindow()

    # If an image path was supplied via command-line arguments, open it immediately
    if len(sys.argv) > 1:
        initial_img = sys.argv[1]
        if os.path.exists(initial_img):
            window.load_image_from_path(initial_img)

    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
