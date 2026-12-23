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
from PyQt6.QtGui import QFont, QColor, QPalette
from PyQt6.QtCore import Qt

from gui.main_window import MainWindow


DARK_STYLESHEET = """
QMainWindow {
    background-color: #1e1e20;
    color: #e0e0e0;
}

QWidget {
    background-color: #1e1e20;
    color: #dcdcdc;
    font-size: 13px;
}

QMenuBar {
    background-color: #252528;
    color: #e0e0e0;
    border-bottom: 1px solid #333336;
}

QMenuBar::item {
    background: transparent;
    padding: 5px 10px;
}

QMenuBar::item:selected {
    background-color: #38383e;
}

QMenu {
    background-color: #252528;
    color: #e0e0e0;
    border: 1px solid #444;
}

QMenu::item {
    padding: 6px 20px;
}

QMenu::item:selected {
    background-color: #0d6efd;
    color: #ffffff;
}

QMenu::separator {
    height: 1px;
    background-color: #444;
    margin: 4px 0;
}

QToolBar {
    background-color: #252528;
    border-bottom: 1px solid #333336;
    spacing: 6px;
    padding: 3px;
}

QToolButton {
    background-color: transparent;
    color: #e0e0e0;
    padding: 4px 8px;
    border-radius: 4px;
}

QToolButton:hover {
    background-color: #38383e;
}

QToolButton:pressed {
    background-color: #0d6efd;
}

QToolButton:disabled {
    color: #666666;
}

QStatusBar {
    background-color: #18181a;
    color: #a0a0a0;
    border-top: 1px solid #2d2d30;
    font-size: 12px;
}

QSplitter::handle {
    background-color: #2e2e32;
    width: 3px;
}

QTabWidget::pane {
    border: 1px solid #38383c;
    background-color: #232326;
    border-radius: 4px;
}

QTabBar::tab {
    background-color: #1c1c1e;
    color: #aaa;
    padding: 7px 12px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    border: 1px solid #303034;
    border-bottom: none;
    margin-right: 2px;
}

QTabBar::tab:selected {
    background-color: #232326;
    color: #4db8ff;
    font-weight: bold;
    border-bottom: 1px solid #232326;
}

QTabBar::tab:hover:!selected {
    background-color: #2a2a2e;
    color: #ddd;
}

QGroupBox {
    border: 1px solid #3e3e44;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 12px;
    font-weight: bold;
    color: #4db8ff;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 5px;
    background-color: #1e1e20;
}

QPushButton {
    background-color: #2e2e33;
    color: #e6e6e6;
    border: 1px solid #484850;
    padding: 6px 12px;
    border-radius: 4px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #3b3b42;
    border-color: #5a5a65;
}

QPushButton:pressed {
    background-color: #0d6efd;
    border-color: #0d6efd;
    color: #ffffff;
}

QPushButton:disabled {
    background-color: #1e1e22;
    color: #555555;
    border-color: #2d2d32;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #333338;
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background: #0d6efd;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #e0e0e0;
    border: 1px solid #777;
    width: 14px;
    margin-top: -5px;
    margin-bottom: -5px;
    border-radius: 7px;
}

QSlider::handle:horizontal:hover {
    background: #ffffff;
    border-color: #0d6efd;
}

QComboBox, QSpinBox {
    background-color: #2a2a2e;
    color: #eee;
    border: 1px solid #444;
    border-radius: 4px;
    padding: 4px 8px;
}

QComboBox:hover, QSpinBox:hover {
    border-color: #5a5a65;
}

QComboBox::drop-down {
    border: none;
}

QCheckBox {
    color: #ddd;
    spacing: 6px;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 3px;
    border: 1px solid #555;
    background-color: #2a2a2e;
}

QCheckBox::indicator:checked {
    background-color: #0d6efd;
    border-color: #0d6efd;
}

QScrollBar:vertical {
    border: none;
    background: #1e1e20;
    width: 10px;
}

QScrollBar::handle:vertical {
    background: #3a3a40;
    min-height: 20px;
    border-radius: 5px;
}

QScrollBar::handle:vertical:hover {
    background: #4f4f58;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QScrollBar:horizontal {
    border: none;
    background: #1e1e20;
    height: 10px;
}

QScrollBar::handle:horizontal {
    background: #3a3a40;
    min-width: 20px;
    border-radius: 5px;
}

QScrollBar::handle:horizontal:hover {
    background: #4f4f58;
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
    font = QFont("Segoe UI", 10)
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
