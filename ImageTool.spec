# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller 打包配置 —— OpenCV 图像处理与像素检测工具

构建命令（在工程根目录执行）：
    pyinstaller ImageTool.spec --noconfirm

产物：
    dist/ImageTool.exe          # 单文件可执行程序（--onefile）

说明：
    * console=False  —— 打包为 GUI 程序，双击运行不弹出黑色控制台窗口
    * 工程无外部资源文件（图标 / qss / 字体），因此 datas 为空
    * excludes 里剔除的都是本项目用不到的重量级库，仅用于缩减体积，
      不影响功能；若日后新增功能用到其中某个库，把它从列表移除即可
"""

import sys
from pathlib import Path

PROJECT_DIR = Path(SPECPATH).resolve()

APP_NAME = "ImageTool"

# ---------------------------------------------------------------------------
# 本项目实际只用到：PyQt6(QtCore/QtGui/QtWidgets) + opencv-python + numpy
# 下面这些库要么是 PyInstaller/conda 环境里被间接引用的，要么体积很大却用不到
# ---------------------------------------------------------------------------
EXCLUDES = [
    # 与本工程无关的科学计算 / 绘图 / 交互式环境
    "tkinter",
    "matplotlib",
    "scipy",
    "pandas",
    "PIL",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "nose",
    "docutils",
    "sqlite3",
    "pydoc_data",
    # PyQt6 中未使用的功能模块（体积较大，尤其 WebEngine / Qml / Quick）
    "PyQt6.QtWebEngineCore",
    "PyQt6.QtWebEngineWidgets",
    "PyQt6.QtWebEngineQuick",
    "PyQt6.QtQml",
    "PyQt6.QtQuick",
    "PyQt6.QtQuick3D",
    "PyQt6.QtQuickWidgets",
    "PyQt6.Qt3DCore",
    "PyQt6.Qt3DRender",
    "PyQt6.Qt3DInput",
    "PyQt6.Qt3DAnimation",
    "PyQt6.Qt3DExtras",
    "PyQt6.QtCharts",
    "PyQt6.QtDataVisualization",
    "PyQt6.QtGraphs",
    "PyQt6.QtMultimedia",
    "PyQt6.QtMultimediaWidgets",
    "PyQt6.QtDesigner",
    "PyQt6.QtHelp",
    "PyQt6.QtBluetooth",
    "PyQt6.QtNfc",
    "PyQt6.QtPositioning",
    "PyQt6.QtLocation",
    "PyQt6.QtTest",
    "PyQt6.QtRemoteObjects",
    "PyQt6.QtScxml",
    "PyQt6.QtSensors",
    "PyQt6.QtSerialPort",
    "PyQt6.QtTextToSpeech",
    "PyQt6.QtWebSockets",
    "PyQt6.QtWebChannel",
    "PyQt6.QtPdf",
    "PyQt6.QtPdfWidgets",
    "PyQt6.QtSpatialAudio",
    "PyQt6.QtNetworkAuth",
]

# 本项目自身的模块，显式声明避免包名解析遗漏
HIDDEN_IMPORTS = [
    "gui",
    "gui.main_window",
    "gui.canvas",
    "gui.control_panel",
    "gui.pixel_hud",
    "gui.caliper_item",
    "gui.qr_roi_item",
    "core",
    "core.image_processor",
    "core.history_manager",
    "core.qr_decoder",
    "algo",
    "algo.caliper",
    "algo.caliper.types",
    "algo.caliper.edge",
    "utils",
    "utils.io_utils",
]

# 剔除 Qt 中显然不会用到的 Qt6*.dll（按文件名前缀匹配）
# 注意：绝不能包含 Qt6Core / Qt6Gui / Qt6Widgets / Qt6Svg 等运行必需项
QT_DLL_DROP_PREFIXES = (
    "Qt6WebEngine",
    "Qt6Qml",
    "Qt6Quick",
    "Qt63D",
    "Qt6Charts",
    "Qt6DataVisualization",
    "Qt6Graphs",
    "Qt6Multimedia",
    "Qt6Designer",
    "Qt6Help",
    "Qt6Bluetooth",
    "Qt6Nfc",
    "Qt6Positioning",
    "Qt6Location",
    "Qt6Test",
    "Qt6RemoteObjects",
    "Qt6Scxml",
    "Qt6Sensors",
    "Qt6SerialPort",
    "Qt6TextToSpeech",
    "Qt6WebSockets",
    "Qt6WebChannel",
    "Qt6Pdf",
    "Qt6SpatialAudio",
    "Qt6NetworkAuth",
)


# ---------------------------------------------------------------------------
# 不打包 MSVC C++ 运行库（解决退出时"Failed to remove temporary directory"弹窗）
# ---------------------------------------------------------------------------
# 现象：单文件模式关闭程序时，弹出警告框
#       "Failed to remove temporary directory: ...\_MEIxxxxxx"
#
# 原因：有一类第三方注入型 DLL（常见于杀毒软件 / 安全管控客户端）会加载进程里
#       的 MSVCP140.dll。由于单文件模式把解压目录加进了 DLL 搜索路径，它们会绑定
#       到我们打进临时目录的那一份副本；程序退出时该副本仍被引用无法卸载，于是
#       PyInstaller 删不掉临时目录，就在没有控制台的 GUI 程序里弹出这个警告框。
#       （官方 issue: pyinstaller/pyinstaller#7106、#8701）
#
# 解法：不打包这几个 DLL，改用系统自带的 VC++ 2015-2022 运行库。Win10/Win11 上
#       装了任意大型软件（Chrome/Office 等）基本都自带；本机 System32 已确认齐全。
#
# 如果目标机器可能缺少 VC++ 运行库，把下面这行改为：DROP_DLL_NAMES = ()
# 即恢复打包这些 DLL（免运行库依赖，但可能重新出现退出弹窗）。
# ---------------------------------------------------------------------------
DROP_DLL_NAMES = {
    "MSVCP140.dll",                 # ★ 实测被锁定的就是这一个
    "MSVCP140_1.dll",
    "MSVCP140_2.dll",
    "MSVCP140_atomic_wait.dll",
    "MSVCP140_codecvt_ids.dll",
    "VCRUNTIME140.dll",
    "VCRUNTIME140_1.dll",
    "CONCRT140.dll",
}


# ---------------------------------------------------------------------------
# conda 环境专属修正
# ---------------------------------------------------------------------------
# conda 环境的 C 运行库统一放在 <env>\Library\bin，这个目录不在 PyInstaller 的
# DLL 搜索路径里，导致 Python 自带的扩展模块（_ctypes / _lzma / _bz2 / _decimal /
# pyexpat / zstd）缺少依赖 DLL。显式声明后 PyInstaller 才会把它们一起打进去。
# 若使用非 conda 的官方 Python，这些文件不存在，下面的判断会自动跳过。
# ---------------------------------------------------------------------------
CONDA_RUNTIME_DLLS = [
    "ffi.dll",           # _ctypes 依赖
    "liblzma.dll",       # _lzma 依赖
    "zstd.dll",          # _zstd 依赖
    "LIBBZ2.dll",        # _bz2 依赖
    "libmpdec-4.dll",    # _decimal 依赖
    "libexpat.dll",      # pyexpat 依赖
]

_conda_lib_bin = Path(sys.prefix) / "Library" / "bin"
extra_binaries = []
for _dll in CONDA_RUNTIME_DLLS:
    _p = _conda_lib_bin / _dll
    if _p.is_file():
        extra_binaries.append((str(_p), "."))
    else:
        print("[ImageTool.spec] 跳过不存在的 DLL：%s" % _dll)


a = Analysis(
    [str(PROJECT_DIR / "main.py")],
    pathex=[str(PROJECT_DIR)],
    binaries=extra_binaries,
    datas=[],
    hiddenimports=HIDDEN_IMPORTS,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
    optimize=1,
)

# ---------------------------------------------------------------------------
# 体积裁剪：丢掉未使用的 Qt6 DLL / 未用到的 Qt 插件目录
# ---------------------------------------------------------------------------
pyz = PYZ(a.pure)

_filtered_binaries = []
_dropped = []
for dest_name, src_path, typecode in a.binaries:
    base = dest_name.replace("\\", "/").split("/")[-1]
    if base.startswith(QT_DLL_DROP_PREFIXES) or base in DROP_DLL_NAMES:
        _dropped.append(dest_name)
        continue
    _filtered_binaries.append((dest_name, src_path, typecode))

print("[ImageTool.spec] 已剔除的 Qt 二进制文件：%d 个" % len(_dropped))
for _name in _dropped:
    print("    -", _name)


exe = EXE(
    pyz,
    a.scripts,
    _filtered_binaries,
    a.datas,
    [],
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,          # UPX 压缩易损坏 Qt DLL，保持关闭
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,      # GUI 程序：不显示控制台窗口
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,          # 如需自定义图标：icon="app.ico"
)
