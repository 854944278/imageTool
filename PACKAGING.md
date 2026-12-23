# PyInstaller 打包完整指南 —— 以 15imageTool 为例

> 本指南记录把 `15imageTool`（PyQt6 + OpenCV）打包成 `dist/ImageTool.exe` 的**完整过程**，
> 包括环境准备、配置编写、验证方法，以及本次真实踩到的两个坑和排查思路。
> 所有数据均为本机实测，不是通用建议的转述。

---

## 0. 快速开始（TL;DR）

```bash
# 一键构建（工程根目录，双击也行）
build_exe.bat

# 或手动执行
D:\anaconda3\envs\qtTest\python.exe -m PyInstaller ImageTool.spec --noconfirm

# 产物
dist\ImageTool.exe
```

| 关键指标 | 实测值 |
| :--- | :--- |
| 构建耗时 | 约 1 分 25 秒 |
| 产物大小 | 83 MB |
| 首次启动耗时 | 约 6~7 秒（需解压到临时目录） |
| 运行内存 | 约 190 MB |

---

## 1. 先搞懂原理，再动手

### 1.1 PyInstaller 做了什么

它**不是编译**，而是"打包 + 自带解释器"：

```
main.py
  │
  ├─ ① 分析 (Analysis)：从 main.py 出发递归解析所有 import，
  │     得到"需要哪些 .py 模块 + 哪些 DLL/.pyd"
  │     本项目实际依赖：PyQt6(QtCore/QtGui/QtWidgets) + opencv-python + numpy
  │
  ├─ ② 收集：把 Python 解释器(python314.dll)、依赖 DLL、Qt 插件、
  │     字节码全部拷到一起
  │
  ├─ ③ 生成：bootloader(引导程序) + 归档包(PKG) 拼成一个 exe
  │
  └─ ④ 运行时：exe 启动 → 解压到临时目录 → 启动 Python 解释器执行字节码
```

**关键认知**：打包成功 ≠ 能用。原因就在第 ④ 步——运行时依赖的 DLL、Qt 插件、
文件路径，任何一环缺失都会静默失败或闪退。所以本指南第 7 节专门讲验证。

### 1.2 单文件 vs 单目录（最核心的选择）

| | `--onefile`（单文件） | `--onedir`（单目录） |
| :--- | :--- | :--- |
| 产物 | 一个 exe | 一个文件夹（exe + 依赖） |
| 启动 | **慢**，每次启动都要把全部内容解压到 `%TEMP%\_MEIxxxxxx` | 快，直接加载 |
| 磁盘 | 每次启动临时占用 83MB，退出后删除 | 只有一份 |
| 分发 | 一个文件，最省事 | 需打包成 zip |
| 风险 | 解压目录可能被占用导致删除失败（见第 5 节坑 2） | 无此问题 |
| 多开 | 每个实例独立解压，占磁盘 | 共享 |

**本项目选了单文件 + GUI 程序**，因为要发给别人，一个 exe 最省事。
如果启动速度或稳定性优先，把 spec 末尾的 `EXE(...)` 换成
`EXE(...)` + `COLLECT(...)` 即可切到单目录模式。

### 1.3 三个必须知道的概念

| 概念 | 含义 | 对你的影响 |
| :--- | :--- | :--- |
| `sys._MEIPASS` | 冻结后 exe 运行时解压目录 | 读外部资源要基于它，不能用 `__file__` 的上级目录 |
| `sys.frozen` | 是否处于打包环境 | 可用来区分开发/发布行为 |
| `__file__` | 冻结后指向 `_MEIPASS` 内的路径 | 本项目 `main.py` 用它加 `sys.path`，打包后依然有效 |

> **本项目的运气好**：没有任何外部资源文件（图标、qss、字体、模型），
> 图片读写走 OpenCV 而不是 Qt 资源，所以 `datas=[]` 就够了，不需要处理
> `sys._MEIPASS` 路径问题。**这也是打包前值得先确认的一件事**——
> 先 grep 一遍代码里的资源引用（本项目搜索 `.png/.ico/.qss/.ttf/json` 只搜到
> 文件对话框的过滤字符串和默认文件名，确认无外部资源）。

---

## 2. 环境准备（决定性的一步）

### 2.1 选哪个 Python —— 本次的真实环境矩阵

打包必须在**运行依赖齐全**的环境里做。本机实测情况：

| 环境 | Python | PyQt6 | OpenCV | numpy | PyInstaller |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `envs\qtUI` | 3.11.16 | ✅ | ❌ | ❌ | ✅ 6.22.2 |
| `envs\qtTest` | 3.14.4 | ✅ 6.11.0 | ✅ 4.13.0 | ✅ 2.4.6 | ❌ |
| WorkBuddy 托管 | 3.13.12 | ❌ | ❌ | ❌ | ❌ |

**没有一个是开箱即用的**。两条路：

- **A（本次采用）**：用 `qtTest`，只补装打包工具
  → `pip install pyinstaller`（约 5MB，纯构建期工具，不改动运行依赖）
  → 好处：**打包环境与平时运行环境完全一致**，行为最可预测
- **B**：用 `qtUI`，补装运行依赖
  → `pip install numpy opencv-python`（约 60MB）

### 2.2 安装命令

```bash
# 国内建议走镜像
D:\anaconda3\envs\qtTest\python.exe -m pip install pyinstaller -i https://pypi.tuna.tsinghua.edu.cn/simple

# 验证
D:\anaconda3\envs\qtTest\python.exe -m PyInstaller --version   # 6.22.2
```

> ⚠️ 注意：`PyInstaller.exe` 会被装到 `envs\qtTest\Scripts\`，该目录**不在 PATH 里**。
> 所以统一用 `python -m PyInstaller` 调用，避免"命令找不到"。

---

## 3. 三种打包方式，从简到繁

### 3.1 最简：一行命令

```bash
pyinstaller main.py --onefile --windowed --name ImageTool
```

能跑，但有三个问题：
1. **体积不可控**：会尽可能多收集，可能带上环境里用不到的库
2. **无法处理特殊情况**：DLL 搜索路径、要剔除的文件都插不进去
3. **不可复现**：参数一长串，下次容易漏

### 3.2 命令行常用参数速查

| 参数 | 作用 | 本项目用法 |
| :--- | :--- | :--- |
| `--onefile` / `-F` | 打成单个 exe | ✅ 采用 |
| `--onedir` / `-D` | 打成目录（默认） | 备选 |
| `--windowed` / `-w` | GUI 程序，不弹控制台 | ✅ 采用（`console=False`） |
| `--name` / `-n` | 产物名 | `ImageTool` |
| `--icon` / `-i` | 图标 | 本项目暂无 |
| `--add-data` | 附带资源文件 | 不需要（无外部资源） |
| `--hidden-import` | 强制收集模块 | 见 4 节 |
| `--exclude-module` | 排除模块 | 见 4 节 |
| `--paths` / `-p` | 额外的模块搜索路径 | 工程根目录 |
| `--clean` | 清理构建缓存 | ✅ 一键脚本里用了 |
| `--noconfirm` | 不询问覆盖 | ✅ 采用 |
| `--upx-dir` | UPX 压缩 | ❌ 主动关闭（见下） |

> **为什么关闭 UPX**：UPX 压缩过的 Qt DLL 曾多次被报告在卸载时
> 无法正确释放引用，反而加剧"临时目录删不掉"的问题（官方 issue #7106）。
> 而且压缩后极易被杀毒软件误报。本项目 `upx=False`。

### 3.3 用 .spec 文件（推荐做法）

命令行第一次执行后会自动生成 `xxx.spec`，**之后都应该改 spec 而不是拼命令行**。理由：

- **可插入逻辑**：本项目需要在 spec 里做"文件存在性判断""按名字过滤二进制"
- **可复现**：spec 进版本库，谁都能构建出同样的东西
- **可读**：分组 + 注释，比一长串参数清晰

```bash
# 生成初始 spec（不要 --onefile 等参数，之后在 spec 里改）
pyinstaller --name ImageTool main.py

# 之后构建始终用 spec
pyinstaller ImageTool.spec --noconfirm
```

---

## 4. 本工程 `ImageTool.spec` 逐段讲解

### 4.1 头部：路径与常量

```python
import sys
from pathlib import Path

PROJECT_DIR = Path(SPECPATH).resolve()   # SPECPATH 是 PyInstaller 注入的 spec 所在目录
APP_NAME = "ImageTool"
```

用 `SPECPATH` 而不是相对路径，保证从任何目录调用都能正确定位工程。

### 4.2 `EXCLUDES`：排除用不到的库

```python
EXCLUDES = ["tkinter", "matplotlib", "scipy", "pandas", "PIL",
            "PyQt6.QtWebEngineCore", "PyQt6.QtQml", ...]
```

**⚠️ 说实话，这份列表在本项目里大部分是"防御性"的，不是必需的。**

本次实测：PyInstaller 的 PyQt6 钩子（`hook-PyQt6.py`）本身**只收集实际被 import 的
Qt 模块**，最终整包只剔掉了 `Qt6Pdf.dll` 一个 Qt 二进制。也就是说，
网上很多教程让你加 `--collect-all PyQt6`（反而会把所有 Qt 模块全塞进去），
是**错误**的做法。

保留这份列表的价值在于：以后新增依赖时，防止某个库顺手把 matplotlib/scipy
这类巨物拖进来。真正需要它排查体积时，用第 6 节的方法量化。

### 4.3 `HIDDEN_IMPORTS`：显式声明本项目模块

```python
HIDDEN_IMPORTS = ["gui", "gui.main_window", "gui.canvas", ...,
                  "core", "core.image_processor", "core.history_manager",
                  "utils", "utils.io_utils"]
```

为什么需要：本项目多个文件用了这种写法

```python
try:
    from utils.io_utils import read_image      # 绝对导入
except ImportError:
    from ..utils.io_utils import read_image    # 相对导入
```

两种导入路径并存时，静态分析有可能漏掉某一侧。显式声明是**便宜的保险**。

### 4.4 `QT_DLL_DROP_PREFIXES` / `DROP_DLL_NAMES`：二进制过滤

```python
QT_DLL_DROP_PREFIXES = ("Qt6WebEngine", "Qt6Qml", "Qt6Quick", "Qt63D", ...)
DROP_DLL_NAMES = {"MSVCP140.dll", "VCRUNTIME140.dll", ...}
```

在 spec 中段执行过滤：

```python
_filtered_binaries = []
for dest_name, src_path, typecode in a.binaries:
    base = dest_name.replace("\\", "/").split("/")[-1]
    if base.startswith(QT_DLL_DROP_PREFIXES) or base in DROP_DLL_NAMES:
        continue                              # 丢弃
    _filtered_binaries.append((dest_name, src_path, typecode))
```

`DROP_DLL_NAMES` 就是第 5 节坑 2 的解法，**是本 spec 里最"有故事"的一段**。

### 4.5 `CONDA_RUNTIME_DLLS`：conda 环境专属修正

```python
CONDA_RUNTIME_DLLS = ["ffi.dll", "liblzma.dll", "zstd.dll",
                      "LIBBZ2.dll", "libmpdec-4.dll", "libexpat.dll"]

_conda_lib_bin = Path(sys.prefix) / "Library" / "bin"
extra_binaries = [(str(_conda_lib_bin / d), ".") for d in CONDA_RUNTIME_DLLS
                  if (_conda_lib_bin / d).is_file()]
```

这是第 5 节坑 1 的解法。带 `is_file()` 判断，所以在非 conda 的官方 Python 上
会自动跳过，spec 保持通用。

### 4.6 `Analysis(...)` 参数

| 参数 | 值 | 说明 |
| :--- | :--- | :--- |
| 第一个位置参数 | `[PROJECT_DIR / "main.py"]` | 入口脚本，支持多个（第一个为主） |
| `pathex` | 工程根目录 | 让 `gui`/`core`/`utils` 能被找到 |
| `binaries` | `extra_binaries` | 手动补充的 DLL（坑 1 用） |
| `datas` | 空 | 无外部资源文件 |
| `hiddenimports` | 见 4.3 | |
| `excludes` | 见 4.2 | |
| `optimize` | `1` | 去掉断言和文档字符串，略微减体积 |

### 4.7 `EXE(...)` 关键参数

| 参数 | 值 | 说明 |
| :--- | :--- | :--- |
| `console` | `False` | **GUI 程序必设**，否则黑窗口一直挂着 |
| `upx` | `False` | 见 3.2 说明 |
| `icon` | `None` | 需要时填 `"app.ico"` |
| `runtime_tmpdir` | `None` | 用系统 `%TEMP%`；也可指定固定目录 |
| `name` | `ImageTool` | 产物名 |

---

## 5. 本次真实踩到的两个坑

### 坑 1：conda 环境的 6 个 DLL 找不到

**现象**：构建日志里出现

```
WARNING: Library not found: could not resolve 'zstd.dll', dependency of '...\_zstd.pyd'.
WARNING: Library not found: could not resolve 'liblzma.dll', dependency of '...\_lzma.pyd'.
WARNING: Library not found: could not resolve 'LIBBZ2.dll', ...
WARNING: Library not found: could not resolve 'libmpdec-4.dll', ...
WARNING: Library not found: could not resolve 'libexpat.dll', ...
WARNING: Library not found: could not resolve 'ffi.dll', dependency of '...\_ctypes.pyd'.
```

**排查**：直接去目标位置确认文件到底存不存在

```bash
ls D:\anaconda3\envs\qtTest\Library\bin\ffi.dll
# → 存在
```

**根因**：conda 把 C 运行库统一放在 `<env>\Library\bin`，而这个目录
**不在 PyInstaller 的 DLL 搜索路径里**（它的搜索路径是 `DLLs\`、`Lib\site-packages\`、
`System32` 等）。所以 Python 自带的扩展模块找到了，但它们依赖的 DLL 没被收集。

**后果**：`_ctypes`/`_lzma`/`_bz2`/`_decimal`/`pyexpat` 在 exe 里加载失败。
好在这些模块的缺失大多是优雅降级（`decimal` 会退化成纯 Python 实现），
所以程序表面能跑，属于**埋雷**。

**解法**：见 4.5，把它们显式加进 `binaries`。修复后构建日志里
`Library not found` 警告**全部消失**。

### 坑 2：关闭程序时弹窗 `Failed to remove temporary directory`

**现象**：单文件 exe 关闭时弹出警告框

```
Failed to remove temporary directory: C:\Users\...\AppData\Local\Temp\_MEI000064842
```

用户点了"确定"程序才真正退出。

> ### ⚠️ 重要更正（事后补充，务必先读）
>
> 本人（AI）在打包过程中观察到过这个弹窗，但**从未在"干净环境 + 正常使用节奏"下复现过**。
> 事后工程作者在**正常使用（双击运行、点 X 关闭）中从未遇到该弹窗**。
>
> 回看当时的测试方式，存在明显污染因素：
> - 反复用 `taskkill /F` / `Stop-Process -Force` **强杀进程**
>   （官方文档明确说明：强杀必然残留 `_MEI` 目录）
> - 20~30 秒内反复"启动→关闭"，并同时开着多个实例
> - **探测被锁文件的时机是在程序已经卡住之后**，此时父进程仍在运行
>   → 所以 `MSVCP140.dll` 被锁**可能是"卡住"的结果而非原因，因果存疑**
>
> **结论**：请把本节当作**"一种可能原因的排查记录 + 可选的加固手段"**来读，
> 而不是"必然发生的故障"。排查方法（第 1~3 步）可以放心复用；
> 是否采用 `DROP_DLL_NAMES` 取决于你的实际场景和是否愿意承担运行库依赖。


**排查过程（这套方法值得复用）：**

**第 1 步 · 隔离变量 —— 是不是这台机器的问题？**

用同一个 Python 环境构建一个最小程序：

```python
# hi.py
print("hello")
```
```bash
python -m PyInstaller --onefile --noconsole --name hi_probe hi.py
./dist/hi_probe.exe
```

结果：**退出码 0，临时目录自动清理干净，无弹窗**。
→ 排除机器/环境问题，**问题出在本工程打包进去的某些文件上**。

**第 2 步 · 定位到具体文件 —— 逐个测试删除权限**

程序卡在弹窗上时，用 Python 遍历残留的 `_MEI` 目录，逐个 `os.remove()`：

```python
for name in os.listdir(mei_dir):
    try:
        os.remove(os.path.join(mei_dir, name)); ok.append(name)
    except OSError as e:
        locked.append((name, e.winerror))   # 记录 WinError
```

结果：**24 个残留文件里，只有 1 个真正被锁**

```
可删除: 23 个
被锁定: 1 个
   ('MSVCP140.dll', 'PermissionError', 5)     # 5 = 拒绝访问
```

> 💡 这里有个容易误判的点：残留的是 **16~24 个文件**，看起来"一大堆都被占用"。
> 实际上 PyInstaller 在**第一个删除失败处就中断了**，后面的文件根本没轮到。
> 所以**不要看残留数量，要逐个测**。

**第 3 步 · 理解机制**

官方 issue [#7106](https://github.com/pyinstaller/pyinstaller/issues/7106)、
[#8701](https://github.com/pyinstaller/pyinstaller/issues/8701) 里维护者的解释：

> 如果杀毒软件等第三方程序向进程**注入了 DLL**，而这些 DLL 依赖
> `VCRUNTIME140.dll`，那么我们就无法卸载打包进去的那份副本，
> 导致临时目录删除失败。

套到本项目：

```
单文件模式启动
   └─ 解压到 _MEIxxxxxx，并把该目录加入 DLL 搜索路径
         └─ 三方注入型 DLL（安全软件）加载 MSVCP140.dll
               └─ 绑定到了「我们打进 _MEI 的那个副本」而不是 System32 的
                     └─ 程序退出时该副本仍被引用 → 删不掉
                           └─ 目录非空 → 弹窗（GUI 程序没有控制台，只能弹窗）
```

**第 4 步 · 解法**

把这些 MSVC 运行库**从包里剔除**，让程序统一使用系统自带的
（`C:\Windows\System32\` 下，本机已确认 `MSVCP140.dll` / `VCRUNTIME140.dll` /
`MSVCP140_1.dll` / `CONCRT140.dll` / `ucrtbase.dll` 齐全）：

```python
DROP_DLL_NAMES = {"MSVCP140.dll", "MSVCP140_1.dll", "MSVCP140_2.dll",
                  "VCRUNTIME140.dll", "VCRUNTIME140_1.dll", "CONCRT140.dll", ...}
```

**验证结果**：弹窗消失，退出后无残留进程、无残留 `_MEI` 目录。

**第 5 步 · 代价与替代方案（重要）**

这个改动引入了新依赖：**目标机器需要 VC++ 2015-2022 x64 运行库**。
Win10/Win11 上装了 Chrome/Office 等大型软件基本都有，但不是 100% 保证。

三个替代方案，按需选择：

| 方案 | 做法 | 适合 |
| :--- | :--- | :--- |
| A. 剔除运行库 | 剔除 MSVC 运行库，文档说明前置要求 | 机器可控；**本项目当前采用** |
| B. 恢复打包 | spec 里改 `DROP_DLL_NAMES = ()` | 目标机器不可控，想零外部依赖（**最保险的默认值**） |
| C. 改用单目录 | spec 换成 `EXE + COLLECT` | 想同时免依赖 + 无弹窗，只是产物变文件夹 |

> C 方案的原理：单目录模式**不解压到临时目录**，根本不存在"删不掉"的问题，
> 因此 MSVC 运行库可以放心打包，零外部依赖。**如果不执着于"一个 exe"，这是最稳的。**

---

## 6. 83 MB 都花在哪了（实测构成）

用 `pyi-archive_viewer` 或 PyInstaller 的 `CArchiveReader` 读出归档明细：

| 类别 | 文件数 | 压缩后 | 占比 |
| :--- | ---: | ---: | ---: |
| **opencv (cv2)** | 14 | 36.6 MB | **44.7%** |
| **PyQt6** | 122 | 24.5 MB | **29.9%** |
| 根目录 运行库/扩展 | 69 | 7.5 MB | 9.1% |
| numpy.libs (OpenBLAS) | 2 | 6.3 MB | 7.7% |
| PYZ（Python 字节码） | 1 | 4.3 MB | 5.3% |
| numpy | 13 | 2.1 MB | 2.6% |
| 其他 | 38 | 0.6 MB | 0.7% |
| **合计** | **259** | **81.9 MB** | 100% |

**单个最大的 12 个文件：**

| 大小 | 文件 | 说明 |
| ---: | :--- | :--- |
| 25.33 MB | `cv2/cv2.pyd` | OpenCV 主体，动不了 |
| 11.27 MB | `cv2/opencv_videoio_ffmpeg4130_64.dll` | **视频 I/O，本项目用不到** |
| 7.31 MB | `PyQt6/Qt6/bin/opengl32sw.dll` | Qt 软件 OpenGL 回退 |
| 6.13 MB | `numpy.libs/libscipy_openblas64_...dll` | numpy 线性代数后端 |
| 4.32 MB | `PYZ.pyz` | 全部 Python 字节码 |
| 4.02 MB | `PyQt6/Qt6/bin/Qt6Gui.dll` | 必需 |
| 3.48 MB | `PyQt6/Qt6/bin/Qt6Core.dll` | 必需 |
| 2.79 MB | `PyQt6/Qt6/bin/Qt6Widgets.dll` | 必需 |
| 2.58 MB | `python314.dll` | 解释器 |
| 2.08 MB | `libcrypto-3-x64.dll` | 加密库（被间接引入） |
| 1.20 MB | `PyQt6/QtWidgets.pyd` | 必需 |
| 1.16 MB | `numpy/_core/_multiarray_umath...pyd` | 必需 |

**可优化点（约 -19 MB，约 -23%）：**

1. **`opencv_videoio_ffmpeg4130_64.dll`（-11.3 MB）** —— 本项目是图像工具，
   不用 `cv2.VideoCapture`/`VideoWriter`。把它加进 `DROP_DLL_NAMES` 即可。
   ⚠️ 一旦以后要用视频功能就必须加回来。
2. **`opengl32sw.dll`（-7.3 MB）** —— Qt 的软件 OpenGL 回退，只在目标机
   没有可用显卡驱动时才会被用到。删掉风险自担（虚拟机/远程桌面可能起不来）。
   要删就加进 `DROP_DLL_NAMES`。

**不建议动的**：`cv2.pyd`、`Qt6Core/Gui/Widgets.dll`、`python3xx.dll`、numpy 核心——
这些是程序跑起来的最低要求。

---

## 7. 打包后必做的验证清单

打包**不等于**验证通过。以下是本次实际执行过的检查项：

| # | 检查项 | 方法 | 为什么要这么做 |
| :--: | :--- | :--- | :--- |
| 1 | 构建无警告 | 看日志有无 `WARNING: Library not found` | 隐藏的缺失 DLL 就是"埋雷" |
| 2 | 本机能启动 | 双击运行，看主窗口是否出现 | 会暴露 Qt 插件缺失等问题 |
| 3 | **换个目录能跑** | 把 exe **单独拷贝**到无关目录再运行 | **这是"打包"的核心意义**：证明自包含 |
| 4 | **换个工作目录能跑** | 从 `C:\` 作为当前目录启动它 | 有些程序隐式依赖 cwd |
| 5 | 命令行参数生效 | 传图片路径，看窗口标题是否变化 | 本工程支持 `main.py 图片路径` |
| 6 | 中文路径读写 | 用含中文的目录和文件名测试 | 本工程 `io_utils.py` 已用 `np.fromfile`+`imdecode` 规避 |
| 7 | 退出干净 | 关闭后确认进程退出、临时目录被清理 | 就是第 5 节坑 2 的验证 |

**排查小技巧（本次用到的）：**

- **看不到错误怎么办**：GUI 程序（`console=False`）没有控制台，出错时可能静默退出。
  临时改成 `console=True` 构建一版调试，是最快的办法。
- **程序"没反应"其实是弹了对话框**：用 `EnumWindows` 枚举顶层窗口标题，
  可以确认到底有没有隐藏的模态对话框挡在后面。
- **想知道弹窗内容**：截图后按窗口矩形裁剪，再放大看。

---

## 8. 分发时的注意事项

| 事项 | 说明 |
| :--- | :--- |
| **VC++ 运行库** | 本 spec 剔除了 MSVC 运行库，目标机需有 VC++ 2015-2022 x64（见 5 节方案 A/B/C 取舍） |
| **首次启动慢** | 实测约 6~7 秒（解压 83MB）。要消除就得用单目录模式 |
| **杀毒误报** | PyInstaller 产物是常见误报对象；不要用 UPX，必要时做代码签名 |
| **别用管理员运行** | 官方明确建议：单文件 exe 有临时目录被篡改的理论风险，单目录模式更安全 |
| **临时目录残留** | 被任务管理器强杀时 `_MEIxxxxxx` 会残留（无害，可手动清理 `%TEMP%`） |
| **32/64 位** | 用什么 Python 打包就是什么位数，本机是 64 位 |
| **免装 Python** | 目标机无需 Python 环境，但**必须是 Windows**；跨平台得在对应系统上重新打包 |

---

## 9. 常见报错速查

| 症状 | 原因 | 解法 |
| :--- | :--- | :--- |
| 双击闪退，无任何提示 | 缺 DLL / 启动异常被吞 | 临时用 `console=True` 重构建看报错 |
| 提示 `Failed to execute script 'main'` | 运行时抛了未捕获异常 | 同上，看 traceback |
| `ModuleNotFoundError` | 模块没被收集 | 加进 `hiddenimports` |
| `This application failed to start because no Qt platform plugin could be initialized` | Qt 插件没收集 | PyInstaller 的 PyQt6 钩子通常已处理；检查是否手动破坏了 `PyQt6/Qt6/plugins` |
| `Library not found: could not resolve 'xxx.dll'` | DLL 不在搜索路径（conda 常见） | 见第 5 节坑 1 |
| 关闭时弹 `Failed to remove temporary directory` | 临时目录文件被占用 | 见第 5 节坑 2 |
| 体积异常巨大（300MB+） | 误用 `--collect-all`，或环境里有巨型库被间接引入 | 用第 6 节方法量化，加 `excludes` |
| 找不到资源文件 | 用 `__file__` 拼路径 | 改用 `sys._MEIPASS` |

---

## 10. 附录

### 10.1 常用命令速查

```bash
# 环境检查
D:\anaconda3\envs\qtTest\python.exe -V
D:\anaconda3\envs\qtTest\python.exe -m PyInstaller --version
D:\anaconda3\envs\qtTest\python.exe -m pip list | findstr /I "pyqt6 opencv numpy pyinstaller"

# 构建（spec 方式，推荐）
D:\anaconda3\envs\qtTest\python.exe -m PyInstaller ImageTool.spec --noconfirm

# 构建（清理缓存后重建）
build_exe.bat

# 查看 exe 内部归档明细（体积分析）
D:\anaconda3\envs\qtTest\python.exe -m PyInstaller.utils.cliutils.archive_viewer -l dist\ImageTool.exe
```

### 10.2 本工程新增/修改的文件

| 文件 | 作用 |
| :--- | :--- |
| `ImageTool.spec` | 打包配置，核心产物 |
| `build_exe.bat` | 一键构建脚本（清理 + 构建） |
| `PACKAGING.md` | 本文档 |

### 10.3 参考

- PyInstaller 官方文档：<https://pyinstaller.org/en/stable/>
- 常见坑与陷阱：<https://pyinstaller.org/en/stable/common-issues-and-pitfalls.html>
- 临时目录清理问题：issue [#7106](https://github.com/pyinstaller/pyinstaller/issues/7106)、[#8701](https://github.com/pyinstaller/pyinstaller/issues/8701)
