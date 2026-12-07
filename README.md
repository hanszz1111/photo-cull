# photo-cull · AI 智能筛图

本地照片筛选工具，支持批量分析、连拍与相似照片复核、手动分级、断点续跑和 RAW XMP 评分导出。

## 从源码安装

先安装 64 位 Python 3.12。可以安装 Git 后克隆仓库，也可以从 GitHub 的「Code → Download ZIP」下载并解压。以下命令都从项目根目录运行。首次安装需要联网下载依赖和模型，照片分析在本机运行。

```bash
git clone https://github.com/hanszz1111/photo-cull.git
cd photo-cull
```

### macOS

使用 Homebrew 安装 Python 时，运行 `brew install python@3.12 python-tk@3.12`。使用 python.org 安装包时可使用自带的 Tk。

```bash
bash setup_mac.sh
bash run.sh
```

`setup_mac.sh` 创建 `venv`，安装依赖并校验 MediaPipe 和 YuNet 模型。仅需浏览器时，运行 `./venv/bin/python app.py`，再打开 [本地筛图界面](http://127.0.0.1:8765)。

### Windows

在 PowerShell 中运行以下命令。安装使用 CPU 版 ONNX Runtime，普通电脑也可以运行。

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe download_runtime_model.py
.\venv\Scripts\python.exe install_portrait_model.py
.\venv\Scripts\python.exe app.py
```

打开 [本地筛图界面](http://127.0.0.1:8765)。如需桌面窗口，双击 `启动筛图.bat`，或用同一虚拟环境运行 `desktop_app.py`。使用单一入口启动即可。

### 更新已经安装的版本

通过 Git 安装的用户在项目根目录运行 `git pull --ff-only`。macOS 重新运行 `bash setup_mac.sh`，Windows 重新运行上方依赖与模型安装命令。使用 ZIP 的用户可解压新版，在新目录按对应平台步骤安装。升级后重新分析旧照片，才会生成新的人像判定。

## 人像模式

在「分析设置 → 拍摄类型」选择「人像」。整图未找到脸时，YuNet 会找候选小脸并裁切给 MediaPipe 复查。眼睛开合用双眼开合系数和眼睑几何共同判断，眼部对焦使用解码图像上的局部像素。证据不一致的照片默认保留，可在「眼睛开合待复核」集中查看。

| 权重 | 保存位置 | 用途 |
|---|---|---|
| MediaPipe Face Landmarker | 项目根目录 `face_landmarker.task` | 人脸关键点和眼睛开合系数 |
| OpenCV YuNet | `~/.photo-cull/models/face_detection_yunet_2023mar.onnx` | 小脸候选框和漏检复查 |

## 飞鸟与野生动物

如需这两种模式，用上面的虚拟环境运行 `install_wildlife_models.py`，或加 `--bird-only` 只安装鸟类权重。再从「分析设置 → 拍摄类型」选择「飞鸟 / 鸟类」或「野生动物」。两种模式按眼部对焦筛选和排序，证据不足的照片默认保留供人工复核。

## 模型与训练资料

- `face_landmarker.task` 是分析依赖，脚本从 [Google MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) 下载并校验文件。
- 美学、动物检测和眼部分类可按需添加。将有权使用的 `aesthetic_model.onnx`、`yolov8n.onnx` 放在根目录，将 `eye_state_mobilenet.onnx` 放入 `models/`。缺少这些可选权重时，应用使用已有的规则或检测回退。自备 AVA 标注和照片后，可用 `train_aesthetic.py` 训练美学模型。
- 公开仓库包含源码、测试、安装和打包脚本。模型二进制、训练数据、历史筛图记录和旧构建包在本地保存。第三方资料应依照其发布者的条款获取和使用。

使用说明见 [README_MAC.md](README_MAC.md)，迭代记录见 [UPGRADE_RESEARCH.md](UPGRADE_RESEARCH.md)。

## 测试

用同一个虚拟环境执行 `python -m unittest discover -s tests -v`。
