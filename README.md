# photo-cull · AI 智能筛图

本地照片筛选工具，支持批量分析、连拍与相似照片复核、手动分级、断点续跑和 RAW XMP 评分导出。

## 快速开始

推荐 Python 3.12。从项目根目录下载 MediaPipe 人脸模型，再安装依赖。

```bash
python3 download_runtime_model.py
bash setup_mac.sh
bash run.sh
```

在 Windows 上，运行 `py -3.12 download_runtime_model.py`、`py -3.12 -m pip install -r requirements.txt`，再运行 `py -3.12 app.py` 并访问 [本地筛图界面](http://127.0.0.1:8765)。如需桌面窗口，可改为运行 `py -3.12 desktop_app.py`。

## 飞鸟与野生动物

安装依赖后，可运行 `python install_wildlife_models.py` 下载专项模型，或加 `--bird-only` 只安装鸟类权重。再从「分析设置 → 拍摄类型」选择「飞鸟 / 鸟类」或「野生动物」。两种模式按眼部对焦筛选和排序，证据不足的照片默认保留供人工复核。

## 模型与训练资料

- `face_landmarker.task` 是分析依赖，脚本从 [Google MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) 下载并校验文件。
- 美学、动物检测和眼部分类可按需添加。将有权使用的 `aesthetic_model.onnx`、`yolov8n.onnx` 放在根目录，将 `eye_state_mobilenet.onnx` 放入 `models/`。缺少这些可选权重时，应用使用已有的规则或检测回退。自备 AVA 标注和照片后，可用 `train_aesthetic.py` 训练美学模型。
- 公开仓库包含源码、测试、安装和打包脚本。模型二进制、训练数据、历史筛图记录和旧构建包在本地保存。第三方资料应依照其发布者的条款获取和使用。

使用说明见 [README_MAC.md](README_MAC.md)，迭代记录见 [UPGRADE_RESEARCH.md](UPGRADE_RESEARCH.md)。

## 测试

```bash
python3 -m unittest discover -s tests -v
```
