# photo-cull · AI 智能筛图

本地照片筛选工具，支持批量分析、连拍与相似照片复核、手动分级、断点续跑和 RAW XMP 评分导出。

## 从源码安装

先安装 64 位 Python 3.12。可以安装 Git 后克隆仓库，也可以从 GitHub 的「Code → Download ZIP」下载并解压。安装命令从项目根目录运行，首次安装需要联网下载依赖和模型。批量分析在本机运行；可单独配置[云端复核](README_MAC.md#如何设置云端复核)。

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

Apple Silicon 上已有 Python 3.12 虚拟环境时，可用 `./venv/bin/python -m pip install -r requirements-macos-arm64.lock` 重现已验证的运行依赖。Windows 和其他环境使用 `requirements.txt`。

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

源码安装通过后可运行 `build.bat` 打包。输出位于 `dist\AI-PhotoCull.exe`。如需用浏览器检查打包产物，从终端运行 `.\dist\AI-PhotoCull.exe --browser --port 8891`，再打开 [独立测试端口](http://127.0.0.1:8891)。

打包会包含基础人脸模型，以及项目内已有的受支持可选模型。分发前确认拥有随包分发可选模型的权限。顶栏的「模型状态」列出模型是否已安装、已加载或不可用。

### 更新已经安装的版本

通过 Git 安装的用户在项目根目录运行 `git pull --ff-only`。macOS 重新运行 `bash setup_mac.sh`，Windows 重新运行上方依赖与模型安装命令。使用 ZIP 的用户可解压新版，在新目录按对应平台步骤安装。升级后重新分析旧照片，才会生成新的人像判定。

## 人像模式

在「分析设置 → 拍摄类型」选择「人像」。整图漏脸，或检测到尚未匹配人脸的其他人物时，YuNet 会找候选小脸并裁切给 MediaPipe 复查。眼睛开合用双眼开合系数和眼睑几何共同判断，眼部对焦使用解码图像上的局部像素。多位面积相近的主要人物开合不一致时，照片默认保留，可在「眼睛开合待复核」集中查看。旧项目重新分析后可获得新的人脸框。

| 权重 | 保存位置 | 用途 |
|---|---|---|
| MediaPipe Face Landmarker | 项目根目录 `face_landmarker.task` | 人脸关键点和眼睛开合系数 |
| OpenCV YuNet | `~/.photo-cull/models/face_detection_yunet_2023mar.onnx` | 小脸候选框和漏检复查 |

## 飞鸟与野生动物

如需这两种模式，用上面的虚拟环境运行 `install_wildlife_models.py`，或加 `--bird-only` 只安装鸟类权重。再从「分析设置 → 拍摄类型」选择「飞鸟 / 鸟类」或「野生动物」。两种模式按眼部对焦筛选和排序，证据不足的照片默认保留供人工复核。

至少有 6 个逻辑 CPU 的 Apple Silicon 默认给鸟类和野生动物专用模型分配 2 个 CPU 推理线程，其他环境默认 1 个。需要复测或降低 CPU 占用时，可在启动前设置 `AI_CULL_WILDLIFE_THREADS=1`。离线回放用 `benchmark.py run --wildlife-threads` 对照配置。首次用新线程配置分析会生成对应缓存。

## 模型与训练资料

- `face_landmarker.task` 是分析依赖，脚本从 [Google MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) 下载并校验文件。
- 美学、动物检测和眼部分类可按需添加。将有权使用的 `aesthetic_model.onnx`、`yolov8n.onnx` 放在根目录，将 `eye_state_mobilenet.onnx` 放入 `models/`。缺少这些可选权重时，应用使用已有的规则或检测回退。自备 AVA 标注和照片后，可用 `train_aesthetic.py` 训练美学模型。
- 公开仓库包含源码、测试、安装和打包脚本。模型二进制、训练数据、历史筛图记录和旧构建包在本地保存。第三方资料应依照其发布者的条款获取和使用。

## 复核与导出

HEIC、HEIF 和 AVIF 支持分析及预览，浏览器预览使用 JPEG。原文件仍用于复制或移动。预览里的「评分说明」可查看六项分数、扣分原因和可用的主体对焦细节。

曝光可疑的 RAW 默认保留，可在「曝光待复核」集中查看，并从「评分说明」查看传感器抽样。满足 EXIF 与相似度条件的疑似包围帧成组保留。具体口径见 [RAW 曝光宽容度与筛片方案](RAW_EXPOSURE_RECOVERY_PLAN.md)。

全屏预览可打开「局部复核」，比较人眼、鸟眼或头部细节。连拍中可将当前照片标为「组内首选」，用 `U` 撤销，保存项目后可以恢复。首选影响复核顺序，保留或废弃请用对应按钮确认。

导出页会先列出预计处理数量、同名冲突和失败原因。确认后写入可处理的文件，并显示实际结果。整理照片和导出 XMP 时会跳过已有目标文件。同名 RAW 共用旁车名时，RAW 评分也会跳过。

源码运行把任务恢复点、已保存项目和分析缓存写入项目目录的 `projects/`。打包程序默认使用 `~/.photo-cull/projects/`。如需指定其他目录，在启动前设置 `AI_CULL_PROJECT_DIR`。

每次分析的阶段耗时写入同一目录的 `metrics.jsonl`，只记录批次标识、模式、照片序号、缓存命中和耗时。复核页显示最近一次分析的 P50 和 P95。

## 阈值与校准

默认阈值见 [thresholds.json](thresholds.json)。要做校准，可以复制一份 JSON，保持字段结构，启动前令 `AI_CULL_THRESHOLDS` 指向副本。重启后生效，分析缓存按配置版本和内容指纹区分。按场次隔离校准集和测试集，再用 `benchmark.py run --aesthetic-mode legacy|disabled|shadow` 生成离线结果，每次运行选择一种模式。

## 学习我的选片习惯

工作台的「分析设置」默认启用「学习我的选片习惯」。复核中主动选的保留、废弃、手动评级和组内首选会立即记录。浏览和程序批量标记不计入，撤销与恢复 AI 建议会同步修正记录。旧项目可以继续复核，学习从启用后的明确操作开始。

每种拍摄类型分别学习。双帧连拍的首选可作为偏好样本。更多帧的连拍需要可比的明确保留和废弃配对，闭眼、模糊等缺陷标记只记录人工决定。同一组只计一次。积累至少 5 个可学习的组后，证据充分的同类型连拍会在组内面板标「偏好推荐」，人工首选优先。推荐只影响复核顺序和默认对比帧，技术等级、自动筛选和导出规则照常运行。

在「局部复核」打开同组双图后，可以直接选择「当前更好」「对比图更好」「相当」或「跳过」。明确比较优先用于学习，按 `U` 可以撤销。实现和盲测方案见[个性化复核设计](PREFERENCE_LEARNING_DESIGN.md)。

学习记录保存在项目数据目录下的 `review_preferences.sqlite3`。关闭开关会暂停记录和推荐，打开后继续学习。可以在同一位置清空学习记录，已保存项目的人工标记仍可正常读取。旧版本的分析快照需重新分析，才可用于当前版本的偏好学习。设计取舍和验证计划见[个性化选片可行性分析](PREFERENCE_LEARNING_FEASIBILITY.md)。

换电脑时，可用源码自带的 `preference_transfer.py` 导出偏好标签，预览冲突后再导入。同一原片换过路径或文件名仍可匹配。操作命令和版本要求见[迁移选片偏好](PREFERENCE_LEARNING_DESIGN.md#迁移选片偏好)。

## 文档入口

| 需要了解 | 文档 |
|---|---|
| macOS 安装、日常筛图和常见问题 | [macOS 使用说明](README_MAC.md) |
| 模块职责、分析顺序、数据和缓存位置 | [项目架构](ARCHITECTURE.md) |
| 已完成的改动、实测结果与复跑命令 | [开发记录](DEVELOPMENT_LOG.md) |
| 评分口径调整、兼容性与固定集对比 | [评分链路评审落实记录](SCORING_REVIEW_IMPLEMENTATION.md) |
| 分阶段验收与待实施工作 | [后续发展路线图](ROADMAP.md) |
| 美学评分与连拍偏好的研究和实验设计 | [美学模型设计](AESTHETIC_MODEL_DESIGN.md)、[美学模型执行策略](AESTHETIC_EXECUTION_PLAN.md) |
| 两轮复检处置、源码状态和复现命令 | [发布验证记录](RELEASE_VERIFICATION.md) |
| 个性化对标、错例回放与验收指标 | [个性化选片可行性分析](PREFERENCE_LEARNING_FEASIBILITY.md) |
| 生成匿名盲标包、回放三种策略和统计复核时长 | [个性化复核设计与运行命令](PREFERENCE_LEARNING_DESIGN.md#如何运行本地盲测) |
| 人像、鸟类和选片工具的历史对照 | [同类项目对标与升级记录](UPGRADE_RESEARCH.md) |

## 测试

固定样片清单、对照报告和局部复核的复跑方式见[开发记录](DEVELOPMENT_LOG.md)。

用同一个虚拟环境运行以下命令。冒烟脚本使用临时目录，可以加 `--raw` 测试本地 RAW，脚本会先复制样片。

```bash
python -m unittest discover -s tests -v
python smoke_test.py
python smoke_test.py --raw "/path/to/sample.nef"
python smoke_test.py --raw "/path/to/sample.nef" --raw "/path/to/sample.dng"
```
