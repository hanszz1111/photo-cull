# Photo Cull 项目架构

安装和操作见 [README](../../README.md)。这里说明源码入口、一次分析的执行顺序，以及改动时应回归的行为。

## 模块职责

运行源码位于 `photo_cull/`，离线工具位于 `tools/`。下表中的简短模块名可在对应目录查找。

| 模块 | 职责 |
|---|---|
| `desktop_app.py`、`run.sh`、`启动筛图.bat` | 启动桌面窗口和本地 Flask 服务，桌面入口也支持 `--browser` |
| `photo_cull/web/templates/index.html`、`photo_cull/web/static/js/app.js`、`photo_cull/web/static/css/style.css` | 导入、分析进度、网格、复核、手动决定和导出交互 |
| `photo_cull/app.py` | HTTP 路由、路径和来源校验、任务编排、进度、分析缓存与项目接口 |
| `photo_formats.py` | 支持的扩展名、RAW 类型，以及同目录同名 RAW 和 JPEG 的导入去重 |
| `analyzer.py`、`subject_focus.py`、`wildlife_focus.py` | 解码分析图像、测量技术与美学指标、判断主体对焦和眼睛状态、应用评级规则 |
| `photo_models.py` | 可选 ONNX 模型和共用推理会话 |
| `photo_thresholds.py`、`thresholds.json` | 读取评级、内容权重、主体对焦与连拍阈值，生成配置指纹 |
| `photo_metrics.py` | 合并逐张耗时，计算 P50/P95 并追加到本地日志 |
| `photo_preferences.py` | 保存明确的人工选择，按拍摄类型学习技术条件相近的连拍偏好，并向复核界面提供独立建议 |
| `preference_benchmark.py` | 离线生成匿名盲标材料、回放三种排序策略、分配真人试用顺序并统计结果 |
| `photo_grouping.py` | 按拍摄时间、文件名与感知哈希分组，并按现有规则推荐组内最佳帧 |
| `photo_previews.py` | 缩略图和原尺寸预览解码、局部对焦 JPEG、进程内预览缓存 |
| `photo_workflow.py` | 有界任务提交、断点快照、项目内人工选择校验、照片和 XMP 导出 |
| `photo_cloud_review.py` | 为手动发起的云端复核组装评分摘要、发送请求、解析响应 |
| `benchmark.py`、`calibrate.py`、`train_aesthetic.py` | 固定样片回放与对照、分析已保存的人工决定、独立训练美学模型 |
| `packaging/app.spec` | 共用 PyInstaller 配置，根目录的两个 spec 入口复用此配置 |

## 从导入到导出

1. 从文件夹或文件列表导入。文件类型和同名 RAW/JPEG 的保留规则由 `photo_formats.py` 提供。
2. `app.py` 创建任务恢复点，按模式设置分析参数，再通过 `photo_cull/photo_workflow.py` 提交照片。相同路径、修改时间、大小及分析版本可以复用底层测量。每张照片按本次设置分类。
3. 完整批次依次按输入顺序整理结果、记录批内百分位、计算连拍和相似组，再生成最终分类。该顺序由 `app._run_analysis` 统一控制，固定清单回放也使用同一套算法。
4. 浏览器读取 JSON 结果。缩略图和对焦裁切经独立的预览接口生成，复核时可调整主要人物、组内首选和保留决定，并随项目保存。
5. 导出接口先预检，再按确认后的动作复制或移动照片，或在 RAW 旁生成 XMP。照片和 XMP 导出使用原有同名保护。

## 数据与缓存

| 数据 | 位置及用途 |
|---|---|
| 已保存的筛图项目 | 项目数据目录中的 JSON，记录分析结果和人工调整 |
| 最近一次任务恢复点 | 项目数据目录的 `jobs/latest.json` |
| 底层分析测量 | 项目数据目录的 `analysis_cache.sqlite3`，与文件状态、模式和模型版本对应 |
| 逐照片运行耗时 | 项目数据目录的 `metrics.jsonl`，以批次和照片序号记录，不含照片路径 |
| 本地选片偏好 | 项目数据目录的 `review_preferences.sqlite3`，保存照片和组的摘要标识、选择与特征差，不保存图像 |
| 缩略图、裁切和 RAW 复核帧 | 应用进程内的有界缓存，进程关闭后释放 |
| 模型权重 | 标配 MediaPipe 模型和可选评分权重见 [README](../../README.md#模型与训练资料)。YuNet 与野生动物权重存于 `~/.photo-cull/models/` |

项目数据目录在源码运行时默认为 `projects/`，打包运行时默认为 `~/.photo-cull/projects/`，可通过 `AI_CULL_PROJECT_DIR` 指定。预览解码和分析解码分别服务于展示和测量，两条路径各有自己的分辨率、缓存及回归范围。

## 如何验证结构改动

- 运行 [README 中的单元测试和冒烟测试](../../README.md#测试)，覆盖归组、取消与续跑、分析缓存、缩略图缓存校验、导出和 RAW XMP。
- 用同一份样片清单分别运行两版 `benchmark.py run`，对照等级、动作、对焦证据、连拍组、组内排名和冷热缓存结果。运行记录会保存源码、模型和输入清单的指纹。
- 涉及预览时，用相同的 JPEG、RAW 和局部坐标检查响应、像素尺寸、缓存重验和损坏文件处理。涉及打包时，通过实际产物检查资源加载、启动和首页。
