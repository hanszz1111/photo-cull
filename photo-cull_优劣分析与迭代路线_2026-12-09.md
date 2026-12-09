# photo-cull 代码审读：优劣分析与迭代路线

| 项 | 内容 |
|---|---|
| 审读对象 | `https://github.com/hanszz1111/photo-cull`，分支 `main` |
| 快照时间 | 仓库最后推送 2026-12-08 08:06 UTC；本地落盘 2026-12-09 |
| 规模 | 33 个文件；核心代码 `analyzer.py` 2603 行、`app.py` 1210 行、`app.js` 2486 行、`index.html` 314 行、`style.css` 544 行（合计约 7157 行） |
| 测试 | 4 个文件、31 个用例 |
| 审读方式 | 静态通读 + 交叉核对文档与实现，**未执行构建、未跑真实照片**。文中凡结论依赖运行结果者，均标注「待实测」 |
| 结论强度 | 代码级缺陷可直接定位到行；精度类结论一律引用仓库自述，不替它下判断 |

---

## 0. 一页速览

**它是什么**：一个纯本地、单机运行的照片初筛工具。Flask 做后端（`127.0.0.1:8765`），浏览器或 pywebview 做界面，OpenCV + ONNX Runtime 在本机推理，输出 A/B/C/D 分级、精选/废片分目录、以及 RAW 的 XMP 星标旁车。

**五个真优点**

1. 判定逻辑是**硬门槛优先的级联**，而不是裸分数线——宁可转入复核也不误删。
2. 焦度测量**下沉到主体局部**（主脸眼区 / 动物主体 / 鸟眼），绕开了"全图 Laplacian 被背景拉高"这个老坑。
3. 全链路有**可恢复性**：SQLite 结果缓存按「文件签名 + 模型指纹」失效，任务快照原子写，取消不丢已完成的帧。
4. **可选模型全降级**：任何权重缺失都不崩，只是能力退化并标注"待复核"。
5. 文档**自我设限**做得罕见地克制——明确写"这是组件对照、不是召回率评测""主动修改样本有选择偏差"。

**五个真问题**

| 级别 | 问题 | 后果 |
|---|---|---|
| P0 | 两份 `.spec` 都 `excludes` 了 `sqlite3`，而 `app.py` 第 2 行就 import 它 | 按仓库 spec 打包出的 exe **启动即崩**（待实测） |
| P0 | `build.bat` 压缩 `dist\dist\AI-PhotoCull.exe` | onefile 实际产物是 `dist\AI-PhotoCull.exe`，多一层，压缩必然失败 |
| P1 | 模型文件（`*.task`、`*.onnx`、`models/`）**未列入 spec 的 `datas`** | 分发包功能残缺：人像模式直接失效 |
| P1 | `tilt_penalty` 在 `analyzer.py:2508` 被读取，但 `_compute_ai_score` 的返回字典里没有这个键 | "画面倾斜"这条原因永远不出现，死代码 |
| P1 | `SUPPORTED_EXTS` 声明支持 `.heic/.heif`，但 `requirements.txt` 没有 `pillow-heif`，`_imread` 只走 `cv2.imdecode` | HEIC 被列出、能被选中、然后全部记为"无法解码照片" |

**建议路线**：先花半天把打包链路修到"能确实生成分发包"（阶段 0），再做阈值外置与观望（阶段 1），然后才是精度——精度必须靠自己的盲标集，不能靠调参数。

---

## 1. 技术画像

| 维度 | 现状 |
|---|---|
| 运行时 | Python 3.12（README 明确要求），Windows / macOS 双平台 |
| Web 框架 | Flask，全同步，24 条路由，单进程 + 线程池 |
| 界面 | 原生 HTML/CSS/JS，无构建链；4 个视图（工作台 / 分析中 / 复核 / 导出） |
| 桌面壳 | pywebview，1400×900，先起 Flask 再开窗 |
| 图像 | OpenCV（含 contrib：saliency）、rawpy（RAW）、Pillow、exifread |
| 推理 | ONNX Runtime，CPU 优先，可选 CUDA；MediaPipe Tasks 走独立运行时 |
| 状态 | SQLite（分析缓存）+ JSON（项目存档、任务恢复点）+ 全局内存变量 |
| 打包 | PyInstaller，两份 spec，onefile |

**数据流**

```
选目录/拖拽 → /api/scan → 去重(RAW+JPG 配对)
   → /api/analyze → 线程池(默认 4) → _analyze_cached
        → analyzer.analyze()  [解码 → 检测 → 六维打分]
        → analyzer.classify() [焦点判决 → 级联分级]
   → batch_adjust_grades()   [批内百分位，只升不降]
   → detect_burst_groups()   [时间/pHash 归组 + 组内排序]
   → classify_categories_batch() [非最佳 → duplicates]
   → /api/execute → 精选/废片 或 A/B/C/D 目录
                → /api/execute?mode=xmp → RAW 旁车
```

**规模分布**（说明复杂度集中在哪里）

| 文件 | 行数 | 占比 | 说明 |
|---|---:|---:|---|
| `analyzer.py` | 2603 | 36% | 6 个模型封装类 + 全部规则 + 分级，**是唯一的复杂度中心** |
| `app.js` | 2486 | 35% | 纯全局函数，无模块化，缩略图队列/预览缩放/连拍面板都在里面 |
| `app.py` | 1210 | 17% | 路由 + 任务 + 缓存 + 导出 |
| `subject_focus.py` + `wildlife_focus.py` | 359 | 5% | 焦度与眼位，可读性最好 |
| `workflow.py` | 99 | 1.4% | 原子写与 XMP，工程味最正 |
| 其余脚本 | ~800 | 11% | 安装、训练、校准、打包 |

---

## 2. 优势分析

### 2.1 判定策略：保守优先，这个取向是对的

`_compute_category()`（`analyzer.py:2332`）不是按分数一刀切，而是十级优先级链：

```
blurred > closed_eyes > severe_overexposed > severe_underexposed
> overexposed > underexposed > empty > poor > selected
```

**为什么有价值**：摄影筛图的最大成本是「误删了好片」，而不是「多看了几张」。这条链保证任何硬缺陷一成立就直接 D，不再让高分把它捞回来；而"证据看不清"（`focus_review`、`closed_eyes_review`）一律给 C + `action=keep`，落地成"保留但请你看一眼"。

更细的一层：`_classify_result()`（`analyzer.py:2462`）对群像/活动现场的闭眼刻意软化为 C，注释写得很直白——"小脸、侧脸影响大"。这是用召回换精度，方向正确。

### 2.2 焦度测量：把"主体"这件事真的做进去了

`subject_focus.py:6` 的 `_measure()` 只做一件事，但做法讲究：

- 同一块 patch 上做**双尺度 Sobel**（σ=0.75 细 / σ=2.2 粗），取 `P80(细梯度/粗梯度)` 作为"细节相对粗边缘的比率"；
- 只在 `粗梯度 ≥ 2.0` 的**边缘像素**上统计，避免平坦区噪声稀释；
- 边缘像素太少或对比太弱直接返回 `None`（判为不可测），而不是给个假分数。

这个比率对"整体亮度/对比度差异"不敏感，比裸 Laplacian 方差稳健得多。测量位置也分层：主脸眼区 → 主脸内侧 → 动物主体四宫格，`_eye_patches()`（`subject_focus.py:48`）用 MediaPipe 的 33/133、362/263 点算眼宽，眼宽 ≥22px 才测。

**判定的保守性**也写死在代码里（`subject_focus.py:133`）：

```python
if (len(measured) == len(regions) and max(signals) <= soft
        and all(confirms_blur(region) for region in measured)):
    status = "blurred"
```

即**所有区域都测到、所有区域都说糊**才判模糊；合影里主脸之间只要有一个清晰就是 `review` 而不是 `blurred`。这条规则直接决定了不会因为一张脸虚焦就废掉整张合影。

### 2.3 工程可靠性：四处做得比同类项目好

| 机制 | 位置 | 关键实现 | 价值 |
|---|---|---|---|
| 结果缓存 | `app.py:39-92` | 键 = `路径 + mtime_ns + size + "版本:模式:模型指纹"`；WAL；90 天清理 | 换模型/改源文件自动失效，不会拿旧结果骗人 |
| 断点续跑 | `workflow.py:29-49` | `mkstemp` → `fsync` → `os.replace` 原子落盘 | 断电不会留半个 JSON |
| 取消语义 | `workflow.py:10-26` | 取消只停止"提交新任务"，在飞的照常跑完并入库 | 不浪费已算的算力，也不丢结果 |
| XMP 安全 | `workflow.py:52-99` | `open("xb")` 排他创建；同目录同名 RAW >1 直接整组跳过 | **绝不覆盖用户已有旁车**，也绝不改 RAW 本体 |

XMP 星级映射也考虑到了下游：`A/B/C/D → 5/4/2/1`，`action=discard → -1`（`workflow.py:84`），这是 Lightroom 的"拒绝"语义，不是 0。

### 2.4 降级设计：模型缺失不崩

每个模型封装都是"找不到文件 → `_available = False` → `score()` 返回 `None`"，上层用 `if nima_score is not None` 走纯规则。参见 `AestheticScorer.__init__`（`analyzer.py:241-264`）、`EyeClosedDetector.__init__`（`analyzer.py:305-329`）、`WildlifeFocus._session`（`wildlife_focus.py:42-56`）。

野生动物模式更进一步：模型缺失不是"猜一个分"，而是返回 `reason="model_missing"`，最终落成 C + 待复核（`analyzer.py:2452`）。

**这决定了它可以在别人机器上一次装好就长期可用**——不像很多依赖大模型的项目，权重一换路径就整站崩。

### 2.5 连拍归组：防链式误合并

`detect_burst_groups()`（`app.py:866`）有一行注释值得单独引用：

> 每张照片都必须与组内现有成员匹配，防止相似度沿长序列传递。

实现上就是 `matches = [pair_kind(other, entry) for other in members]; if all(matches)`。这是相似聚类最常见的坑（A~B、B~C 但 A≁C，简单并查集会全部并成一坨），它选择 O(n²) 全匹配换正确性，对几百张的批量完全可接受。

组内排序的 key 也很讲究（`app.py:904-927`）：非 D 优先 → 鸟眼已确认清晰 → 焦度比 → `selected` → 睁眼（闭眼 -1000） → 人脸清晰度 → 人脸数 → AI 分。而且**同组最佳最多把 C 提到 B，救不回 D**（`app.py:946`）。

### 2.6 文档的诚实度

两份长文档（`UPGRADE_RESEARCH.md`、`AESTHETIC_EXECUTION_PLAN.md`）反复声明：

- "这是预裁切数据上的组件对照"，不是端到端准确率；
- "主动操作样本存在选择偏差，不能代表整体准确率或召回率"；
- "真实批次的误拒率与漏检率尚未测量"；
- "不能把浏览行为或 AI 自己的输出当作真值"。

在个人项目里，这种自我否定的密度是稀缺的。它意味着**它的数字不能直接拿去做承诺**，但也意味着作者没在骗自己。

---

## 3. 劣势与风险

### 3.1 确定性缺陷（会直接导致功能不可用）

#### P0-1 · 打包排除 `sqlite3`，与源码冲突

```
app.spec:154            'sqlite3',      ← 在 excludes 里
AI智能筛图.spec:142     'sqlite3',      ← 同样
app.py:2                import os, sys, json, re, time, shutil, threading, base64, sqlite3
app.py:46               conn = sqlite3.connect(...)
```

`excludes` 会把模块从依赖图里剔除，而 `app.py` 是**顶层**导入——不是可捕获的懒加载。静态推断：exe 启动 → `import sqlite3` → `ModuleNotFoundError` → 进程退出。

> **待实测**。如果实测能启动，那只说明发布用的不是仓库里这两份 spec（作者在文档里提过"旧构建包在本地保存"，很可能存在一份未提交的可用配置）。无论哪种情况，**仓库里的 spec 都不可信**，别人 clone 下来照 README 打包会踩到。

#### P0-2 · `build.bat` 输出路径多一层

```
build.bat:40   Compress-Archive -Path 'dist\dist\AI-PhotoCull.exe' ...
build.bat:45   echo   输出: dist\dist\AI-PhotoCull.exe
```

spec 里 `EXE(...)` 没有 `COLLECT`，是 onefile 模式，产物就是 `dist\AI-PhotoCull.exe`。多出来的这层 `dist` 会让压缩步骤静默失败（`Compress-Archive` 找不到文件 → 报错但脚本继续往下 echo "构建成功"）。

#### P1-3 · `tilt_penalty` 死代码

```
analyzer.py:1530   tilt_penalty = self._detect_tilt(gray)     ← 局部分，用于构图扣分
analyzer.py:1531   score -= tilt_penalty
analyzer.py:2508   tilt_penalty = (result.get("ai_detail") or {}).get("tilt_penalty", 0)
analyzer.py:2509   if tilt_penalty >= 5: reasons.append("画面倾斜")
```

`_compute_ai_score` 的返回字典（`analyzer.py:2297-2314`）里**没有** `tilt_penalty` 键，所以 2508 永远取到默认值 0，`"画面倾斜"` 这条 Reason 是永不触发的死分支。构图分里其实扣了，但用户看不到原因。

**修法**：`_composition_score` 把 `tilt_penalty` 一并返回（或塞进 `content_type_detail`），`_compute_ai_score` 再转发进 `ai_detail`。

#### P1-4 · HEIC/HEIF 声明支持但无法解码

```
analyzer.py:49-51   SUPPORTED_EXTS 含 ".heic", ".heif"
app.py:346          文件对话框过滤器含 "*.heic *.heif"
app.py:667-668      mime 映射含 image/heic, image/heif
app.py:597-598      data = np.fromfile(...); return cv2.imdecode(data, cv2.IMREAD_COLOR)
requirements.txt    无 pillow-heif
```

OpenCV 不带 HEIC 解码器，Pillow 10 也需要 `pillow-heif` 才能开。结果是：HEIC 能被扫描出来、进列表、进分析队列，然后统一报 `无法解码照片` 计入 `errors`。

这不是崩溃，是**静默的功能空洞**——用户会以为"这批图质量太差全失败了"。

**修法（二选一）**：
1. 真支持：`requirements.txt` 加 `pillow-heif`，并在 `_imread`/`_read_image` / `_encode_thumbnail` 里注册 `Image.register_heif_opener()`，走 PIL 解码再转 BGR；
2. 假支持就删干净：从 `SUPPORTED_EXTS` 和对话框过滤器里移除，扫描时直接提示"暂不支持 HEIC/HEIF"。

#### P1-5 · 打包未包含模型权重

```
app.spec  datas = [('templates','templates'), ('static','static')] + rawpy_datas + cv2_datas + exifread_datas
```

`face_landmarker.task`（人像关键点，README 说"项目根目录"）、`aesthetic_model.onnx`、`yolov8n.onnx`、`models/eye_state_mobilenet.onnx`、`~/.photo-cull/models/*` **一个都没进 datas**。加上 `.gitignore` 忽略了 `*.onnx`/`*.task`，这些文件在仓库里本来就不存在。

分发包的实际状态：能开界面、能跑通用清晰度/曝光/构图，但**人像模式完全没有脸、美学分全空、动物分全空**。功能退化成"半个工具"，而且界面上不会有任何报错——正是 2.4 那个"优雅降级"的副作用：降级太安静，用户分不清"没检测到脸"和"模型没装"。

**修法**：spec 里按存在性追加 `('face_landmarker.task','.')`、`('aesthetic_model.onnx','.')`、`('yolov8n.onnx','.')`、`('models','models')`；并在启动时把"哪些模型可用"打到 `/api/check_llm` 旁边的一个新接口，前端顶栏显示"模型：人脸✓ 美学✗ 动物✓"。

#### P2-6 · `install_portrait_model.py` 只读 1 MB

```python
data = urlopen(MODEL_URL, timeout=25).read(1024 * 1024)
```

YuNet 只有 232 KB，所以现在没事。但这是个**会随模型换代静默出错**的写法：换成 >1 MB 的权重后，哈希校验必然失败（好在会失败，不是装坏），或者更糟——某个模型的合法文件恰好 <1 MB 但被 CDN 分块返回，读到半截。

**修法**：`response.read()` 全量读，或者按 `Content-Length` 校验长度再比对哈希。

### 3.2 架构性风险

| 风险 | 证据 | 影响 | 建议 |
|---|---|---|---|
| **全局单例 + 全局可变状态** | `app.py:29` `analyzer = PhotoAnalyzer()`；`analyzer.set_strictness/set_profile` 直接改全局对象；`current_results`、`current_folder`、`progress_state` 全是模块级 global | 同一进程内**无法并行两个不同设置的任务** | 每任务实例化一个 `PhotoAnalyzer`，状态收进一个 `Job` 对象 |
| **单任务互斥靠一把锁** | `app.py:477` `with _job_lock` | 一个任务在跑时新请求直接返回 "already running" | 短期可接受（个人工具）；要做批处理得改成任务队列 |
| **`analyzer.py` 是单体** | 2603 行 = 6 个模型类 + 特征 + 打分 + 分级 + 批处理 | 改阈值要在大文件里翻；新人无从下手 | 拆成 `models/`（6 个封装）、`metrics/`（清晰/曝光/构图）、`grading.py`、`profiles.py`，`analyzer.py` 只留门面 |
| **前端无构建、全全局函数** | `app.js` 2486 行，`function renderGrid()` 这类全局函数几十个，共享 `state` | 加功能靠复制粘贴；无类型保护 | 至少用 Vite + ESM 拆模块；或先引入 JSDoc + 严格 `'use strict'` |
| **阈值硬编码** | `STRICTNESS_PRESETS`（`analyzer.py:57-118`）、`_CT_WEIGHTS`（`1987`）、焦点阈值（`subject_focus.py:122`、`wildlife_focus.py:203`）全部写死在源码 | 校准必须改代码、重打包；三处阈值分散在三个文件 | 抽 `thresholds.json`（含 `version`），三处统一读取 |
| **端口/Origin 硬编码** | `ALLOWED_ORIGINS` 写死 8765/5000（`app.py:174`） | 换端口 → 所有 POST 被 403，且错误信息不指向原因 | 从环境变量或启动参数推导 |
| **依赖无版本锁** | `requirements.txt` 全是 `>=` | 半年后重装可能因 mediapipe/rawpy/onnxruntime 行为变化而崩 | 生成 `requirements.lock`（pip freeze）并写进 README |
| **LLM 复审默认外发图片** | `llm_review` 把 720px JPEG base64 发到 `AI_CULL_LLM_API_URL`（`app.py:1088-1118`） | 客片/未公开素材有外泄风险 | 保持"默认不发"，UI 上明示"将上传此图"；或在 prompt 里只发结构化特征不发图 |

### 3.3 算法性局限（作者自己已承认的部分 + 我补充的）

| 局限 | 依据 | 后果 |
|---|---|---|
| 美学分只看全图缩略 | `AestheticScorer._INPUT_SIZE = (256,256)`，全图 resize；`ai_detail.nima_score` 只有一个期望值 | 小主体照片的美学分被背景主导；作者实测"关掉美学，31 张综合分中位数只变 9 分"，说明它的**边际贡献本来就小** |
| 焦度阈值是工程初值 | `subject_focus.py:122` 的 `1.28/1.55`、`1.36/1.65`、`1.48/1.75` | 没有按机型/镜头/题材分档；换相机可能整体偏保守或偏激进 |
| 鸟"飞版"是启发式 | `_detect_bird_flight`（`analyzer.py:1760`）= 位置在上 60% + 天空色 + 宽高比 >1.2 | 阴天、林间、地面起飞的鸟会被漏判；反过来停在天空背景的电线上的鸟会被误判 |
| 相似组只靠 pHash + 时间 | `detect_burst_groups`，汉明阈值 5–23 / 256 bit | 旋转、裁切、大幅调色后容易漏并；同一场景不同构图容易误并 |
| 无包围曝光识别 | 全仓库无 EV 序列相关逻辑 | HDR/包围序列会被当成"连拍"压成一张，丢掉合成素材 |
| 无全景/接片识别 | 同上 | 接片素材会被判成重复 |
| 群像闭眼全转 C | `analyzer.py:2462` | 保守是对的，但**复核队列会积压**——一婚礼下来几十张 C |
| 精度未做盲测 | 仓库自述；`benchmark.py` 在本仓库**不存在**（执行计划里说"本机版本才有"） | 现在所有"判得准"的说法都只有个位数样本支撑 |

---

## 4. 与同类项目的能力对照

作者在文档里已经对标过一轮，这里补成矩阵，重点是**它故意不做的**：

| 能力 | photo-cull | Facet | Czkawka | SuperPicky | photo-culling |
|---|---|---|---|---|---|
| 主体局部焦度 | ✅ 脸/眼/动物/鸟眼 | ✅ | ❌ | ✅ 鸟眼 | ❌ |
| 闭眼检测 | ✅ 双证据 + 复核 | ✅ | ❌ | 部分 | ❌ |
| 美学评分 | ✅ NIMA（可选） | ✅ 多维 | ❌ | ❌ | ❌ |
| 连拍分组 | ✅ 时间 + pHash，防链式 | ✅ | ✅ 哈希聚类 | ✅ | ❌ |
| 包围曝光识别 | ❌ | ✅ | 部分 | ❌ | ❌ |
| 全景/接片识别 | ❌ | ✅ | ❌ | ❌ | ❌ |
| 相似图检索索引 | ❌ 线性窗口 30 | 部分 | ✅ BK-tree | ❌ | ❌ |
| XMP 导出 | ✅ 非覆盖 | ✅ | ❌ | 部分 | ✅ |
| 任务可恢复 | ✅ SQLite + 快照 | 部分 | ❌ | ❌ | ✅ |
| HEIF/HEIC | ⚠️ 声称支持，实际不能解码 | ✅ | ✅ | ❌ | 部分 |
| 跨平台 | ✅ Win/mac | ✅ | ✅ | macOS | 部分 |
| 规模上限 | 千张级（实测无数据） | 万张级 | 十万张级 | 千张级 | 千张级 |

**定位结论**：它不是通用资产管理器，而是**"人像 + 野生动物"专项的初筛器**。想当 Facet 用会失望（缺包围曝光、缺全景），但在这两个专项上，它把"主体焦度"这件事做得比多数通用工具细。

---

## 5. 迭代路线

原则：**先让它能交付，再让它可调，最后才谈准**。理由是这个项目不缺功能，缺的是"别人拿到能不能用"和"能不能证明自己准"。

### 阶段 0 · 修到可分发（半天，0 风险）

| # | 改动 | 文件 | 验收 |
|---|---|---|---|
| 0.1 | 删掉 `excludes` 里的 `'sqlite3'` | `app.spec`、`AI智能筛图.spec` | `pyinstaller app.spec` 后双击 exe，**界面能打开** |
| 0.2 | 压缩路径改成 `dist\AI-PhotoCull.exe`，并把失败当失败（`if exist ... else exit /b 1`） | `build.bat:40,45` | 产出 zip 且解压后有 exe |
| 0.3 | datas 追加模型（按存在性）：`face_landmarker.task`、`aesthetic_model.onnx`、`yolov8n.onnx`、`models/` | `app.spec` + `AI智能筛图.spec` | 打包版能检测到人脸（侧栏出现脸框） |
| 0.4 | 补 `tilt_penalty` 转发 | `analyzer.py:1550 附近` + `2297` | 倾斜照片的 Reason 出现"画面倾斜" |
| 0.5 | 合并两份 spec（保留 pywebview hiddenimports，见 P0 注释），只留一份 | 仓库根 | README 的打包命令与文件一致 |
| 0.6 | HEIC 二选一：加 `pillow-heif` 或删除声明 | `requirements.txt` / `analyzer.py:49` | 传一张 iPhone HEIC，能出缩略图+分析 |
| 0.7 | `install_portrait_model.py` 去掉 `read(1MB)` | `install_portrait_model.py:20` | 删除本地 YuNet 后重装成功 |

> 0.1 与 0.3 必须同批做——只修 sqlite3 不补模型，会得到"能启动但没人脸"的包，比崩更迷惑。

### 阶段 1 · 可配置 + 可解释（1 周，低风险）

| # | 改动 | 具体做法 | 验收 |
|---|---|---|---|
| 1.1 | 阈值外置 | 新建 `thresholds.json`：`presets`(三档) + `weights`(内容类型) + `focus`(soft/clear) + `burst`(阈值)。`analyzer.py` / `subject_focus.py` / `wildlife_focus.py` / `app.py:848` 统一从 `load_thresholds()` 读；文件里带 `version`，缓存版本串拼上它 | 改一个 JSON 数值，重启后生效，不需要改 Python |
| 1.2 | 结果可解释 | `ai_detail` 补齐 `tilt_penalty`、`focus_regions`、`weights_used`、`bonus_detail`（已有）；前端侧栏加"为什么是这个等级"折叠区 | 点开任一张，能看到六维各自得分 + 扣分原因 + 焦点比 |
| 1.3 | 模型自检 | 新接口 `/api/models` 返回各模型 available + 路径；顶栏显示徽标 | 打包版一眼看出缺哪个模型 |
| 1.4 | 耗时打点 | 每张记 `decode_ms / detect_ms / score_ms`，写 `projects/metrics.jsonl`；批次结束在进度页显示 P50/P95 | 有可复跑的性能基线 |
| 1.5 | 依赖锁 | `pip freeze > requirements.lock`，README 双轨（"推荐 lock" / "宽松用 requirements"） | 新机器按 lock 装完，31 个测试全过 |
| 1.6 | 拆 `analyzer.py` | 先只做物理搬家：`models/`（6 个类）、`metrics.py`（清晰/曝光/构图）、`grading.py`（级联+批处理），`analyzer.py` 保留 `PhotoAnalyzer` 门面并 re-export | 31 个测试不改一行仍全过（这就是搬家的验收标准） |

**1.6 的纪律**：只搬不改。任何"顺手优化"都会让测试基线失去意义。

### 阶段 2 · 精度（2 周，中风险，收益最大）

这是唯一能回答"它到底准不准"的阶段。仓库缺 `benchmark.py`，得先补。

| # | 任务 | 具体做法 | 产出 |
|---|---|---|---|
| 2.1 | 建基准集 | 自己库里抽 3 个场次：人像/活动、风景/建筑、鸟或动物，各 100–200 张。**按目录分** `calibration/` 与 `test/`（同连拍、同 RAW/JPEG、同裁切版必须进同一侧） | 一份清单 + 人工标好的 keep/reject、组内首选 |
| 2.2 | 补 `benchmark.py` | 按 `AESTHETIC_EXECUTION_PLAN.md` 的三模式跑：`legacy` / `disabled`（关美学）/ `shadow`（美学只排序）。输出逐照对照 JSON | 三份 JSON + 一张差异表 |
| 2.3 | 算三个硬指标 | ①**误拒率** = 人工 keep 被判 D 的比例（目标 ≤1%）②保留召回 = 人工 keep 被判 A/B 的比例 ③组内首选命中 = 连拍组推荐的第一张是否在人工首选集合里 | 三个数 + 分母 + 区间 |
| 2.4 | 只在 calibration 上调阈值 | 调 `grade_a/b/c`、`focus soft/clear`、`burst` 阈值；`test` 集**只测不改**，防止过拟合 | 一份"调参前后"对照表 |
| 2.5 | 复核队列 | 把 `focus_review` / `closed_eyes_review` 单独成队（前端 `getFilteredResults` 已有雏形），加 1/2/3/4 快捷键直接标 grade | 每标一次就产一条校准样本，形成闭环 |
| 2.6 | 校准报表 | 扩 `calibrate.py`：不只数分歧，按 `technical_category` 分组给"哪类最常被改判" | 一张"最该调的类别"排序表 |

**关键提醒**：2.3 的误拒率必须**先于**任何调参跑出来。没有这个数就调阈值，等于闭着眼拧螺丝。

### 阶段 3 · 能力补齐（1 个月+，按需做）

| # | 能力 | 做法 | 为什么值得 |
|---|---|---|---|
| 3.1 | 包围曝光识别 | 读 EXIF `ExposureBiasValue` + `DateTimeOriginal`，同场景 3/5/7 张 ±EV 连续 → 标 `bracket_set`，只推一张中间曝光，其余不判废 | 现在会把 HDR 素材当连拍压成一张，**直接丢素材** |
| 3.2 | 全景/接片识别 | 同场景连续帧 + 单张宽高比 >2.5 或重叠率高 → 标 `pano_set`，不参与单张排名 | 同上，且误判成本极高 |
| 3.3 | 相似组二次确认 | pHash 候选 → 对候选对算 ORB/AKAZE 匹配率再确认；或建 BK-tree 做索引（Czkawka 路线） | 降误合并，同时把 O(n·30) 窗口换成可扩展索引 |
| 3.4 | 性能 | 解码与推理分离两条流水线；缩略图预生成落盘；`ort` 显式设 `intra_op=1` 已做，可再试 `CUDAExecutionProvider` | 24MP × 1000 张是真实工作量级 |
| 3.5 | 格式 | HEIF（3.1 的 0.6 已覆盖）、AVIF（Pillow 11+ 原生） | 手机素材占比越来越高 |
| 3.6 | 复核体验 | 并排对比、撤销栈、快捷键全表浮层 | 复核效率决定这工具是否真被用 |

### 明确建议**不要**做的三件事

1. **别把云端 LLM 复审做成默认开启**。收益是"多一个意见"，成本是"客片离开本机"。要留就留成显式按钮 + 上传前预览。
2. **别急着换更大的美学模型**。作者已用 31 张证明：关掉美学，综合分中位数只变 9 分、等级与去留不变。它现在的瓶颈在**焦度判定与分组**，不在美学。换大模型只会让 1000 张多跑几十分钟。
3. **别做云端同步/多人协作**。"纯本地、照片不出机器"是它相对所有 SaaS 筛图产品的唯一护城河。

---

## 6. 优先级矩阵

| 事项 | 影响 | 成本 | 优先 |
|---|---|---|---|
| 修 spec 的 sqlite3 与模型打包 | 高（能不能用） | 低（1 小时） | **P0** |
| 修 build.bat 路径 | 中（能不能发） | 极低 | **P0** |
| HEIC 支持或删除声明 | 中（静默失败） | 低 | **P1** |
| 补 tilt_penalty | 低（少一条原因） | 极低 | P1 |
| 阈值外置 | 高（后续所有校准的前提） | 中 | **P1** |
| 建基准集 + 误拒率 | 高（唯一能证明准的事） | 高（要人工标注） | **P1** |
| 拆 analyzer.py | 中（长期可维护） | 中 | P2 |
| 前端模块化 | 中 | 高 | P2 |
| 包围曝光 / 全景 | 高（避免丢素材） | 中 | P2 |
| 相似组二次确认 | 中 | 中 | P2 |
| 性能优化 | 视批量而定 | 中 | P3 |
| 换更大美学模型 | 低 | 高 | **不建议** |

---

## 7. 落地 checklist

```
阶段 0
[ ] app.spec / AI智能筛图.spec 移除 excludes 里的 sqlite3
[ ] datas 追加 face_landmarker.task / aesthetic_model.onnx / yolov8n.onnx / models/
[ ] 合并两份 spec，统一 entry 与 hiddenimports（保留 webview 全套）
[ ] build.bat 改 dist\AI-PhotoCull.exe，压缩失败即 exit /b 1
[ ] _compute_ai_score 转发 tilt_penalty，_classify_result 能读到
[ ] HEIC：装 pillow-heif 并注册 opener，或从 SUPPORTED_EXTS 移除
[ ] install_portrait_model.py 全量读取
[ ] 实测：dist\AI-PhotoCull.exe 启动 → 选含人像的目录 → 侧栏出现脸框

阶段 1
[ ] thresholds.json + load_thresholds()，三处阈值统一
[ ] 缓存版本串拼 thresholds.version
[ ] /api/models 自检接口 + 顶栏徽标
[ ] ai_detail 补全 + 前端"为什么"折叠区
[ ] 每张耗时打点 → projects/metrics.jsonl
[ ] requirements.lock
[ ] 物理拆分 analyzer.py，31 个测试不改仍全过

阶段 2
[ ] 抽 3 场次、每场 100–200 张，按目录分 calibration / test
[ ] 人工标 keep/reject + 组内首选
[ ] 补 benchmark.py（legacy / disabled / shadow）
[ ] 先算基线误拒率，再调阈值
[ ] test 集只测不改，出三张表（误拒率 / 保留召回 / 首选命中）
[ ] 复核队列 + 快捷键标注
[ ] calibrate.py 按类别分组报告

阶段 3（按需）
[ ] 包围曝光识别（EXIF EV 序列）
[ ] 全景/接片识别
[ ] 相似组 ORB 二次确认或 BK-tree
[ ] 解码/推理流水线分离
[ ] AVIF / HEIF 完整支持
[ ] 复核页并排对比 + 撤销栈
```

---

## 8. 附：本文的验证方式与边界

**可直接跑的自检**

```powershell
# 31 个单测（先装依赖）
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 验证 P0-1：按仓库 spec 打包，看能否启动
pyinstaller app.spec
dist\AI-PhotoCull.exe

# 验证 P1-4：HEIC 能否解码
.\venv\Scripts\python.exe -c "import cv2,numpy as np;print(cv2.imdecode(np.fromfile('test.heic',dtype=np.uint8),1))"

# 验证 P1-3：tilt_penalty 是否出现在 ai_detail
.\venv\Scripts\python.exe -c "from analyzer import PhotoAnalyzer;import json;print(json.dumps(PhotoAnalyzer().analyze('某张倾斜照.jpg')['ai_detail'],ensure_ascii=False,indent=1))"
```

**未覆盖范围（读代码读不出来的）**

- 真实照片上的误拒率、漏检率、组内首选命中率——仓库自身也没有；
- 24MP × 1000 张的实际耗时与内存峰值；
- macOS 上的实际表现（本机为 Windows，`setup_mac.sh` / `run.sh` 未执行）；
- 打包产物的真实行为（P0-1、P1-5 均为静态推断，需按上面命令实测）；
- Lightroom 导入 XMP 后的真实星标效果（作者文档也标注"未测"）。

**一句话结论**：这是一个**判定取向正确、工程细节超过个人项目平均水平、但分发链路和精度证明都还没做完**的工具。它的价值上限不在算法——算法已经够用了——而在"修好打包、补上误拒率"这两件很枯燥的事上。
