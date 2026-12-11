# 同类项目对标与升级记录

本文按原调研和实现阶段记录对照结果。当前运行方式和模块职责见 [README](../../README.md) 与[项目架构](ARCHITECTURE.md)，各项实测的适用范围见[开发记录](../releases/DEVELOPMENT_LOG.md)。

## 人像定位、开合与对焦

已验证该项目使用的眼部 MobileNet 输出类别顺序缺少可核验元数据。CEW 固定随机样本中，旧判法把 120 张睁眼样本中的 62 张标为闭眼；直接交换类别仍会标错 33 张。MediaPipe 的双侧闭眼系数加像素坐标眼纵横比的原型在同一批睁眼样本中给出 106 张通过、14 张复核，闭眼硬拒为 0。120 张闭眼样本中，51 张命中闭眼、64 张复核、2 张通过、3 张漏定位。这是预裁切数据上的组件对照。

[OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) 在人像整图漏检时提供脸框，再由 [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) 在最多四个候选脸框上补关键点。对照样片中，4 个小脸变体由此恢复检测；没有经过整组婚礼照片的召回率评测。检测后，开合由两路证据判断，对焦由解码图的眼区真实像素测量。

在当前机器单张公开样片的 36 次组件微测中，旧关键点加双眼 MobileNet 约 11.4 ms，新关键点含开合系数约 8.6 ms。YuNet 加裁切复查的困难帧约 17–23 ms。耗时不包含完整照片解码、美学评分和批量调度。

## 飞鸟与野生动物模式

| 项目 | 借鉴与取舍 |
|---|---|
| [SuperPicky](https://github.com/jamesphotography/SuperPicky) | 采用作者发布的 CUB-200 鸟眼和喙定位权重，通用检测漏掉鸟时再调用作者发布的分割模型提取检测框 |
| [Project Kestrel](https://github.com/SanjaySoniLV/ProjectKestrel) | 借鉴按主体评估、按场景排序。这里测量定位出的眼周小区域，并把全图评分放在眼部合格之后 |
| [good-birds](https://github.com/herzigma/good-birds) | 借鉴连拍内比较。绝对对焦证据仍决定能否进入精选 |
| [OpenMMLab RTMPose](https://github.com/open-mmlab/mmpose/blob/main/configs/animal_2d_keypoint/rtmpose/ap10k/rtmpose_ap10k.yml) | 野生动物模式使用官方 AP-10K 模型估计哺乳动物眼鼻位置 |

鸟类权重来自 [SuperPicky 模型仓库](https://huggingface.co/jamesphotography/SuperPicky-models)，哺乳动物权重来自 OpenMMLab 的 ONNX SDK。安装脚本校验固定版本的 SHA-256，模型独立下载，分析时在本机推理。焦度阈值仍为工程初值。远距离飞鸟、遮挡、眼位定位失败或弱纹理照片交由人工复核。

公开凤头鹦鹉和美洲隼原图在本机判为 A，处理后的明确头部模糊版本可判 D。仅模糊鸟身的对照仍通过眼部清晰度检查。另一张较强模糊版本曾在锐利羽毛处得到高分，加入原图与镜像的眼位一致性检查后改为 C 待复核。另验证一张 Nikon Z 6 NEF 可以半尺寸显影和完成分析，该样片仅用于验证 RAW 流程。

## 主体对焦专项

| 项目 | 借鉴与取舍 |
|---|---|
| [Facet 复核界面](https://github.com/ncoevoet/facet/blob/master/docs/VIEWER.md) | 将主体裁切用于局部复核，并在组内比较清晰度。本项目复用现有主体检测结果，同组测量部位一致时优先比较主体细节 |
| [SuperPicky](https://github.com/superpickyapp/Superpicky) | 独立判断鸟眼可见度和头部锐度。本项目暂用动物框内多个区域佐证，适用于有足够纹理的动物主体 |
| [focus-stacking](https://github.com/oorona/focus-stacking) 与 [NTIA CPBD 实现说明](https://github.com/NTIA/NRMetricFramework/blob/master/documentation/ReportCPBD.md) | 比较梯度类焦度算子和基于边缘的感知模糊思路。这里使用两个平滑尺度的 Sobel 梯度比，并将纹理不足的区域交给人工复核 |

排查发现全图清晰度容易受背景影响，小脸和开合分也曾影响主体虚焦判定。现在对主脸眼区、主脸内侧或动物主体单独测量；合影主脸之间存在分歧时进入复核。该方法复用现有检测框，无需增加模型。当前阈值基于受控样图和少量公开照片验证，真实批次的误拒率与漏检率尚未测量。鸟体结果只反映主体区域，精确的鸟眼或头部对焦仍待专项验证。

24 项测试通过。公开人像原图与仅虚化背景的版本都判为主体清晰，模糊主脸的版本判为主体模糊。公开犬类样片的强模糊版本使动物检测失效，对焦因此标为未知。桌面和窄屏 Chrome 均验证了筛选、预览和待复核保护。

## 2026-12-07 续查与迭代

| 项目 | 优点 | 局限与取舍 |
|---|---|---|
| [Facet](https://github.com/ncoevoet/facet) | 多维评分，分别处理连拍、视觉相似及包围曝光，支持主体局部复核 | 功能覆盖广。本项目先把跨时间相似改为人工比较，完整的包围曝光、全景识别仍需额外证据 |
| [Czkawka](https://github.com/qarmin/czkawka/blob/master/instructions/Instruction_Core.md) | 缓存感知哈希，用 BK-tree 查找相似图，支持不同距离和哈希算法 | 相似距离不能反映对焦和神态。本项目先限制组内传递误合并，仍用局部候选窗口 |
| [PhotoX](https://github.com/Frostman/photo-x) | HEIF/JPG 快速浏览、RAW 按需解码，支持键盘评分和撤销 | 面向 macOS 及配对拍摄流程，部分焦点和连拍元数据依赖 Sony。可借鉴分级预览和撤销体验 |
| [RAWviewer](https://github.com/markyip/RAWviewer) | 有人工并排对比、星级和 XMP 流程，可随看随调 RAW | AI 搜索和 GPU 解码依赖版本和硬件，安装体积也较大。本项目侧重手头批量分析和复核 |
| [photo-culling](https://github.com/danny-white/photo-culling) | SQLite 保存逐图结果和失败，支持重新生成 XMP 与报告 | 围绕 Ollama 和 Sony ARW/Lightroom 流程构建。本项目保留现有模型，用更小的分析队列提高取消和恢复的可控性 |

这轮把连拍和跨时间相似组分开，跨时间组仅辅助比较。组内采用逐成员检查以减少连锁误合并。从筛选后的预览可以查看同组其他照片，原尺寸图在主动放大时加载。人工决定按文件路径记录，旧项目中唯一的文件名记录可自动迁移。批量标记保留已有人工决定。

分析队列最多同时提交工作线程数对应的任务，取消后保留已经启动的结果。XMP 导出每个目录只扫描一次，已有旁车文件以及多个 RAW 共用一个旁车名的项目会跳过。导入只跳过同一目录里的同名 JPEG 配对，保护跨目录同名照片和 PNG/TIFF 等独立文件。

14 项规则回归通过。使用临时 Python 环境和生成的 JPEG 通过 Flask 导入、实际模型推理、四个图片接口、任务恢复、缓存命中和 XMP 接口验证。测试期间修复了 OpenCV 直线坐标格式变化导致的分析异常，以及 macOS 绝对路径导致的图片预览重定向。RAW 旁车内容和不覆盖行为由文件测试验证。真实照片精度对照与 Lightroom 实际导入未测。

## 2026-09-08 记录

调研日期：2026-09-08。依据项目 README 与发行说明；没有在相同照片集上运行商业或开源软件对照实验，也没有复制第三方代码或模型。

| 项目 | 可借鉴点 | 本项目处理 |
|---|---|---|
| [Facet](https://github.com/ncoevoet/facet) | 多维评分、按题材权重、连拍与相似组分开 | 本轮约束相对排名：不得覆盖技术缺陷；重复标签保留原技术类别 |
| [Facet 发行记录](https://github.com/ncoevoet/facet/releases) | 默认配置和用户覆盖分离；曝光判定考虑拍摄意图 | 后续可抽离版本化配置；曝光阈值需用真实照片校准 |
| [SuperPicky](https://github.com/superpickyapp/Superpicky) | 鸟类检测、眼睛可见性、头部清晰度、飞行姿态 | 适合专项升级；需先验证模型许可、硬件开销和鸟类标注集 |
| [photo-culling](https://github.com/danny-white/photo-culling) | SQLite 可恢复处理、失败跟踪、XMP 输出 | 下一优先级为任务恢复和非破坏性评分导出 |

## 本轮实现

- 批量排名仅提升 category=selected 且非 D 的照片，不能把闭眼/虚焦/待复核照片因排名靠前提升到 A/B。
- 相似组优先选可用照片；待复核 C 不因“同组第一”自动变成 B。
- duplicates 之外保存 technical_category，保留原始缺陷原因。
- 校准只统计明确人工操作；浏览不视为认可；排除自动同组标记，重复项目中的同一照片只计最新明确决定，同名歧义跳过。
- 不再将偏向“主动修改”的样本包装成整体准确率/召回率；无样本显示 N/A。

## 验证与边界

运行 `python3 -m unittest discover -s tests -v`。测试直接执行源码中的规则方法，隔离 OpenCV/MediaPipe/ONNX；覆盖硬伤升级、组内选择、缺陷保留和校准去重。这不是图像推理或视觉质量评测。

后续精度评测应随机抽取照片、明确标注保留/拒绝、按拍摄场次划分校准集和独立测试集，并分别报告误拒率、保留召回率、重复误合并率。不能把浏览行为或 AI 自己的输出当作真值。
