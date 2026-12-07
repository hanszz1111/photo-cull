# 同类项目对标与升级记录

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
