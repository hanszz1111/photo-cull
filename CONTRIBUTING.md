# 参与 Photo Cull 开发

按 [README](README.md#从源码安装) 准备 Python 3.12 环境。从仓库根目录运行测试。

```bash
python -m unittest discover -s tests -q
python smoke_test.py
```

从 `main` 创建分支。提交合并请求时记录测试平台与命令。如果行为有变化，请说明受影响的拍摄模式、等级、去留或 XMP 写入结果。可以附匿名复现数据或合成夹具。照片、标注、项目快照、模型权重、缓存及密钥保存在本机。

- 筛图、复核与导出代码放在 `photo_cull/`，前端资源在 `photo_cull/web/`。
- 离线评估与模型工具放在 `tools/`，回归测试和合成输入分别放在 `tests/` 和 `tests/fixtures/`。
- 安装入口在仓库根目录，共用打包配置在 `packaging/`。
- 更新面向用户的操作时编辑 `docs/guides/`，设计和评审各有目录。可复现的验证结果写入 `docs/releases/`。

提交后由 GitHub Actions 运行 macOS 和 Windows 的源码测试。打包、真实 RAW、Lightroom 读回按 [发布验证记录](docs/releases/RELEASE_VERIFICATION.md) 逐项记录。
