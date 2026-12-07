"""构建 NIMA 美学模型 ONNX。

使用 torchvision MobileNetV2 ImageNet 预训练权重作为特征提取器，
替换最后一层为 10 分类（评分分布 1-10 分），导出 ONNX。

这是基础模型：有正确的架构和良好的图像特征提取能力（ImageNet 迁移），
但美学评分头未经过 AVA 数据集训练，输出接近均匀分布(~55/100)。

获取 AVA 数据集后运行 train_aesthetic.py 训练可覆盖此文件。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np
from pathlib import Path

OUTPUT_PATH = Path(__file__).resolve().parent / "aesthetic_model.onnx"
IMAGE_SIZE = 256


class NIMAMobileNetV2(nn.Module):
    """NIMA: Neural Image Assessment — MobileNetV2 骨干。

    输出 10 个评分的概率分布（对应 1-10 分）。
    EMD loss 训练后直接用概率分布加权均值作为最终分数。
    """

    def __init__(self, dropout=0.3):
        super().__init__()
        backbone = models.mobilenet_v2(weights="DEFAULT")
        self.features = backbone.features
        # 最后一层卷积输出: 1280 channels, stride 32
        # 输入 256x256 → 输出 8x8x1280
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(1280, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.features(x)          # [B, 1280, 8, 8]
        x = self.pool(x)              # [B, 1280, 1, 1]
        x = x.flatten(1)              # [B, 1280]
        x = self.dropout(x)
        x = F.relu(self.fc1(x))       # [B, 256]
        x = self.dropout(x)
        x = F.softmax(self.fc2(x), dim=1)  # [B, 10]
        return x


def main():
    print(" Building NIMA MobileNetV2 model...")

    model = NIMAMobileNetV2()
    model.eval()

    # 测试推理
    x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.no_grad():
        out = model(x)
    dist = out[0].numpy()
    est_score = sum((i + 1) * dist[i] for i in range(10)) * 10
    print(f"  Test output: [{' '.join(f'{d:.3f}' for d in dist)}]")
    print(f"  Estimated score: {est_score:.1f}/100")

    # 导出 ONNX
    print(f"\n Exporting ONNX model to: {OUTPUT_PATH}")
    torch.onnx.export(
        model, x, str(OUTPUT_PATH),
        input_names=["input"],
        output_names=["score_distribution"],
        dynamic_axes={"input": {0: "batch"}},
        opset_version=14,
    )

    # 验证 ONNX
    import onnxruntime as ort
    session = ort.InferenceSession(str(OUTPUT_PATH), providers=["CPUExecutionProvider"])
    test_in = np.random.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE).astype(np.float32)
    test_out = session.run(None, {"input": test_in})[0][0]
    print(f"  ONNX verified! Output shape: {test_out.shape}")
    print(f"\n Done! 'aesthetic_model.onnx' is ready.")
    print(f" analyzer.py will auto-detect and use it for aesthetic scoring.")


if __name__ == "__main__":
    main()
