"""Train a lightweight aesthetic scoring model (MobileNetV2 + EMD Loss).

Dataset: AVA (Aesthetic Visual Analysis), ~255K images, 1-10 aesthetic scores
Output: aesthetic_model.onnx (~10 MB)
Inference: score = sum(i * prob[i] for i in 1..10) * 10  ->  0-100

Usage:
  python train_aesthetic.py                          # Full training on AVA dataset
  python train_aesthetic.py --subset 20000           # Train on 20K random subset
  python train_aesthetic.py --subset 5000            # Quick smoke test
  python train_aesthetic.py --onnx-only model.pth    # Export existing .pth to .onnx
"""

import os, sys, argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # 容错加载截断的 JPEG

# ============================================================================
# 配置
# ============================================================================

class Config:
    # 数据集路径
    ava_txt_path = Path(__file__).resolve().parent / "AVA.txt"
    ava_images_dir = Path(__file__).resolve().parent / "ava_images"

    # 训练参数
    batch_size = 32           # 6GB 显存推荐 32，CPU 推荐 16
    epochs = 20               # 全量训练 20 轮足够收敛
    learning_rate = 3e-4
    weight_decay = 1e-4
    num_workers = 2           # Windows 下多线程数据加载
    image_size = 256          # MobileNetV2 标准输入
    val_split = 0.2

    # 早停
    patience = 5

    # 路径
    save_path = Path(__file__).resolve().parent / "aesthetic_model.pth"
    onnx_path = Path(__file__).resolve().parent / "aesthetic_model.onnx"

    # 子集训练
    subset_size = 0           # 0 = 使用全部数据


# ============================================================================
# 数据集
# ============================================================================

class AVADataset(Dataset):
    """加载 AVA 图片并转换投票数为评分分布概率。"""

    def __init__(self, image_ids, ava_dir, ava_txt, transform=None):
        self.image_ids = image_ids
        self.ava_dir = Path(ava_dir)
        self.transform = transform
        self.id_to_scores = {}

        print(f"  Parsing AVA.txt...")
        with open(ava_txt, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 12:
                    continue
                img_id = int(parts[1].split(".")[0])
                votes = np.array([float(parts[i]) for i in range(2, 12)])
                total = votes.sum()
                dist = votes / total if total > 0 else np.ones(10) / 10
                self.id_to_scores[img_id] = dist

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_path = self.ava_dir / f"{img_id}.jpg"
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            # 损坏图片回退到随机有效样本
            fallback = np.random.randint(0, len(self.image_ids))
            return self.__getitem__(fallback)
        if self.transform:
            image = self.transform(image)
        dist = torch.from_numpy(self.id_to_scores[img_id]).float()
        mean_score = sum((i + 1) * self.id_to_scores[img_id][i] for i in range(10))
        return image, dist, torch.tensor(mean_score, dtype=torch.float32)


# ============================================================================
# 模型
# ============================================================================

class AestheticModel(nn.Module):
    """MobileNetV2 backbone -> 输出 1-10 评分概率分布。"""

    def __init__(self, dropout=0.3):
        super().__init__()
        backbone = models.mobilenet_v2(weights="DEFAULT")
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(1280, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.features(x)           # [B, 1280, 8, 8]
        x = self.pool(x)               # [B, 1280, 1, 1]
        x = x.flatten(1)               # [B, 1280]
        x = self.dropout(x)
        x = F.relu(self.fc1(x))        # [B, 256]
        x = self.dropout(x)
        x = F.softmax(self.fc2(x), dim=1)  # [B, 10] 概率分布
        return x


# ============================================================================
# Loss: Earth Mover's Distance
# ============================================================================

def emd_loss(pred, target):
    """Earth Mover's Distance 对有序评分桶 (1-10) 更合理。
    pred, target: [B, 10] 概率分布。"""
    pred_cdf = torch.cumsum(pred, dim=1)
    target_cdf = torch.cumsum(target, dim=1)
    return ((pred_cdf - target_cdf) ** 2).mean()


def combined_loss(pred_dist, target_dist):
    """EMD + MSE（期望值）。"""
    emd = emd_loss(pred_dist, target_dist)
    score_weights = torch.arange(1, 11, device=pred_dist.device).float()
    pred_mean = (pred_dist * score_weights).sum(dim=1)
    target_mean = (target_dist * score_weights).sum(dim=1)
    mse = F.mse_loss(pred_mean, target_mean)
    return emd + 0.5 * mse


# ============================================================================
# 训练
# ============================================================================

def train(cfg, device):
    print(f"\n  Device: {device}")
    print(f"  Training config: {cfg.image_size}x{cfg.image_size}, bs={cfg.batch_size}, epochs={cfg.epochs}")

    # ---- 加载所有有效图片 ID ----
    all_ids = []
    with open(cfg.ava_txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 12:
                img_id = int(parts[1].split(".")[0])
                img_path = cfg.ava_images_dir / f"{img_id}.jpg"
                if img_path.exists():
                    all_ids.append(img_id)

    print(f"  Valid AVA images found: {len(all_ids)}")

    if len(all_ids) < 1000:
        print(f"\n  [ERROR] Too few images found ({len(all_ids)}).")
        print(f"  Please download the AVA dataset to: {cfg.ava_images_dir}")
        print(f"  See: https://github.com/mtobeiyf/ava_downloader")
        return None

    # ---- 子集采样 ----
    np.random.seed(42)
    np.random.shuffle(all_ids)

    if cfg.subset_size and cfg.subset_size < len(all_ids):
        all_ids = all_ids[:cfg.subset_size]
        print(f"  Using subset: {len(all_ids)} images")

    split = int(len(all_ids) * (1 - cfg.val_split))
    train_ids = all_ids[:split]
    val_ids = all_ids[split:]
    print(f"  Train: {len(train_ids)}, Val: {len(val_ids)}")

    # ---- 数据增强 ----
    train_transform = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = AVADataset(train_ids, cfg.ava_images_dir, cfg.ava_txt_path, train_transform)
    val_dataset = AVADataset(val_ids, cfg.ava_images_dir, cfg.ava_txt_path, val_transform)

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size,
                              shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size,
                            shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

    # ---- 模型 ----
    model = AestheticModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                   weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_val_loss = float("inf")
    patience_counter = 0

    print(f"\n  Training started...")
    print(f"  {'Epoch':<8} {'Train Loss':<12} {'Val Loss':<12} {'Val MAE':<10}")
    print(f"  {'-'*45}")

    for epoch in range(cfg.epochs):
        # ---- Train ----
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"  Epoch {epoch+1}/{cfg.epochs}", leave=False)
        for images, dists, _ in pbar:
            images, dists = images.to(device), dists.to(device)
            optimizer.zero_grad()
            pred = model(images)
            loss = combined_loss(pred, dists)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        train_loss /= len(train_loader)

        # ---- Validate ----
        model.eval()
        val_loss = 0
        val_mae = 0
        score_weights = torch.arange(1, 11, device=device).float()
        with torch.no_grad():
            for images, dists, means in val_loader:
                images = images.to(device)
                dists = dists.to(device)
                means = means.to(device)
                pred = model(images)
                val_loss += combined_loss(pred, dists).item()
                pred_means = (pred * score_weights).sum(dim=1)
                val_mae += F.l1_loss(pred_means, means).item()

        val_loss /= len(val_loader)
        val_mae /= len(val_loader)
        scheduler.step()

        print(f"  {epoch+1:<8} {train_loss:<12.4f} {val_loss:<12.4f} {val_mae:<10.4f}")

        # ---- 保存最佳模型 ----
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), cfg.save_path)
            print(f"  -> Best model saved (val_loss={best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= cfg.patience:
                print(f"\n  Early stopping at epoch {epoch+1}")
                break

    print(f"\n  Training complete. Best val_loss: {best_val_loss:.4f}")

    # ---- 导出 ONNX ----
    print(f"  Exporting ONNX model...")
    model.load_state_dict(torch.load(cfg.save_path, map_location=device, weights_only=True))
    model.eval()

    dummy_input = torch.randn(1, 3, cfg.image_size, cfg.image_size, device=device)
    torch.onnx.export(
        model, dummy_input, str(cfg.onnx_path),
        input_names=["input"],
        output_names=["score_distribution"],
        dynamic_axes={"input": {0: "batch"}},
        opset_version=17,
    )
    print(f"  ONNX model saved: {cfg.onnx_path}")

    # ---- 验证 ONNX ----
    import onnxruntime as ort
    session = ort.InferenceSession(str(cfg.onnx_path), providers=["CPUExecutionProvider"])
    test_in = np.random.randn(1, 3, cfg.image_size, cfg.image_size).astype(np.float32)
    test_out = session.run(None, {"input": test_in})[0][0]
    est_score = sum((i + 1) * test_out[i] for i in range(10)) * 10
    print(f"  ONNX test: distribution={np.round(test_out, 3)}, estimated_score={est_score:.1f}/100")
    print(f"\n  Done! '{cfg.onnx_path.name}' is ready.")

    return model


# ============================================================================
# ONNX 导出（从已有 .pth 文件）
# ============================================================================

def export_onnx_only(pth_path, onnx_path, image_size=256):
    import onnxruntime as ort
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AestheticModel()
    model.load_state_dict(torch.load(pth_path, map_location=device))
    model.to(device).eval()
    dummy_input = torch.randn(1, 3, image_size, image_size, device=device)
    torch.onnx.export(
        model, dummy_input, str(onnx_path),
        input_names=["input"],
        output_names=["score_distribution"],
        dynamic_axes={"input": {0: "batch"}},
        opset_version=17,
    )
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    test = np.random.randn(1, 3, image_size, image_size).astype(np.float32)
    out = session.run(None, {"input": test})[0][0]
    score = sum((i + 1) * out[i] for i in range(10)) * 10
    print(f"  ONNX exported: {onnx_path}, test score: {score:.1f}/100")


# ============================================================================
# 下载 AVA 数据集辅助函数
# ============================================================================

def print_download_instructions():
    print("""
  ╔══════════════════════════════════════════════════════════╗
  ║           AVA 数据集下载指南                             ║
  ╠══════════════════════════════════════════════════════════╣
  ║                                                        ║
  ║  方式 1 — Kaggle（推荐）:                               ║
  ║    kaggle datasets download juliangenova/ava-dataset     ║
  ║                                                        ║
  ║  方式 2 — MEGA 网盘:                                    ║
  ║    https://github.com/imfing/ava_downloader              ║
  ║    (README 中有 MEGA 链接)                              ║
  ║                                                        ║
  ║  数据集大小: ~25GB (解压后)                             ║
  ║  解压后将 AVA.txt 和 ava_images/ 放到程序根目录即可       ║
  ║                                                        ║
  ╚══════════════════════════════════════════════════════════╝
    """)


# ============================================================================
# 主入口
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NIMA aesthetic model")
    parser.add_argument("--subset", type=int, default=0,
                        help="Train on N random images (0=all)")
    parser.add_argument("--onnx-only", type=str, default="",
                        help="Export existing .pth to .onnx, skip training")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override training epochs")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override batch size")
    args = parser.parse_args()

    cfg = Config()

    if args.subset:
        cfg.subset_size = args.subset
    if args.epochs:
        cfg.epochs = args.epochs
    if args.batch_size:
        cfg.batch_size = args.batch_size

    # ONNX 导出模式
    if args.onnx_only:
        export_onnx_only(args.onnx_only, cfg.onnx_path)
        sys.exit(0)

    # 检查数据集
    if not cfg.ava_txt_path.exists():
        print(f"\n  [ERROR] AVA.txt not found at: {cfg.ava_txt_path}")
        print_download_instructions()
        sys.exit(1)

    if not cfg.ava_images_dir.exists() or not any(cfg.ava_images_dir.iterdir()):
        print(f"\n  [ERROR] No images found in: {cfg.ava_images_dir}")
        print_download_instructions()
        sys.exit(1)

    # 安装 ONNX 依赖
    try:
        import onnxruntime
    except ImportError:
        print("  Installing onnxruntime...")
        os.system(f"{sys.executable} -m pip install onnxruntime onnx -q")

    # 训练
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cpu":
        conda_python = Path("C:/Users/yh/miniconda3/envs/photo-cull/python.exe")
        print(f"\n  {'='*60}")
        print(f"  [WARNING] 当前 Python 不支持 CUDA，将使用 CPU 训练（极慢！）")
        print(f"  当前: {sys.executable}")
        if conda_python.exists():
            print(f"  GPU 版本: {conda_python}")
            print(f"  请使用: train.bat")
        print(f"  {'='*60}")
        if not args.subset:
            print(f"\n  CPU 全量训练需 12+ 小时，按 Ctrl+C 中止...")
            try:
                import time
                time.sleep(5)
            except KeyboardInterrupt:
                sys.exit(0)

    train(cfg, device)
