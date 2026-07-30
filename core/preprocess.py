#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据加载与预处理模块。

功能:
    1. 加载 .npy 荧光成像序列 → torch.Tensor (CUDA)
    2. 归一化到 [0, 1]
    3. 时空去噪 (空间 Gaussian + 时间 median)
    4. 按相位 bin 计算平均帧 (高 SNR)
    5. 选取参考帧 (θ≈0, 舒张末期)

使用方法:
    python preprocess.py
    from preprocess import load_and_preprocess
"""

import numpy as np
from pathlib import Path

import torch
import torch.nn.functional as F


def _gaussian_kernel_2d(kernel_size: int, sigma: float, device: torch.device) -> torch.Tensor:
    """生成 2D Gaussian 卷积核。"""
    ax = torch.arange(kernel_size, device=device, dtype=torch.float32) - (kernel_size - 1) / 2.0
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, kernel_size, kernel_size)


def _temporal_median_filter(data: torch.Tensor, window: int = 5) -> torch.Tensor:
    """
    时间维度 median filter。

    参数
    ----------
    data : torch.Tensor, shape (N, H, W)
    window : int
        滑动窗口大小 (奇数)

    返回
    -------
    filtered : torch.Tensor, shape (N, H, W)
    """
    if window % 2 == 0:
        window += 1
    pad = window // 2
    # pad 时间维度
    padded = F.pad(data.unsqueeze(0), (0, 0, 0, 0, pad, pad), mode="replicate").squeeze(0)
    # unfold 时间维度
    unfolded = padded.unfold(0, window, 1)  # (N, H, W, window)
    filtered = unfolded.median(dim=-1).values  # (N, H, W)
    return filtered


def load_and_preprocess(
    npy_path: str = "102843_C1_R1_T1.npy",
    bin_assignments: np.ndarray = None,
    n_bins: int = 50,
    spatial_sigma: float = 1.0,
    temporal_window: int = 5,
    ref_bin_range: int = 3,
    device: str = "cuda",
) -> dict:
    """
    加载并预处理荧光成像数据。

    参数
    ----------
    npy_path : str
        荧光成像序列 .npy 文件路径
    bin_assignments : np.ndarray or None
        每帧的相位 bin 索引 (来自 ecg_phase.py)。
        如果为 None, 跳过分箱平均
    n_bins : int
        相位 bin 数量
    spatial_sigma : float
        空间 Gaussian 平滑的 sigma (像素)
    temporal_window : int
        时间 median filter 窗口 (帧)
    ref_bin_range : int
        取 θ≈0 附近几个 bin 的平均作为参考帧
    device : str
        "cuda" 或 "cpu"

    返回
    -------
    result : dict
        - data_raw: torch.Tensor (N, H, W) — 原始数据 (已归一化)
        - data_denoised: torch.Tensor (N, H, W) — 去噪后数据
        - bin_images: torch.Tensor (n_bins, H, W) — 每 bin 平均帧
        - ref_image: torch.Tensor (H, W) — 参考帧 (舒张末期)
        - ref_bin_indices: list — 用于参考帧的 bin 索引
        - norm_min, norm_max: float — 归一化参数
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"[预处理] 使用设备: {device}")

    # ---- Step 1: 加载 .npy ----
    print(f"[预处理] 加载 {npy_path}...")
    data_np = np.load(npy_path)  # (N, H, W) uint16
    print(f"  原始数据: shape={data_np.shape}, dtype={data_np.dtype}")
    print(f"  值范围: [{data_np.min()}, {data_np.max()}]")

    # ---- Step 2: 归一化到 [0, 1] ----
    norm_min = float(data_np.min())
    norm_max = float(data_np.max())
    data_norm = (data_np.astype(np.float32) - norm_min) / (norm_max - norm_min + 1e-8)
    data_raw = torch.from_numpy(data_norm).to(device)
    N, H, W = data_raw.shape
    print(f"  归一化完成, GPU tensor: {data_raw.shape}")

    # ---- Step 3: 时空去噪 ----
    print(f"[预处理] 时空去噪 (σ_spatial={spatial_sigma}, t_window={temporal_window})...")

    # 3a. 空间 Gaussian 平滑
    kernel = _gaussian_kernel_2d(kernel_size=int(4 * spatial_sigma + 1) | 1,
                                 sigma=spatial_sigma, device=device)
    # 逐帧卷积 (用 group conv 绕开 batch 维度)
    data_smoothed = F.conv2d(
        data_raw.view(N, 1, H, W), kernel, padding="same"
    ).squeeze(1)  # (N, H, W)

    # 3b. 时间 median filter
    data_denoised = _temporal_median_filter(data_smoothed, window=temporal_window)

    print(f"  去噪完成")

    # ---- Step 4: 按相位 bin 计算平均帧 ----
    result = {
        "data_raw": data_raw,
        "data_denoised": data_denoised,
        "norm_min": norm_min,
        "norm_max": norm_max,
    }

    if bin_assignments is not None:
        bin_imgs_list = []
        for b in range(n_bins):
            mask = bin_assignments == b
            if mask.sum() > 0:
                bin_avg = data_denoised[torch.from_numpy(mask).to(device)].mean(dim=0)
            else:
                # 空 bin: 用相邻 bin 插值
                bin_avg = torch.zeros(H, W, device=device)
            bin_imgs_list.append(bin_avg)

        bin_images = torch.stack(bin_imgs_list, dim=0)  # (n_bins, H, W)
        result["bin_images"] = bin_images

        # 标记空 bin
        empty_bins = [b for b in range(n_bins) if (bin_assignments == b).sum() == 0]
        if empty_bins:
            # 用最近邻填充空 bin
            for b in empty_bins:
                for d in range(1, n_bins):
                    nb = (b + d) % n_bins
                    if (bin_assignments == nb).sum() > 0:
                        bin_images[b] = bin_images[nb].clone()
                        break
            print(f"  填充了 {len(empty_bins)} 个空 bin")

        print(f"  相位 bin 平均帧: {bin_images.shape}")

    # ---- Step 5: 选取参考帧 (θ≈0, 舒张末期) ----
    # θ≈0 对应 bin 0 及相邻几个 bin
    if bin_assignments is not None:
        ref_indices = []
        for offset in range(ref_bin_range):
            ref_indices.append(offset % n_bins)
            if offset > 0:
                ref_indices.append((-offset) % n_bins)
        ref_indices = sorted(set(ref_indices))
        ref_image = bin_images[ref_indices].mean(dim=0)
        result["ref_image"] = ref_image
        result["ref_bin_indices"] = ref_indices
        print(f"  参考帧: 使用 bin {ref_indices} (θ≈0 舒张末期), "
              f"shape={ref_image.shape}")
    else:
        # 无相位信息时, 用前几帧平均
        ref_image = data_denoised[:5].mean(dim=0)
        result["ref_image"] = ref_image
        result["ref_bin_indices"] = [0, 1, 2, 3, 4]
        print(f"  参考帧: 使用前 5 帧平均 (无相位信息)")

    return result


def save_preprocessed(result: dict, output_dir: str = "outputs") -> None:
    """保存预处理结果。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ref_img = result["ref_image"].cpu().numpy()
    np.save(out / "ref_image.npy", ref_img)

    # 保存参考帧为图像
    import cv2
    ref_vis = ((ref_img - ref_img.min()) / (ref_img.max() - ref_img.min() + 1e-8) * 255)
    ref_vis = ref_vis.astype(np.uint8)
    cv2.imwrite(str(out / "reference_frame.png"), ref_vis)

    if "bin_images" in result:
        np.save(out / "bin_images.npy", result["bin_images"].cpu().numpy())

    print(f"[保存] 预处理结果已保存到 {out}/")


if __name__ == "__main__":
    import sys
    # 如果没有相位数据, 先运行 ecg_phase
    try:
        bin_assignments = np.load("outputs/bin_assignments.npy")
        print(f"加载已有相位分箱: {len(bin_assignments)} 帧, "
              f"{len(np.unique(bin_assignments))} bins")
    except FileNotFoundError:
        print("[!] 未找到 outputs/bin_assignments.npy, 请先运行 ecg_phase.py")
        print("    将使用无相位模式继续...")
        bin_assignments = None

    result = load_and_preprocess(
        npy_path="102843_C1_R1_T1.npy",
        bin_assignments=bin_assignments,
        n_bins=50,
        spatial_sigma=1.0,
        temporal_window=5,
    )
    save_preprocessed(result, "outputs")

    # 打印统计
    d = result["data_denoised"]
    print(f"\n[OK] 预处理完成!")
    print(f"  数据: {d.shape}, 范围 [{d.min().item():.4f}, {d.max().item():.4f}]")
    print(f"  参考帧范围: [{result['ref_image'].min().item():.4f}, "
          f"{result['ref_image'].max().item():.4f}]")
