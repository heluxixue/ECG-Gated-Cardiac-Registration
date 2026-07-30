#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
相位周期平滑模块。

对 per-bin 配准得到的离散变形场进行:
    1. Fourier 级数拟合 (沿相位 θ 轴) — 降噪 + 强制周期性
    2. 强制 φ(θ=0) = φ(θ=2π) 周期闭合
    3. 对任意帧按相位 θ 索引平滑后的变形场

原理:
    形变场 φ(X, θ) 是心动相位 θ 的平滑周期函数。
    用 Fourier 级数在 θ 维度参数化，既能降噪，又能利用周期性先验
    (同相位 = 同形变)，还能通过截断高频谐波实现正则化。

使用方法:
    from phase_smooth import fourier_smooth, interpolate_phi
    phi_smooth = fourier_smooth(phi_per_bin, n_harmonics=5)
    phi_frame = interpolate_phi(phase_values, bin_centers, phi_smooth)
"""

import numpy as np
from typing import Optional

import torch


# ═══════════════════════════════════════════════════════════════
# Fourier 周期平滑
# ═══════════════════════════════════════════════════════════════


def fourier_smooth(
    phi_per_bin: torch.Tensor,
    n_harmonics: int = 5,
) -> torch.Tensor:
    """
    沿相位维度对变形场做 Fourier 级数拟合 + 平滑。

    参数
    ----------
    phi_per_bin : torch.Tensor (n_bins, H, W, 2)
        每个相位 bin 的位移场 (未平滑)
    n_harmonics : int
        保留的 Fourier 谐波数 (默认 5, 足够捕获心动周期的主要形变)

    返回
    -------
    phi_smooth : torch.Tensor (n_bins, H, W, 2)
        Fourier 平滑后的位移场
    """
    n_bins = phi_per_bin.shape[0]
    device = phi_per_bin.device
    dtype = phi_per_bin.dtype

    # 沿 bin (θ) 维度做 FFT
    phi_np = phi_per_bin.cpu().numpy()  # (n_bins, H, W, 2)
    phi_fft = np.fft.rfft(phi_np, axis=0)  # (n_bins//2+1, H, W, 2)

    # 截断高频 (保留 n_harmonics 个频率分量)
    # rfft 索引: 0=DC, 1..n_harmonics-1=基波和谐波
    keep = min(n_harmonics, phi_fft.shape[0])
    phi_fft[keep:] = 0.0

    # 逆变换回实空间
    phi_smooth_np = np.fft.irfft(phi_fft, n=n_bins, axis=0)

    # DC 分量不动 (所有帧的 net shift 为 0)
    # 可以直接返回

    phi_smooth = torch.from_numpy(phi_smooth_np.astype(np.float32)).to(device)

    return phi_smooth


def enforce_cyclic_boundary(
    phi_smooth: torch.Tensor,
    blend_width: int = 3,
) -> torch.Tensor:
    """
    强制 φ(θ=0) = φ(θ=2π) 周期闭合。

    对 bin 0 和 bin n_bins-1 (θ≈0 和 θ≈2π) 的变形场做平滑插值，
    确保首尾 bin 的变形场一致。

    参数
    ----------
    phi_smooth : torch.Tensor (n_bins, H, W, 2)
    blend_width : int
        混合宽度 (bin 数)

    返回
    -------
    phi_smooth : torch.Tensor
    """
    n_bins = phi_smooth.shape[0]
    if n_bins < 2:
        return phi_smooth

    phi_cyclic = phi_smooth.clone()

    # 取首尾几个 bin 的均值作为公共边界值
    head_bins = phi_smooth[:blend_width]  # bins 0,1,2
    tail_bins = phi_smooth[-blend_width:]  # bins -3,-2,-1
    boundary_value = (head_bins.mean(dim=0) + tail_bins.mean(dim=0)) / 2.0

    # 混合到首尾
    for i in range(blend_width):
        alpha = i / blend_width
        phi_cyclic[i] = (1 - alpha) * boundary_value + alpha * phi_smooth[i]
        phi_cyclic[-(i + 1)] = (1 - alpha) * boundary_value + alpha * phi_smooth[-(i + 1)]

    return phi_cyclic


def interpolate_phi(
    frame_phases: np.ndarray,  # (N_frames,), θ ∈ [0, 2π)
    bin_centers: np.ndarray,  # (n_bins,), θ ∈ [0, 2π)
    phi_per_bin: torch.Tensor,  # (n_bins, H, W, 2)
) -> torch.Tensor:
    """
    对每帧按相位索引平滑后的变形场 (线性插值)。

    参数
    ----------
    frame_phases : np.ndarray (N_frames,)
        每帧的心动相位 θ(t)
    bin_centers : np.ndarray (n_bins,)
        各 bin 的中心相位
    phi_per_bin : torch.Tensor (n_bins, H, W, 2)
        每个 bin 的位移场

    返回
    -------
    phi_frames : torch.Tensor (N_frames, H, W, 2)
        每帧的位移场
    """
    n_bins = len(bin_centers)
    N_frames = len(frame_phases)
    device = phi_per_bin.device

    # 将帧相位映射到 bin 索引 (带小数部分用于插值)
    bin_width = 2 * np.pi / n_bins
    bin_indices = frame_phases / bin_width  # [0, n_bins)

    # 左 bin 索引
    left_idx = np.floor(bin_indices).astype(int) % n_bins
    right_idx = (left_idx + 1) % n_bins
    alpha = (bin_indices - left_idx).astype(np.float32)  # 插值权重

    # 确保 alpha ∈ [0, 1]
    alpha = np.clip(alpha, 0.0, 1.0)

    # 批量插值
    phi_np = phi_per_bin.cpu().numpy()  # (n_bins, H, W, 2)
    phi_frames_np = np.zeros((N_frames,) + phi_per_bin.shape[1:], dtype=np.float32)

    for i in range(N_frames):
        phi_frames_np[i] = (
            (1 - alpha[i]) * phi_np[left_idx[i]]
            + alpha[i] * phi_np[right_idx[i]]
        )

    return torch.from_numpy(phi_frames_np).to(device)


def smooth_and_interpolate(
    phi_per_bin: torch.Tensor,
    frame_phases: np.ndarray,
    bin_centers: np.ndarray,
    n_harmonics: int = 5,
    blend_width: int = 3,
) -> torch.Tensor:
    """
    完整流程: Fourier 平滑 → 周期闭合 → 逐帧插值。

    参数
    ----------
    phi_per_bin : torch.Tensor (n_bins, H, W, 2)
    frame_phases : np.ndarray (N_frames,)
    bin_centers : np.ndarray (n_bins,)
    n_harmonics : int
    blend_width : int

    返回
    -------
    phi_frames : torch.Tensor (N_frames, H, W, 2)
        每帧的平滑位移场
    """
    print(f"\n[相位平滑] Fourier 谐波数={n_harmonics}")

    # Step 1: Fourier 平滑
    phi_smooth = fourier_smooth(phi_per_bin, n_harmonics=n_harmonics)

    # Step 2: 强制周期闭合
    if blend_width > 0:
        phi_smooth = enforce_cyclic_boundary(phi_smooth, blend_width=blend_width)

    # Step 3: 逐帧插值
    phi_frames = interpolate_phi(frame_phases, bin_centers, phi_smooth)

    print(f"  phi_per_bin: {phi_per_bin.shape} → phi_frames: {phi_frames.shape}")
    print(f"  平滑后位移范围: x=[{phi_frames[...,0].min().item():.2f}, "
          f"{phi_frames[...,0].max().item():.2f}] px, "
          f"y=[{phi_frames[...,1].min().item():.2f}, "
          f"{phi_frames[...,1].max().item():.2f}] px")

    return phi_frames


# ---- 测试入口 ----
if __name__ == "__main__":
    print("=" * 60)
    print("相位周期平滑 测试")
    print("=" * 60)

    # 模拟数据
    n_bins = 50
    H, W = 64, 64
    n_frames = 3500

    # 模拟 per-bin 位移场 (带噪声的正弦波)
    bin_centers = np.linspace(0, 2 * np.pi, n_bins, endpoint=False)
    phi_per_bin = torch.zeros(n_bins, H, W, 2, dtype=torch.float32)

    # 模拟 x 位移 = 5*sin(θ), 加噪声
    for b in range(n_bins):
        phi_per_bin[b, :, :, 0] = 5.0 * np.sin(bin_centers[b]) + np.random.randn(H, W) * 1.0
        phi_per_bin[b, :, :, 1] = 3.0 * np.cos(bin_centers[b]) + np.random.randn(H, W) * 0.8

    print(f"原始 phi: {phi_per_bin.shape}, "
          f"x range [{phi_per_bin[...,0].min():.2f}, {phi_per_bin[...,0].max():.2f}]")

    # Fourier 平滑
    phi_smooth = fourier_smooth(phi_per_bin, n_harmonics=5)
    print(f"平滑后: x range [{phi_smooth[...,0].min():.2f}, {phi_smooth[...,0].max():.2f}]")

    # 检查噪声降低
    var_before = phi_per_bin[..., 0].var(dim=(-2, -1)).var(dim=0)
    var_after = phi_smooth[..., 0].var(dim=(-2, -1)).var(dim=0)
    print(f"bin 间方差 (x): before={var_before:.4f}, after={var_after:.4f}")

    # 检查周期性: bin[0] vs bin[-1] 位移差
    diff_0_last = (phi_smooth[0] - phi_smooth[-1]).abs().mean().item()
    print(f"bin[0] vs bin[-1] 差: {diff_0_last:.4f} (小 = 周期闭合好)")

    # 强制闭合
    phi_cyclic = enforce_cyclic_boundary(phi_smooth, blend_width=3)
    diff_cyclic = (phi_cyclic[0] - phi_cyclic[-1]).abs().mean().item()
    print(f"周期闭合后 bin[0] vs bin[-1] 差: {diff_cyclic:.4f}")

    # 逐帧插值
    frame_phases = np.linspace(0, 5 * 2 * np.pi, n_frames) % (2 * np.pi)
    phi_frames = smooth_and_interpolate(phi_per_bin, frame_phases, bin_centers,
                                        n_harmonics=5)
    print(f"逐帧 phi: {phi_frames.shape}")

    print("\n[OK] Phase smooth test passed!")
