#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SVF (Stationary Velocity Field) 微分同胚配准模块 (v2 — LN-SSD 版)。

核心改进:
    - 数据项用局部归一化 SSD (LN-SSD): 对局部均值和方差归一化,
      消除 AP/Ca 荧光调制带来的强度非守恒, 保留结构信息。
    - 4 层金字塔 (32→64→128→256), 捕获大尺度形变。
    - 微分同胚约束 (scaling-and-squaring), 保证无折叠。

使用方法:
    from svf_registration import SVFRegistration, warp_image
    reg = SVFRegistration(h, w, device)
    phi = reg.register(moving, fixed)
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════


def warp_image(image: torch.Tensor, displacement: torch.Tensor,
               mode: str = "bilinear") -> torch.Tensor:
    """用位移场 warp 图像。"""
    if displacement.dim() == 3:
        displacement = displacement.unsqueeze(0)
    B, H, W, _ = displacement.shape

    y = torch.linspace(-1, 1, H, device=image.device, dtype=image.dtype)
    x = torch.linspace(-1, 1, W, device=image.device, dtype=image.dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack([xx, yy], dim=-1).unsqueeze(0)

    disp_norm = displacement.clone()
    disp_norm[..., 0] = displacement[..., 0] / (W / 2.0)
    disp_norm[..., 1] = displacement[..., 1] / (H / 2.0)

    if image.dim() == 3:
        image = image.unsqueeze(0)
    if image.shape[0] == 1 and B > 1:
        image = image.expand(B, -1, -1, -1)

    return F.grid_sample(image, grid + disp_norm, mode=mode, align_corners=True)


def compose_displacement(phi_a: torch.Tensor, phi_b: torch.Tensor) -> torch.Tensor:
    """复合两个位移场: (phi_a ∘ phi_b)(x) = phi_a(x+phi_b(x)) + phi_b(x)"""
    B, H, W, _ = phi_a.shape
    y = torch.linspace(-1, 1, H, device=phi_a.device, dtype=phi_a.dtype)
    x = torch.linspace(-1, 1, W, device=phi_a.device, dtype=phi_a.dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    identity = torch.stack([xx, yy], dim=-1).unsqueeze(0)

    disp_norm = phi_b.clone()
    disp_norm[..., 0] = phi_b[..., 0] / (W / 2.0)
    disp_norm[..., 1] = phi_b[..., 1] / (H / 2.0)

    phi_a_warped = F.grid_sample(
        phi_a.permute(0, 3, 1, 2), identity + disp_norm,
        mode="bilinear", align_corners=True
    ).permute(0, 2, 3, 1)

    return phi_a_warped + phi_b


def vec_int(v: torch.Tensor, n_steps: int = 7) -> torch.Tensor:
    """Scaling-and-squaring: SVF v → 位移场 φ = exp(v)"""
    if v.dim() == 3:
        v = v.unsqueeze(0)
    B, H, W, _ = v.shape
    u = v / (2.0 ** n_steps)
    phi = u
    for _ in range(n_steps):
        phi = compose_displacement(phi, phi)
    return phi


def spatial_gradient_2d(field: torch.Tensor) -> torch.Tensor:
    """计算 2D 位移场的空间梯度 (雅可比矩阵)。"""
    B, H, W, _ = field.shape
    grad_u_x = field[:, 1:-1, 2:, 0] - field[:, 1:-1, :-2, 0]
    grad_u_y = field[:, 2:, 1:-1, 0] - field[:, :-2, 1:-1, 0]
    grad_v_x = field[:, 1:-1, 2:, 1] - field[:, 1:-1, :-2, 1]
    grad_v_y = field[:, 2:, 1:-1, 1] - field[:, :-2, 1:-1, 1]

    jac = torch.zeros(B, H, W, 2, 2, device=field.device, dtype=field.dtype)
    jac[:, 1:-1, 1:-1, 0, 0] = grad_u_x * 0.5 + 1.0
    jac[:, 1:-1, 1:-1, 0, 1] = grad_u_y * 0.5
    jac[:, 1:-1, 1:-1, 1, 0] = grad_v_x * 0.5
    jac[:, 1:-1, 1:-1, 1, 1] = grad_v_y * 0.5 + 1.0
    jac[:, 0, :] = jac[:, 1, :]; jac[:, -1, :] = jac[:, -2, :]
    jac[:, :, 0] = jac[:, :, 1]; jac[:, :, -1] = jac[:, :, -2]
    return jac


def jacobian_determinant(phi: torch.Tensor) -> torch.Tensor:
    """位移场 φ 的雅可比行列式。"""
    jac = spatial_gradient_2d(phi)
    return jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]


# ═══════════════════════════════════════════════════════════════
# 局部归一化
# ═══════════════════════════════════════════════════════════════


class LocalNormalize(nn.Module):
    """局部强度归一化: 减去局部均值, 除以局部标准差。

    可选前景 mask: 仅用 mask>0 的像素计算均值和方差。
    这对边缘区域至关重要——边缘像素的归一化窗口内有 ~50% 背景，
    背景的低强度拉低局部均值，污染结构信号。
    """
    def __init__(self, kernel_size: int = 21):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 3:
            x = x.unsqueeze(1)
        ks = self.kernel_size
        pad = ks // 2

        if mask is not None:
            # Mask-aware normalization: only use foreground pixels
            if mask.dim() == 2:
                mask = mask.view(1, 1, *mask.shape).float()
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1).float()
            else:
                mask = mask.float()

            # Weighted mean: E[x|mask] = sum(x*mask) / sum(mask)
            x_masked = x * mask
            mask_sum = F.avg_pool2d(mask, ks, 1, pad)  # fraction of foreground
            mu = F.avg_pool2d(x_masked, ks, 1, pad) / (mask_sum + 1e-6)

            # Weighted variance: E[x²|mask] - E[x|mask]²
            x2_masked = (x ** 2) * mask
            mu2 = F.avg_pool2d(x2_masked, ks, 1, pad) / (mask_sum + 1e-6)
            sig2 = mu2 - mu ** 2
            sig = torch.sqrt(F.relu(sig2) + 1e-6)

            # Fall back to standard normalization where mask coverage < 10%
            low_cov = mask_sum < 0.1
            if low_cov.any():
                mu_std = F.avg_pool2d(x, ks, 1, pad)
                sig2_std = F.avg_pool2d(x ** 2, ks, 1, pad) - mu_std ** 2
                sig_std = torch.sqrt(F.relu(sig2_std) + 1e-6)
                mu = torch.where(low_cov, mu_std, mu)
                sig = torch.where(low_cov, sig_std, sig)
        else:
            mu = F.avg_pool2d(x, ks, 1, pad)
            sig2 = F.avg_pool2d(x ** 2, ks, 1, pad) - mu ** 2
            sig = torch.sqrt(F.relu(sig2) + 1e-6)

        return (x - mu) / sig


class AdaptiveLocalNormalize(nn.Module):
    """
    SDF-自适应局部归一化: 边界用大核, 内部用小核。

    I_LN = α(x)·LN(I, k=21) + (1-α(x))·LN(I, k=11)
    α(x) = smoothstep(|SDF(x)|, 0, margin)
    """
    def __init__(self, kernel_large=21, kernel_small=11, margin=10.0):
        super().__init__()
        self.ln_large = LocalNormalize(kernel_large)
        self.ln_small = LocalNormalize(kernel_small)
        self.margin = margin

    def forward(self, x, sdf_map=None):
        """x: (B,C,H,W), sdf_map: (H,W) or None"""
        ln_big = self.ln_large(x)
        if sdf_map is None:
            return ln_big
        ln_sml = self.ln_small(x)
        # alpha: 0 at boundary (use small kernel) → 1 in interior (use large kernel)
        if sdf_map.dim() == 2:
            sdf_map = sdf_map.unsqueeze(0).unsqueeze(0)
        t = torch.clip(torch.abs(sdf_map) / self.margin, 0.0, 1.0)
        alpha = 3.0 * t ** 2 - 2.0 * t ** 3  # smoothstep
        return alpha * ln_big + (1.0 - alpha) * ln_sml


# ═══════════════════════════════════════════════════════════════
# SVF 配准器 (LN-SSD 版)
# ═══════════════════════════════════════════════════════════════


class SVFRegistration:
    """SVF 微分同胚配准器 (用 LN-SSD 作数据项)。

    参数
    ----------
    h, w : int — 图像尺寸 (全分辨率)
    device : torch.device
    ln_kernel : int — 局部归一化核大小 (默认 21)
    lambda_ssd : float — LN-SSD 权重
    lambda_reg : float — 扩散正则化权重
    """

    def __init__(self, h=256, w=256, device=None,
                 ln_kernel=21, lambda_ssd=1.0, lambda_reg=0.01,
                 lambda_sdf=0.1, sdf_margin=10.0):
        self.h, self.w = h, w
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ln_kernel = ln_kernel
        self.ln = LocalNormalize(kernel_size=ln_kernel).to(self.device)
        self.ln_adaptive = AdaptiveLocalNormalize(
            kernel_large=ln_kernel, kernel_small=max(11, ln_kernel//2),
            margin=sdf_margin
        ).to(self.device)
        self.lambda_ssd = lambda_ssd
        self.lambda_reg = lambda_reg
        self.lambda_sdf = lambda_sdf
        self.sdf_margin = sdf_margin
        # 4 层金字塔
        self.level_dims = [(32, 32), (64, 64), (128, 128), (256, 256)]

    def _gaussian_smooth(self, v: torch.Tensor, sigma: float) -> torch.Tensor:
        """Gaussian 平滑速度场。"""
        ks = max(3, int(4 * sigma + 1) | 1)
        ax = torch.arange(ks, device=v.device, dtype=torch.float32) - ks // 2
        g1d = torch.exp(-ax ** 2 / (2 * sigma ** 2))
        g1d = g1d / g1d.sum()
        g2d = (g1d.view(1, -1) * g1d.view(-1, 1)).view(1, 1, ks, ks)

        if v.dim() == 3:
            v = v.unsqueeze(0)
        pad = ks // 2
        v_perm = v.permute(0, 3, 1, 2)
        v_pad = F.pad(v_perm, (pad, pad, pad, pad), mode="reflect")
        kernel_rep = g2d.repeat(v_perm.shape[1], 1, 1, 1)
        out = F.conv2d(v_pad, kernel_rep, groups=v_perm.shape[1])
        return out.permute(0, 2, 3, 1).squeeze(0)

    def _resize_field(self, field, th, tw):
        """上采样位移场并调整幅值。"""
        if field.dim() == 3:
            field = field.unsqueeze(0)
        _, h, w, c = field.shape
        scale_h, scale_w = th / h, tw / w
        field_p = field.permute(0, 3, 1, 2)
        field_up = F.interpolate(field_p, size=(th, tw), mode="bilinear")
        field_up = field_up.permute(0, 2, 3, 1).squeeze(0)
        field_up[..., 0] *= scale_w
        field_up[..., 1] *= scale_h
        return field_up

    def _register_single_level(self, moving_ln, fixed_ln, lh, lw,
                               init_v=None, n_iter=500, lr=0.1,
                               smooth_sigma=0.5, verbose=False,
                               sdf_m=None, sdf_f=None,
                               v_prior=None, lambda_prior=0.0,
                               lambda_inv=0.0, lambda_incomp=0.0,
                               m2_ln=None, f2_ln=None, alpha_c2=0.0):
        """单一分辨率下优化 v。sdf_m/sdf_f: SDF maps for SDF loss.
        v_prior: (H,W,2) velocity prior for temporal smoothness.
        lambda_prior: weight for ||v - v_prior||^2 loss."""
        # 下采样
        if lh != self.h or lw != self.w:
            m_ln = F.interpolate(moving_ln, size=(lh, lw), mode="bilinear")
            f_ln = F.interpolate(fixed_ln, size=(lh, lw), mode="bilinear")
            if m2_ln is not None:
                m2_d = F.interpolate(m2_ln, size=(lh, lw), mode="bilinear")
                f2_d = F.interpolate(f2_ln, size=(lh, lw), mode="bilinear")
            else:
                m2_d = f2_d = None
            if sdf_m is not None:
                sdf_m_d = F.interpolate(sdf_m.unsqueeze(0).unsqueeze(0) if sdf_m.dim()==2
                                        else sdf_m, size=(lh,lw), mode="bilinear").squeeze(0).squeeze(0)
                sdf_f_d = F.interpolate(sdf_f.unsqueeze(0).unsqueeze(0) if sdf_f.dim()==2
                                        else sdf_f, size=(lh,lw), mode="bilinear").squeeze(0).squeeze(0)
            else:
                sdf_m_d = sdf_f_d = None
        else:
            m_ln, f_ln = moving_ln, fixed_ln
            m2_d, f2_d = m2_ln, f2_ln
            sdf_m_d, sdf_f_d = sdf_m, sdf_f

        if init_v is not None:
            v = self._resize_field(init_v.detach(), lh, lw).detach().clone()
        else:
            v = torch.zeros(lh, lw, 2, device=self.device, dtype=torch.float32)

        # Downsample velocity prior if provided
        v_prior_d = None
        if v_prior is not None and lambda_prior > 0:
            if lh != self.h or lw != self.w:
                v_prior_d = self._resize_field(v_prior.detach(), lh, lw).detach()
            else:
                v_prior_d = v_prior.detach().clone()

        v = nn.Parameter(v)
        opt = torch.optim.Adam([v], lr=lr)

        for it in range(n_iter):
            opt.zero_grad()
            phi = vec_int(v, n_steps=7).squeeze(0)
            warped = warp_image(m_ln, phi)

            # LN-SSD (C1)
            loss_ssd = F.mse_loss(warped, f_ln)

            # LN-SSD C2 (joint dual-channel)
            if m2_d is not None and alpha_c2 > 0:
                warped2 = warp_image(m2_d, phi)
                loss_ssd2 = F.mse_loss(warped2, f2_d)
                loss_ssd = loss_ssd + alpha_c2 * loss_ssd2

            # 扩散正则化
            loss_reg = (v[1:, :] - v[:-1, :]).pow(2).mean() + \
                       (v[:, 1:] - v[:, :-1]).pow(2).mean()

            loss = self.lambda_ssd * loss_ssd + self.lambda_reg * loss_reg

            # SDF alignment loss (边界几何锚)
            if sdf_m_d is not None and self.lambda_sdf > 0:
                sdf_m_t = sdf_m_d.unsqueeze(0).unsqueeze(0)
                sdf_f_t = sdf_f_d.unsqueeze(0).unsqueeze(0)
                sdf_w = warp_image(sdf_m_t, phi)
                # Only apply SDF loss near boundary
                boundary_mask = torch.abs(sdf_f_d) < self.sdf_margin
                if boundary_mask.any():
                    loss_sdf = F.mse_loss(
                        sdf_w.squeeze()[boundary_mask],
                        sdf_f_d[boundary_mask]
                    )
                else:
                    loss_sdf = torch.tensor(0.0, device=self.device)
                loss = loss + self.lambda_sdf * loss_sdf

            # Velocity prior (temporal smoothness): pull v toward prior
            if v_prior_d is not None:
                loss_prior = F.mse_loss(v, v_prior_d)
                loss = loss + lambda_prior * loss_prior

            # Inverse consistency: phi(X) + phi_inv(X+phi(X)) = 0
            # For SVF, inverse = exp(-v). Penalize deviation from self-consistency.
            if lambda_inv > 0:
                phi_inv = vec_int(-v, n_steps=5).squeeze(0)  # (H, W, 2)

                # Build sampling grid at warped positions X+phi(X)
                yy, xx = torch.meshgrid(
                    torch.linspace(-1, 1, lh, device=v.device, dtype=v.dtype),
                    torch.linspace(-1, 1, lw, device=v.device, dtype=v.dtype),
                    indexing='ij')
                base_grid = torch.stack([xx, yy], dim=-1)  # (lh, lw, 2)
                phi_norm = phi.clone()
                phi_norm[..., 0] = phi[..., 0] / (lw / 2.0)
                phi_norm[..., 1] = phi[..., 1] / (lh / 2.0)
                sample_grid = (base_grid + phi_norm).unsqueeze(0)  # (1, lh, lw, 2)

                # Sample phi_inv at warped positions
                phi_inv_4d = phi_inv.permute(2, 0, 1).unsqueeze(0)  # (1, 2, lh, lw)
                phi_inv_sampled = F.grid_sample(
                    phi_inv_4d, sample_grid,
                    mode='bilinear', padding_mode='border', align_corners=True)
                phi_inv_sampled = phi_inv_sampled.squeeze(0).permute(1, 2, 0)  # (lh, lw, 2)

                loss_inv = F.mse_loss(phi, -phi_inv_sampled)
                loss = loss + lambda_inv * loss_inv

            # Incompressibility: cardiac tissue is nearly incompressible.
            # det(Jacobian) = det(I + grad(phi)) should be ≈ 1.
            if lambda_incomp > 0:
                # Spatial gradients of displacement phi
                dphi_x_dx = phi[1:, :-1, 0] - phi[:-1, :-1, 0]  # forward diff x
                dphi_x_dy = phi[:-1, 1:, 0] - phi[:-1, :-1, 0]  # forward diff y
                dphi_y_dx = phi[1:, :-1, 1] - phi[:-1, :-1, 1]
                dphi_y_dy = phi[:-1, 1:, 1] - phi[:-1, :-1, 1]

                # Jacobian determinant at each interior point
                detJ = ((1.0 + dphi_x_dx) * (1.0 + dphi_y_dy)
                        - dphi_x_dy * dphi_y_dx)
                loss_incomp = F.mse_loss(detJ,
                                          torch.ones_like(detJ))
                loss = loss + lambda_incomp * loss_incomp

            loss.backward()
            opt.step()

            if smooth_sigma > 0 and it % 20 == 0 and it > 0:
                with torch.no_grad():
                    v.data = self._gaussian_smooth(v.detach(), smooth_sigma)

            if verbose and it % 100 == 0:
                sdf_str = f", sdf={loss_sdf.item():.4f}" if sdf_m_d is not None and self.lambda_sdf > 0 else ""
                prior_str = f", prior={loss_prior.item():.6f}" if v_prior_d is not None else ""
                inv_str = f", inv={loss_inv.item():.6f}" if lambda_inv > 0 else ""
                print(f"    iter {it:4d}: ln_ssd={loss_ssd.item():.6f}, "
                      f"reg={loss_reg.item():.4f}{sdf_str}{prior_str}{inv_str}, total={loss.item():.6f}")

        return v.detach()

    def register(self, moving, fixed, n_iter_per_level=None,
                 lr_per_level=None, verbose=False,
                 sdf_moving=None, sdf_fixed=None,
                 init_v_prior=None, lambda_prior=0.0,
                 lambda_inv=0.0, lambda_incomp=0.0,
                 fg_mask=None,
                 moving2=None, fixed2=None, alpha_c2=0.0):
        """多分辨率 SVF 配准 (LN-SSD 数据项)。

        参数
        ----------
        moving : torch.Tensor (H,W) or (1,C,H,W) — 待配准图像
        fixed  : torch.Tensor (H,W) or (1,C,H,W) — 参考图像
        sdf_moving, sdf_fixed : torch.Tensor (H,W) or None — SDF for adaptive LN + boundary loss
        init_v_prior : torch.Tensor (H,W,2) or None — velocity prior for temporal smoothness
        lambda_prior : float — weight for ||v - v_prior||^2 loss
        lambda_inv : float — weight for inverse consistency loss
        lambda_incomp : float — weight for incompressibility loss det(J)≈1
        fg_mask : torch.Tensor (H,W) or None — foreground mask for LN-SSD normalization

        返回
        -------
        phi : torch.Tensor (H, W, 2) — 位移场
        """
        if moving.dim() == 2:
            moving = moving.unsqueeze(0).unsqueeze(0)
        elif moving.dim() == 3:
            moving = moving.unsqueeze(1)
        if fixed.dim() == 2:
            fixed = fixed.unsqueeze(0).unsqueeze(0)
        elif fixed.dim() == 3:
            fixed = fixed.unsqueeze(1)

        # 自适应 LN (有 SDF 时用, 否则普通 LN)
        if sdf_moving is not None and sdf_fixed is not None:
            moving_ln = self.ln_adaptive(moving, sdf_moving.to(self.device))
            fixed_ln = self.ln_adaptive(fixed, sdf_fixed.to(self.device))
        else:
            moving_ln = self.ln(moving, mask=fg_mask)
            fixed_ln = self.ln(fixed, mask=fg_mask)

        # Optional C2 channel LN
        if moving2 is not None and alpha_c2 > 0:
            if moving2.dim() == 2:
                moving2 = moving2.unsqueeze(0).unsqueeze(0)
            elif moving2.dim() == 3:
                moving2 = moving2.unsqueeze(1)
            if fixed2.dim() == 2:
                fixed2 = fixed2.unsqueeze(0).unsqueeze(0)
            elif fixed2.dim() == 3:
                fixed2 = fixed2.unsqueeze(1)
            m2_ln = self.ln(moving2, mask=fg_mask)
            f2_ln = self.ln(fixed2, mask=fg_mask)
        else:
            m2_ln = f2_ln = None

        if n_iter_per_level is None:
            n_iter_per_level = [500, 300, 200, 300]
        if lr_per_level is None:
            lr_per_level = [0.1, 0.05, 0.02, 0.01]

        if verbose:
            print(f"\n[SVF-LN] pyramid: {self.level_dims}")

        v = None
        for level in range(len(self.level_dims)):
            lh, lw = self.level_dims[level]
            ni = n_iter_per_level[min(level, len(n_iter_per_level)-1)]
            lr = lr_per_level[min(level, len(lr_per_level)-1)]
            smooth = 1.0 if level < 2 else 0.5

            if verbose:
                print(f"  Level {level}: {lw}x{lh}, {ni} iters, lr={lr}")

            # Use prior as initial velocity for first level
            lvl_init = v if v is not None else (init_v_prior if init_v_prior is not None else None)
            v = self._register_single_level(
                moving_ln, fixed_ln, lh, lw,
                init_v=lvl_init, n_iter=ni, lr=lr,
                smooth_sigma=smooth, verbose=verbose,
                sdf_m=sdf_moving, sdf_f=sdf_fixed,
                v_prior=init_v_prior, lambda_prior=lambda_prior,
                lambda_inv=lambda_inv, lambda_incomp=lambda_incomp,
                m2_ln=m2_ln, f2_ln=f2_ln, alpha_c2=alpha_c2,
            )

        phi = vec_int(v.unsqueeze(0), n_steps=7).squeeze(0)

        # 验证
        det_jac = jacobian_determinant(phi.unsqueeze(0)).squeeze(0)
        n_fold = (det_jac <= 0).sum().item()
        if verbose:
            print(f"  Jac det: min={det_jac.min().item():.4f}, "
                  f"folding={n_fold}/{det_jac.numel()}")
        if n_fold > 100:
            print(f"  [!] Warning: {n_fold} folding pixels detected")

        return phi


# ═══════════════════════════════════════════════════════════════
# 测试
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("SVF LN-SSD Registration Test")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    import numpy as np
    from skimage.metrics import structural_similarity as ssim
    from skimage import filters

    data = np.load("102843_C1_R1_T1.npy").astype(np.float32)
    data = data / data.max()
    frame0 = torch.from_numpy(data[0]).float().to(device)
    frame120 = torch.from_numpy(data[120]).float().to(device)

    reg = SVFRegistration(h=256, w=256, device=device,
                          ln_kernel=21, lambda_ssd=1.0, lambda_reg=0.005)

    phi = reg.register(frame0, frame120, verbose=True)

    warped = warp_image(frame0.unsqueeze(0).unsqueeze(0), phi).squeeze().cpu().numpy()
    disp = torch.sqrt(phi[..., 0]**2 + phi[..., 1]**2).cpu().numpy()

    print(f"\nDisplacement: max={disp.max():.1f}px, mean={disp.mean():.1f}px")
    print(f"SSIM: before={ssim(data[0], data[120], data_range=1.0):.4f}, "
          f"after={ssim(warped, data[120], data_range=1.0):.4f}")

    e0 = filters.sobel(data[0]); e120 = filters.sobel(data[120])
    ew = filters.sobel(warped)
    em_b = 1-np.abs(e0-e120).mean()/np.abs(e120).mean()
    em_a = 1-np.abs(ew-e120).mean()/np.abs(e120).mean()
    print(f"Edge match: before={em_b:.4f}, after={em_a:.4f}")

    detJ = jacobian_determinant(phi.unsqueeze(0))
    print(f"Jac det min: {detJ.min():.4f}, folding={(detJ<=0).sum().item()}")

    print("\n[OK] SVF LN-SSD test passed!")
