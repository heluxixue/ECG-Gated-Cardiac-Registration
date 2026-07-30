#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
心外膜轮廓分割模块。

从荧光图像中分割心脏轮廓, 计算有符号距离函数 (SDF),
用作配准的几何约束项 (免费的几何锚)。

原理:
    - 荧光图像: 黑背景 + 亮心脏组织
    - Li 阈值: 最小化交叉熵, 对小前景目标优于 Otsu
    - 保留最大连通域 = 心脏
    - SDF: 轮廓内负、外正, 用于配准时对齐轮廓

使用方法:
    python contour.py
    from contour import segment_epicardium, compute_sdf
"""

import numpy as np
from pathlib import Path
from scipy import ndimage

import cv2
from skimage import filters, measure, morphology


def segment_epicardium(
    image: np.ndarray,
    gaussian_sigma: float = 2.0,
    min_area: int = 500,
    close_radius: int = 7,
    fill_holes_area: int = 200,
) -> dict:
    """
    从荧光图像分割心外膜轮廓。

    参数
    ----------
    image : np.ndarray, shape (H, W), float32/float64
        荧光图像 (已归一化到 [0,1] 或原始 uint)
    gaussian_sigma : float
        阈值前的 Gaussian 平滑
    min_area : int
        去除小连通域的面积阈值
    close_radius : int
        形态学闭运算的 disk 半径
    fill_holes_area : int
        填充孔洞的面积阈值

    返回
    -------
    result : dict
        - mask: np.ndarray (H, W) bool — 心脏二值 mask
        - contour: np.ndarray (N_pts, 1, 2) — OpenCV 轮廓 (用于可视化)
        - centroid: tuple (cy, cx) — 轮廓质心
        - bbox: tuple (y, x, h, w) — 边界框 (OpenCV 格式)
        - area: int — 面积 (像素)
    """
    H, W = image.shape
    img = image.astype(np.float64)
    if img.max() > 1.0:
        img = img / img.max()

    # ---- Step 1: Gaussian 平滑 ----
    img_smooth = cv2.GaussianBlur(img, (0, 0), sigmaX=gaussian_sigma)

    # ---- Step 2: Li 阈值 (交叉熵最小化) ----
    try:
        thresh_val = filters.threshold_li(img_smooth)
    except Exception:
        # Li 有时在极端分布上失败, 回退到 Otsu × 0.5 (偏向亮区)
        thresh_otsu = filters.threshold_otsu(img_smooth)
        thresh_val = thresh_otsu * 0.5
        print(f"  [!] Li 阈值失败, 回退到 Otsu×0.5 = {thresh_val:.4f}")

    binary = img_smooth > thresh_val
    print(f"  阈值: Li = {thresh_val:.4f}, 前景比例: {binary.mean():.3%}")

    # ---- Step 3: 形态学后处理 ----
    # 闭运算 (先膨胀后腐蚀, 连接断开的组织)
    se_close = morphology.disk(close_radius)
    binary = morphology.binary_closing(binary, se_close)

    # 去除小物体
    binary = morphology.remove_small_objects(binary, min_size=min_area)

    # 填充孔洞
    binary = morphology.remove_small_holes(binary, area_threshold=fill_holes_area)

    # ---- Step 4: 保留最大连通域 ----
    labels = measure.label(binary, connectivity=2)
    if labels.max() == 0:
        raise RuntimeError("分割失败: 未找到任何前景区域")

    props = measure.regionprops(labels)
    largest = max(props, key=lambda r: r.area)
    mask = labels == largest.label

    area = int(largest.area)
    centroid = largest.centroid  # (row, col)
    bbox = largest.bbox  # (min_row, min_col, max_row, max_col)

    print(f"  心脏区域: 面积={area} px, 质心=({centroid[0]:.0f}, {centroid[1]:.0f})")
    print(f"  边界框: {bbox}")

    # ---- Step 5: 提取轮廓 ----
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(contours) == 0:
        raise RuntimeError("轮廓提取失败")
    contour = contours[0]  # 最大轮廓

    result = {
        "mask": mask,
        "contour": contour,
        "centroid": centroid,
        "bbox": bbox,
        "area": area,
        "threshold": thresh_val,
    }
    return result


def compute_sdf(mask: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    计算有符号距离函数 (Signed Distance Function)。

    参数
    ----------
    mask : np.ndarray (H, W) bool
        心脏二值 mask
    normalize : bool
        是否归一化到 [-1, 1]

    返回
    -------
    sdf : np.ndarray (H, W) float32
        有符号距离: 轮廓内为负, 轮廓外为正
    """
    mask_u8 = mask.astype(np.uint8)

    # 内部距离 (mask=1 → 到最近的 0 的距离)
    dist_in = cv2.distanceTransform(mask_u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # 外部距离 (mask=0 → 到最近的 1 的距离)
    dist_out = cv2.distanceTransform(1 - mask_u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    sdf = dist_out - dist_in  # 外正内负

    if normalize:
        max_abs = max(abs(sdf.min()), abs(sdf.max()))
        if max_abs > 0:
            sdf = sdf / max_abs

    return sdf.astype(np.float32)


def segment_multiframe(
    images: np.ndarray,
    ref_mask: np.ndarray = None,
    n_sample: int = 10,
    **kwargs,
) -> list:
    """
    对多帧进行分割, 验证时间一致性。

    参数
    ----------
    images : np.ndarray (N, H, W)
        图像序列
    ref_mask : np.ndarray or None
        参考帧 mask (如果提供, 其他帧将在其邻近搜索)
    n_sample : int
        均匀采样帧数

    返回
    -------
    results : list of dict
    """
    N = len(images)
    sample_idx = np.linspace(0, N - 1, n_sample, dtype=int)
    results = []
    for idx in sample_idx:
        try:
            r = segment_epicardium(images[idx], **kwargs)
            r["frame_index"] = int(idx)
            results.append(r)
        except Exception as e:
            print(f"  [!] 帧 {idx} 分割失败: {e}")
    return results


def save_contour_results(result: dict, output_dir: str = "outputs") -> None:
    """保存轮廓分割结果。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "contour_mask.npy", result["mask"])
    np.save(out / "contour_sdf.npy", compute_sdf(result["mask"], normalize=True))

    # 可视化: 原图 + 轮廓
    cv2.imwrite(str(out / "contour_mask.png"),
                result["mask"].astype(np.uint8) * 255)

    print(f"[保存] 轮廓结果已保存到 {out}/")


def visualize_contour(image: np.ndarray, contour_result: dict, output_dir: str = "outputs") -> None:
    """绘制叠加轮廓的可视化图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    sdf = compute_sdf(contour_result["mask"], normalize=True)
    img = image.astype(np.float64)
    if img.max() > 1.0:
        img = img / img.max()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 原图 + 轮廓
    ax = axes[0]
    ax.imshow(img, cmap="gray")
    contour = contour_result["contour"]
    ax.plot(contour[:, 0, 0], contour[:, 0, 1], "r-", linewidth=1.0)
    ax.set_title("Reference + Contour")
    ax.axis("off")

    # Mask
    ax = axes[1]
    ax.imshow(contour_result["mask"], cmap="gray")
    ax.set_title(f"Mask (area={contour_result['area']} px)")
    ax.axis("off")

    # SDF
    ax = axes[2]
    im = ax.imshow(sdf, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_title("Signed Distance Function")
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    fig.savefig(out / "contour_visualization.png", dpi=150)
    plt.close(fig)
    print(f"[保存] 轮廓可视化 -> {out / 'contour_visualization.png'}")


# ---- 命令行入口 ----
if __name__ == "__main__":
    print("=" * 60)
    print("心外膜轮廓分割")
    print("=" * 60)

    # 加载参考帧
    try:
        ref_img = np.load("outputs/ref_image.npy")
        print(f"加载参考帧: {ref_img.shape}")
    except FileNotFoundError:
        print("[!] 未找到 outputs/ref_image.npy, 请先运行 preprocess.py")
        print("    将使用原始数据第 0 帧作为替代...")
        data = np.load("102843_C1_R1_T1.npy")
        ref_img = data[0].astype(np.float32)
        ref_img = ref_img / ref_img.max()

    result = segment_epicardium(ref_img)
    save_contour_results(result, "outputs")
    visualize_contour(ref_img, result, "outputs")

    print("\n[OK] 轮廓分割完成!")
    print(f"  心脏面积: {result['area']} px")
    print(f"  质心: ({result['centroid'][0]:.0f}, {result['centroid'][1]:.0f})")
