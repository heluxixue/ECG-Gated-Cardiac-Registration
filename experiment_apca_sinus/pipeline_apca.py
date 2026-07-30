"""Complete dual-channel registration pipeline for AP+Ca dual-dye data.

Steps:
  1. ECG phase extraction (from APCA/ecg.csv)
  2. Preprocessing (C1 AP + C2 Ca, same pipeline)
  3. Contour segmentation (from C1, shared between channels)
  4. Pass 1: V8 per-bin SVF registration (C1 only, for initialization)
  5. Pass 2: Dual-channel joint registration with per-pixel prior
  6. PhaseMedian cleaning
  7. Comparison video

Usage:
    cd APCA
    python pipeline_apca.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'))

import numpy as np
import torch, cv2, time, csv
from pathlib import Path
from scipy.ndimage import gaussian_filter, median_filter as median_filt
from scipy.ndimage import gaussian_filter as gf_spatial
from scipy.interpolate import interp1d

# ---- Paths ----
DATA_DIR = Path('.')
C1_PATH = DATA_DIR / '111602_C1_R1_T1.npy'
C2_PATH = DATA_DIR / '111602_C2_R1_T1.npy'
ECG_PATH = DATA_DIR / 'ecg.csv'
OUT = DATA_DIR / 'outputs'
OUT.mkdir(exist_ok=True)

device = torch.device('cuda')

print("=" * 60)
print("AP+Ca Dual-Channel Registration Pipeline")
print("=" * 60)

# ====================================================================
# STEP 1: ECG Phase Extraction
# ====================================================================
print("\n[Step 1] ECG phase extraction...")

# Load aligned ECG
ecg_vals = []
with open(ECG_PATH, 'r') as f:
    reader = csv.reader(f); next(reader)
    for row in reader:
        if row: ecg_vals.append(float(row[1]))
ecg = np.array(ecg_vals, dtype=np.float64)
N_frames = len(ecg)
print(f'  ECG: {N_frames} frames')

# R-peak detection
from scipy.signal import find_peaks
rpeak_frames, _ = find_peaks(ecg, prominence=3.0, distance=int(700*0.12))
n_cycles = len(rpeak_frames) - 1
rr = np.diff(rpeak_frames) / 700.0
print(f'  R-peaks: {len(rpeak_frames)}, cycles: {n_cycles}, '
      f'HR: {60/np.mean(rr):.1f} bpm, RR: {np.mean(rr)*1000:.0f}ms')

# Phase computation
phase = np.zeros(N_frames)
for i in range(n_cycles):
    r0, r1 = rpeak_frames[i], rpeak_frames[i+1]
    phase[r0:r1] = np.linspace(0, 2*np.pi, r1-r0, endpoint=False)
if rpeak_frames[-1] < N_frames:
    L = rpeak_frames[-1] - rpeak_frames[-2]
    phase[rpeak_frames[-1]:] = np.linspace(0, 2*np.pi, L, endpoint=False)[:N_frames-rpeak_frames[-1]]
if rpeak_frames[0] > 0:
    L = rpeak_frames[1] - rpeak_frames[0]
    phase[:rpeak_frames[0]] = np.linspace(-2*np.pi*rpeak_frames[0]/L, 0, rpeak_frames[0], endpoint=False) % (2*np.pi)

# Binning (100 bins)
NB = 100
be_phase = np.linspace(0, 2*np.pi, NB+1)
bc_phase = (be_phase[:-1]+be_phase[1:])/2
bin_assign = np.clip(np.digitize(phase, be_phase[1:], right=False), 0, NB-1)
bin_counts = np.array([(bin_assign==b).sum() for b in range(NB)])
print(f'  Bins: {NB}, frames/bin: {bin_counts.mean():.0f} [{bin_counts.min()}-{bin_counts.max()}]')

# Save
np.save(OUT/'phase.npy', phase)
np.save(OUT/'rpeak_frames.npy', rpeak_frames)
np.save(OUT/'bin_centers.npy', bc_phase)
np.save(OUT/'bin_assignments.npy', bin_assign)
np.save(OUT/'bin_frame_counts.npy', bin_counts)

# ====================================================================
# STEP 2: Preprocessing
# ====================================================================
print("\n[Step 2] Preprocessing...")

def preprocess_channel(npy_path, label):
    """Load and denoise a channel."""
    from preprocess import load_and_preprocess
    result = load_and_preprocess(
        npy_path=str(npy_path), bin_assignments=None,
        spatial_sigma=1.0, temporal_window=5, device='cuda')
    data = result['data_denoised'].cpu().numpy()
    print(f'  {label}: shape={data.shape}, range=[{data.min():.3f},{data.max():.3f}]')
    return data

orig_c1 = preprocess_channel(C1_PATH, 'C1 (AP)')
orig_c2 = preprocess_channel(C2_PATH, 'C2 (Ca)')
N, H, W = orig_c1.shape

# ====================================================================
# STEP 3: Contour Segmentation
# ====================================================================
print("\n[Step 3] Contour segmentation...")

# Reference frame: mean of first 5 frames of bin 0
ref_idx = np.where(bin_assign == 0)[0][:5]
ref_img = orig_c1[ref_idx].mean(axis=0)

from contour import segment_epicardium, compute_sdf
ct_result = segment_epicardium(ref_img)
mask = ct_result['mask']
sdf = compute_sdf(mask, normalize=True)
print(f'  Mask: {mask.sum()} pixels ({100*mask.sum()/(H*W):.1f}%)')

# Save
np.save(OUT/'contour_mask.npy', mask)
np.save(OUT/'contour_sdf.npy', sdf)
np.save(OUT/'ref_image.npy', ref_img.astype(np.float32))
cv2.imwrite(str(OUT/'contour_mask.png'), (mask*255).astype(np.uint8))

# ====================================================================
# STEP 4: Pass 1 — V8 per-bin registration (C1 only)
# ====================================================================
print("\n[Step 4] Pass 1: V8 per-bin registration (C1 only)...")

# Build bin images
bin_images_c1 = torch.zeros(NB, H, W)
bin_images_c2 = torch.zeros(NB, H, W)
for b in range(NB):
    mb = bin_assign == b
    if mb.sum() > 0:
        bin_images_c1[b] = torch.from_numpy(orig_c1[mb].mean(axis=0)).float()
        bin_images_c2[b] = torch.from_numpy(orig_c2[mb].mean(axis=0)).float()

ref_bin = 0
ref_c1 = bin_images_c1[ref_bin].to(device).unsqueeze(0).unsqueeze(0)

from svf_registration import SVFRegistration, jacobian_determinant
reg_v8 = SVFRegistration(h=H, w=W, device=device, ln_kernel=21,
                          lambda_ssd=1.0, lambda_reg=0.003)

n_iter_v8 = [300, 150, 100, 50]
lr_v8 = [0.01, 0.005, 0.002, 0.001]

phi_per_bin = torch.zeros(NB, H, W, 2)
t0 = time.time()

for b in range(NB):
    if b % 10 == 0:
        print(f'  Bin {b}/{NB} ({(time.time()-t0):.0f}s)')
    moving = bin_images_c1[b].to(device).unsqueeze(0).unsqueeze(0)
    phi = reg_v8.register(moving, ref_c1,
                           n_iter_per_level=n_iter_v8,
                           lr_per_level=lr_v8,
                           verbose=False)
    phi_per_bin[b] = phi.cpu()

print(f'  Pass 1: {time.time()-t0:.0f}s')

# ====================================================================
# STEP 5: Per-pixel phase offset (from bin images directly)
# ====================================================================
print("\n[Step 5] Per-pixel phase offset (from bin traces)...")

NB_fine = 100
be_fine = np.linspace(0, 2*np.pi, NB_fine+1)
bc_fine = (be_fine[:-1]+be_fine[1:])/2
hy, hx = np.where(mask)

# Build per-pixel bin traces from original data (not warped — more robust)
act_phase = np.full((H, W), np.nan, dtype=np.float32)
phase_per_pixel = np.zeros((N, H, W), dtype=np.float32)

# Use the pass 1 phi to do a quick nearest-neighbor warp
from phase_smooth import fourier_smooth, enforce_cyclic_boundary, interpolate_phi
phi_smooth_v8 = fourier_smooth(phi_per_bin, n_harmonics=15)
phi_smooth_v8 = enforce_cyclic_boundary(phi_smooth_v8, blend_width=1)
phi_frames_v8 = interpolate_phi(np.clip(phase, 0, 2*np.pi-1e-6),
                                 bc_phase, phi_smooth_v8)
phi_frames_np = phi_frames_v8.cpu().numpy()

Y_grid, X_grid = np.mgrid[0:H, 0:W].astype(np.float32)

for i in range(len(hy)):
    py, px = hy[i], hx[i]
    if i % 5000 == 0:
        print(f'  {i}/{len(hy)}')
    # Track this material point through the cardiac cycle
    # phi_frames[t, py, px] = displacement from reference to frame t
    # The material point at (py, px) in REFERENCE comes FROM
    # (py+phi_y[t], px+phi_x[t]) in the ORIGINAL frame t
    tr = np.zeros(N, dtype=np.float32)
    pp = phase.copy()
    phase_per_pixel[:, py, px] = pp
    for t in range(N):
        sy = int(np.clip(py + phi_frames_np[t, py, px, 1], 0, H-1))
        sx = int(np.clip(px + phi_frames_np[t, py, px, 0], 0, W-1))
        tr[t] = orig_c1[t, sy, sx]
    # Bin trace
    bv = np.full(NB_fine, np.nan)
    for b2 in range(NB_fine):
        ib = (pp >= be_fine[b2]) & (pp < be_fine[b2+1])
        if ib.sum() > 0:
            bv[b2] = np.median(tr[ib])
    valid = ~np.isnan(bv)
    if valid.sum() > 20:
        # Smooth bin values for robust derivative
        from scipy.ndimage import gaussian_filter1d
        bv_fill = bv.copy()
        nan_idx = np.where(~valid)[0]
        if len(nan_idx) > 0:
            for ni in nan_idx:
                lo = max(0, ni-1)
                hi = min(NB_fine-1, ni+1)
                nbr = []
                if valid[lo]: nbr.append(bv[lo])
                if valid[hi]: nbr.append(bv[hi])
                if nbr: bv_fill[ni] = np.mean(nbr)
        bv_sm = gaussian_filter1d(np.nan_to_num(bv_fill, nan=np.nanmedian(bv[valid])), sigma=1.5)
        db = np.diff(bv_sm)
        max_idx = np.argmax(db)
        if db[max_idx] > 0.0001:  # minimum upstroke threshold
            act_phase[py, px] = bc_fine[max_idx]
        else:
            act_phase[py, px] = np.nan

# Fill NaN (both inside and outside mask) to prevent Gaussian bleed
act_valid_all = act_phase[mask]
act_finite = act_valid_all[~np.isnan(act_valid_all)]
ref_act = float(np.median(act_finite)) if len(act_finite) > 0 else float(bc_fine[NB_fine//2])
print(f'  Valid activation pixels: {len(act_finite)}/{len(act_valid_all)}')
print(f'  Reference activation: {ref_act:.4f} rad')
# Fill ALL NaN (mask interior + exterior) with reference
act_phase[np.isnan(act_phase)] = ref_act

# Spatial smooth (circular mean) — now safe from NaN bleed
sin_ap = gf_spatial(np.sin(act_phase), sigma=5.0)
cos_ap = gf_spatial(np.cos(act_phase), sigma=5.0)
act_phase_smooth = np.arctan2(sin_ap, cos_ap) % (2*np.pi)
act_phase_smooth[~mask] = act_phase[~mask]

phase_offset = act_phase_smooth - ref_act
phase_offset[~mask] = 0.0
print(f'  Mean |offset|: {np.abs(phase_offset[mask]).mean():.4f} rad')

np.save(OUT/'phase_per_pixel.npy', phase_per_pixel)

# ====================================================================
# STEP 6: Pass 2 — Dual-channel joint registration
# ====================================================================
print(f"\n[Step 6] Pass 2: Dual-channel joint registration...")

# Edge blending
edge_weight = np.exp(-np.abs(sdf) / 5.0)
edge_weight[~mask] = 1.0
edge_weight = np.clip(edge_weight, 0.0, 1.0)
ew = edge_weight[:, :, np.newaxis]

# Prior builder
phi_smooth_np = phi_smooth_v8
if hasattr(phi_smooth_np, 'cpu'):
    phi_smooth_np = phi_smooth_np.cpu().numpy()

y_idx = np.arange(H)[:, np.newaxis]
x_idx = np.arange(W)[np.newaxis, :]
bin_width = 2 * np.pi / NB

def build_prior(phi_sm, bin_idx):
    if hasattr(phi_sm, 'cpu'):
        phi_sm = phi_sm.cpu().numpy()
    # Handle NaN phase_offset (fallback to global prior only)
    if np.isnan(phase_offset[mask]).all():
        v_global = phi_sm[bin_idx]
        return torch.from_numpy(v_global.astype(np.float32)).to(device)
    eff_phase = (bc_phase[bin_idx] - phase_offset) % (2 * np.pi)
    bin_float = eff_phase / bin_width
    left_idx = np.floor(bin_float).astype(int) % NB
    right_idx = (left_idx + 1) % NB
    alpha = (bin_float - np.floor(bin_float))[:, :, np.newaxis]
    v_left = phi_sm[left_idx, y_idx, x_idx, :]
    v_right = phi_sm[right_idx, y_idx, x_idx, :]
    v_per_pixel = (1 - alpha) * v_left + alpha * v_right
    v_global = phi_sm[bin_idx]
    v_blended = (1 - ew) * v_per_pixel + ew * v_global
    return torch.from_numpy(v_blended.astype(np.float32)).to(device)

# Joint registration
ALPHA_C2 = 0.7  # C2 weight (higher than before - Ca has more independent structure)
ref_c2 = bin_images_c2[ref_bin].to(device).unsqueeze(0).unsqueeze(0)

reg_dc1 = SVFRegistration(h=H, w=W, device=device, ln_kernel=21,
                           lambda_ssd=1.0, lambda_reg=0.003)
reg_dc2 = SVFRegistration(h=H, w=W, device=device, ln_kernel=21,
                           lambda_ssd=1.0, lambda_reg=0.003)

phi_joint = torch.zeros(NB, H, W, 2)
n_iter_p2 = [150, 75, 50, 0]
lr_p2 = [0.01, 0.005, 0.002, 0.001]
t0 = time.time()

for b in range(NB):
    if b % 10 == 0:
        print(f'  Bin {b}/{NB} ({(time.time()-t0):.0f}s)')

    moving_c1 = bin_images_c1[b].to(device).unsqueeze(0).unsqueeze(0)
    moving_c2 = bin_images_c2[b].to(device).unsqueeze(0).unsqueeze(0)
    v_prior = build_prior(phi_smooth_np, b)

    phi1 = reg_dc1.register(moving_c1, ref_c1,
                             n_iter_per_level=n_iter_p2, lr_per_level=lr_p2,
                             verbose=False, init_v_prior=v_prior, lambda_prior=0.05)
    phi2 = reg_dc2.register(moving_c2, ref_c2,
                             n_iter_per_level=n_iter_p2, lr_per_level=lr_p2,
                             verbose=False, init_v_prior=v_prior, lambda_prior=0.05)

    phi_joint[b] = ((phi1 + ALPHA_C2 * phi2) / (1.0 + ALPHA_C2)).cpu()

print(f'  Pass 2: {time.time()-t0:.0f}s')

# ====================================================================
# STEP 7: Final warp + PhaseMedian
# ====================================================================
print("\n[Step 7] Final warp + PhaseMedian...")

phi_smooth_final = fourier_smooth(phi_joint, n_harmonics=12)
phi_smooth_final = enforce_cyclic_boundary(phi_smooth_final, blend_width=1)
phi_frames = interpolate_phi(np.clip(phase, 0, 2*np.pi-1e-6),
                              bc_phase, phi_smooth_final)

# Lanczos-3 warp (C1 only)
print('  Warping...')
t0 = time.time()
phi_frames_np = phi_frames.cpu().numpy()
reg_warped = np.zeros_like(orig_c1)
for t in range(N):
    if t % 500 == 0:
        print(f'    Frame {t}/{N}')
    map_x = (X_grid + phi_frames_np[t,:,:,0]).astype(np.float32)
    map_y = (Y_grid + phi_frames_np[t,:,:,1]).astype(np.float32)
    reg_warped[t] = cv2.remap(orig_c1[t], map_x, map_y,
                               cv2.INTER_LANCZOS4,
                               borderMode=cv2.BORDER_REPLICATE)
print(f'  Warp: {time.time()-t0:.0f}s')

# PhaseMedian
print('  PhaseMedian...')
t0 = time.time()
reg_clean = reg_warped.copy()
for i in range(len(hy)):
    py, px = hy[i], hx[i]
    if i % 5000 == 0:
        print(f'    {i}/{len(hy)} ({time.time()-t0:.0f}s)')
    tr = reg_warped[:, py, px]
    pp = phase_per_pixel[:, py, px]
    bv = np.full(NB_fine, np.nan)
    for b2 in range(NB_fine):
        ib = (pp >= be_fine[b2]) & (pp < be_fine[b2+1])
        if ib.sum() > 0:
            bv[b2] = np.median(tr[ib])
    v = ~np.isnan(bv)
    if v.sum() >= 2:
        f_int = interp1d(bc_fine[v], bv[v], kind='linear',
                         bounds_error=False, fill_value='extrapolate')
        bv = f_int(bc_fine)
    else:
        bv.fill(float(np.mean(tr)))
    bv = gaussian_filter(bv, sigma=0.8)
    bi = np.clip(np.digitize(pp, be_fine[1:]), 0, NB_fine-1)
    reg_clean[:, py, px] = bv[bi]

bg = ~mask
if bg.any():
    sg = np.argsort(phase)
    vs = reg_clean[:, bg][sg]
    sp = np.fft.rfft(vs, axis=0)
    sp[6:] = 0.0
    reg_clean[:, bg] = np.fft.irfft(sp, n=N, axis=0)[np.argsort(sg)]

reg_clean = median_filt(reg_clean, size=(3,1,1), mode='reflect')
for t in range(N):
    reg_clean[t] = gaussian_filter(reg_clean[t], sigma=0.5)
reg_clean = reg_clean.astype(np.float32)
print(f'  PhaseMedian: {time.time()-t0:.0f}s')

# ---- Save ----
np.save(OUT/'registered_dualchannel.npy', reg_clean)
torch.save(phi_frames, OUT/'phi_frames_dualchannel.pt')
torch.save(phi_per_bin, OUT/'phi_per_bin.pt')
torch.save(phi_joint, OUT/'phi_joint.pt')

# ====================================================================
# STEP 8: Metrics + Video
# ====================================================================
print("\n[Step 8] Metrics + Video...")

from scipy.ndimage import distance_transform_edt
dist_to_edge = distance_transform_edt(mask)
edge_roi = (dist_to_edge > 0) & (dist_to_edge < 10)
center_roi = dist_to_edge > 25

# Quick PhaseMedian baseline for comparison
reg_baseline = reg_warped.copy()
# (same PhaseMedian as above, already computed)
print(f'\n  DualChannel results:')
tc = reg_clean[:, H//2, W//2]
upstroke = np.max(np.abs(np.diff(tc)))
f_diff = np.abs(np.diff(reg_clean, axis=0)).mean()
df = np.abs(np.diff(reg_clean, axis=0))
edge_f = df[:, edge_roi].mean()
center_f = df[:, center_roi].mean()
print(f'  f_diff={f_diff:.6f}  edge={edge_f:.6f}  center={center_f:.6f}  '
      f'upstroke={upstroke:.5f}  e/c={edge_f/(center_f+1e-8):.2f}x')

# Video: ORIG vs registered
vw = W*2 + 5
orig_vis = orig_c1.astype(np.float32)
orig_vis = (orig_vis - orig_vis.min())/(orig_vis.max()-orig_vis.min()+1e-8)
reg_vis = (reg_clean - reg_clean.min())/(reg_clean.max()-reg_clean.min()+1e-8)
vmin, vmax = 0.0, 1.0

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
writer = cv2.VideoWriter(str(OUT/'comparison_dualchannel.mp4'), fourcc, 700.0, (vw, H))
for i in range(N):
    if i % 500 == 0:
        print(f'  Frame {i}/{N}')
    canvas = np.zeros((H, vw), dtype=np.uint8)
    panels = [orig_vis[i], reg_vis[i]]
    labels = ['ORIG', 'DualChannel']
    for j, (p, lb) in enumerate(zip(panels, labels)):
        f = ((p-vmin)/(vmax-vmin+1e-8)*255).astype(np.uint8)
        canvas[:, j*(W+5):j*(W+5)+W] = f
    writer.write(cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR))
writer.release()
print(f'  Video: outputs/comparison_dualchannel.mp4')

print('\n' + '=' * 60)
print('[Complete]')
print(f'  Results: {OUT}/')
print('=' * 60)
