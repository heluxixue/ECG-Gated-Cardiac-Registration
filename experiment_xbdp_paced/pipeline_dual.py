#!/usr/bin/env python3
"""
AP+Ca Dual-Channel Cardiac Fluorescence Registration Pipeline (v2.0).

End-to-end pipeline for motion-compensated registration of dual-dye
(AP + Ca) guinea pig cardiac fluorescence imaging at 700fps with
synchronized ECG.

Supports:
  - Sinus rhythm: ECG R-peak based phase extraction
  - Paced rhythm: stimulus-artifact based phase extraction (e.g. 4.5Hz)
  - Dual-channel C1(AP) + C2(Ca) joint registration with mutual guidance
  - Per-pixel activation phase offset for atrial/ventricular timing differences
  - Atrial-weak regularization for independent atrial motion
  - PhaseMedian post-processing for AP/Ca waveform cleaning

Input:
  <C1>.npy       — AP channel, shape (3500, 256, 256), uint16
  <C2>.npy       — Ca channel, shape (3500, 256, 256), uint16
  <ECG>.csv       — ECG, columns: Time(s), AI1(mV), 5000Hz, ~5s

Output (in outputs/):
  registered_c1.npy        — C1 registered sequence
  registered_c2.npy        — C2 registered sequence
  comparison_c1.mp4        — C1 ORIG|REG side-by-side video
  comparison_c2.mp4        — C2 ORIG|REG side-by-side video
  phase_stim.npy           — Stimulus-based cardiac phase
  phi_per_bin_25.npy       — Final per-bin displacement field

Usage:
  python pipeline_dual.py <C1.npy> <C2.npy> <ECG.csv> [--paced]

Author: Claude-assisted cardiac imaging pipeline
Date:   2026-07-13
"""

import sys, os, argparse, csv, time
import numpy as np
import torch
import cv2
from pathlib import Path
from scipy.ndimage import gaussian_filter as gf, median_filter as mf
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d
from scipy.signal import find_peaks

# Local modules (same directory)
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
from svf_registration import SVFRegistration
from phase_smooth import fourier_smooth, enforce_cyclic_boundary, interpolate_phi
from preprocess import load_and_preprocess
from contour import segment_epicardium, compute_sdf

device = torch.device('cuda')

# ================================================================
# CONFIGURATION
# ================================================================
NB_REG = 25       # Registration bins (fewer = better SNR per bin)
NB_PM  = 50       # PhaseMedian bins (balance resolution vs SNR)
N_HARM_PRIOR = 8  # Fourier harmonics for temporal prior
N_HARM_FINAL = 6  # Fourier harmonics for final smoothing
ALPHA_C2 = 0.7    # C2 weight in joint loss
LAMBDA_PRIOR = 0.05
LAMBDA_REG_STD = 0.003
LAMBDA_REG_WEAK = 0.0005  # For atrial region
ATRIAL_BOUNDARY = 85      # Row index for atrial/ventricular split
ATRIAL_TRANSITION = 8.0   # Sigmoid transition width (px)

# ================================================================
# STEP 1: ECG Loading & Phase Extraction
# ================================================================
def extract_phase(ecg_path, is_paced=False):
    """Extract cardiac phase from ECG. Auto-detects stimulus for paced data."""
    # Load raw ECG
    ecg_raw, ecg_times = [], []
    with open(ecg_path, 'r') as f:
        reader = csv.reader(f); next(reader)
        for row in reader:
            if row: ecg_times.append(float(row[0])); ecg_raw.append(float(row[1]))
    ecg_raw = np.array(ecg_raw, dtype=np.float64)
    ecg_times = np.array(ecg_times)
    print(f'  ECG raw: {len(ecg_raw)} pts @5000Hz')

    # Align to 3500 frames @700fps
    N, fps = 3500, 700.0
    ecg = np.zeros(N, dtype=np.float64)
    for f in range(N):
        t = ecg_times[0] + f / fps
        ecg[f] = ecg_raw[np.argmin(np.abs(ecg_times - t))]

    # Detect cardiac events
    if is_paced:
        # Stimulus artifact detection: sharp positive spike in derivative
        decg = np.diff(ecg)
        stim_thresh = 0.5 * np.max(decg)
        events, _ = find_peaks(decg, height=stim_thresh, distance=100)
        method = 'stimulus'
    else:
        # R-peak detection (sinus rhythm)
        events, _ = find_peaks(ecg, prominence=3.0, distance=int(fps * 0.12))
        method = 'R-peak'

    rr = np.diff(events) / fps
    print(f'  {method}: {len(events)} events, {len(events)-1} cycles, '
          f'HR={60/np.mean(rr):.1f} bpm, RR={np.mean(rr)*1000:.0f}ms')

    # Build phase
    phase = np.zeros(N)
    for i in range(len(events) - 1):
        r0, r1 = events[i], events[i+1]
        if r1 > r0:
            phase[r0:r1] = np.linspace(0, 2*np.pi, r1-r0, endpoint=False)
    if events[0] > 0:
        L = events[1] - events[0]
        phase[:events[0]] = np.linspace(-2*np.pi*events[0]/L, 0, events[0], endpoint=False) % (2*np.pi)
    if events[-1] < N:
        L = events[-1] - events[-2]
        tail = np.linspace(0, 2*np.pi, L, endpoint=False)
        n_tail = N - events[-1]
        repeats = (n_tail + L - 1) // L
        phase[events[-1]:] = np.tile(tail, repeats)[:n_tail]

    # Phase bins
    be = np.linspace(0, 2*np.pi, NB_REG+1)
    bc = (be[:-1] + be[1:]) / 2
    ba = np.clip(np.digitize(phase, be[1:], right=False), 0, NB_REG-1)
    counts = [(ba == b).sum() for b in range(NB_REG)]
    print(f'  Bins: {NB_REG}, frames/bin: {np.mean(counts):.0f} '
          f'[{min(counts)}-{max(counts)}]')

    return phase, bc, ba, events, method


# ================================================================
# STEP 2: Build Per-Pixel Phase Offset Map
# ================================================================
def compute_per_pixel_phase(c1_npy, phi_p1, bc_reg, phase, mask):
    """Compute per-pixel activation phase offset from Pass 1 warp."""
    from phase_smooth import fourier_smooth, enforce_cyclic_boundary, interpolate_phi

    print('  Computing per-pixel activation phases...')
    c1 = np.load(c1_npy).astype(np.float32)
    c1_n = (c1 - c1.min()) / (c1.max() - c1.min() + 1e-8)
    N, H, W = c1_n.shape

    # Quick warp with Pass 1 phi
    phi_sm = fourier_smooth(phi_p1, n_harmonics=N_HARM_PRIOR)
    phi_sm = enforce_cyclic_boundary(phi_sm, blend_width=1)
    pf = interpolate_phi(np.clip(phase, 0, 2*np.pi-1e-6), bc_reg, phi_sm)
    pn = pf.cpu().numpy()

    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    rw = np.zeros_like(c1_n)
    for t in range(N):
        mx = (X + pn[t,:,:,0]).astype(np.float32)
        my = (Y + pn[t,:,:,1]).astype(np.float32)
        rw[t] = cv2.remap(c1_n[t], mx, my, cv2.INTER_LANCZOS4,
                           borderMode=cv2.BORDER_REPLICATE)

    # Quick PhaseMedian to clean traces
    NBpm = 50
    be_pm = np.linspace(0, 2*np.pi, NBpm+1)
    bc_pm = (be_pm[:-1] + be_pm[1:]) / 2
    hy, hx = np.where(mask)
    rc_q = rw.copy()
    for i in range(len(hy)):
        py, px = hy[i], hx[i]
        tr = rw[:, py, px]; bv = np.full(NBpm, np.nan)
        for b2 in range(NBpm):
            ib = (phase >= be_pm[b2]) & (phase < be_pm[b2+1])
            if ib.sum() > 0: bv[b2] = np.median(tr[ib])
        v = ~np.isnan(bv)
        if v.sum() >= 2:
            fi = interp1d(bc_pm[v], bv[v], kind='linear',
                          bounds_error=False, fill_value='extrapolate')
            bv = fi(bc_pm)
        else: bv.fill(np.mean(tr))
        bv = gf(bv, sigma=0.8)
        bi = np.clip(np.digitize(phase, be_pm[1:]), 0, NBpm-1)
        rc_q[:, py, px] = bv[bi]

    # Detect activation phase per pixel (max dI/dt)
    act_phase = np.full((H, W), np.nan, dtype=np.float32)
    for i in range(len(hy)):
        py, px = hy[i], hx[i]
        tr = rc_q[:, py, px]; bv = np.full(NBpm, np.nan)
        for b2 in range(NBpm):
            ib = (phase >= be_pm[b2]) & (phase < be_pm[b2+1])
            if ib.sum() > 0: bv[b2] = np.median(tr[ib])
        valid = ~np.isnan(bv)
        if valid.sum() > 15:
            bv_f = bv.copy()
            for ni in np.where(~valid)[0]:
                lo, hi = max(0, ni-1), min(NBpm-1, ni+1)
                nbr = [bv[l] for l in [lo, hi] if valid[l]]
                if nbr: bv_f[ni] = np.mean(nbr)
            bv_s = gaussian_filter1d(
                np.nan_to_num(bv_f, nan=np.nanmedian(bv[valid])), sigma=1.5)
            db = np.diff(bv_s); mi = np.argmax(db)
            if db[mi] > 0.0001: act_phase[py, px] = bc_pm[mi]

    af = act_phase[mask]; af_f = af[~np.isnan(af)]
    ref_act = float(np.median(af_f)) if len(af_f) > 0 else bc_pm[NBpm//2]
    act_phase[np.isnan(act_phase)] = ref_act

    # Spatial smooth (circular)
    sin_ap = gf(np.sin(act_phase), sigma=5.0)
    cos_ap = gf(np.cos(act_phase), sigma=5.0)
    act_sm = np.arctan2(sin_ap, cos_ap) % (2*np.pi)
    phase_offset = act_sm - ref_act; phase_offset[~mask] = 0.0
    print(f'  Valid: {len(af_f)}/{len(af)}, |offset|={np.abs(phase_offset[mask]).mean():.3f} rad')
    return phase_offset


# ================================================================
# STEP 3: Registration Passes
# ================================================================
def build_bin_images(data_npy, ba, NB):
    """Build per-bin averaged images from denoised data."""
    from preprocess import load_and_preprocess
    data = load_and_preprocess(npy_path=data_npy, bin_assignments=None,
                               spatial_sigma=1.0, temporal_window=5,
                               device='cuda')['data_denoised'].cpu().numpy()
    bins = torch.zeros(NB, data.shape[1], data.shape[2])
    for b in range(NB):
        mb = ba == b
        if mb.sum() > 0:
            bins[b] = torch.from_numpy(data[mb].mean(0)).float()
    return bins


def build_prior(b, phi_sm_np, bc, po, ew, yi, xi, bww, NB, H, W):
    """Per-pixel temporal prior with edge blending."""
    vg = phi_sm_np[b]
    ep = (bc[b] + po) % (2*np.pi)
    bf = ep / bww
    li = np.floor(bf).astype(int) % NB; ri = (li + 1) % NB
    a = bf - np.floor(bf); alpha = a[:, :, np.newaxis]
    vp = (1-alpha) * phi_sm_np[li, yi, xi, :] + alpha * phi_sm_np[ri, yi, xi, :]
    vb = (1-ew) * vp + ew * vg
    return torch.from_numpy(vb.astype(np.float32)).to(device)


def phase_median_clean(rw, phase, mask, NBpm):
    """PhaseMedian post-processing: cross-cycle median at each phase bin."""
    be_pm = np.linspace(0, 2*np.pi, NBpm+1)
    bc_pm = (be_pm[:-1] + be_pm[1:]) / 2
    N, H, W = rw.shape
    hy, hx = np.where(mask)
    rc = rw.copy()
    for i in range(len(hy)):
        py, px = hy[i], hx[i]
        tr = rw[:, py, px]; bv = np.full(NBpm, np.nan)
        for b2 in range(NBpm):
            ib = (phase >= be_pm[b2]) & (phase < be_pm[b2+1])
            if ib.sum() > 0: bv[b2] = np.median(tr[ib])
        v = ~np.isnan(bv)
        if v.sum() >= 2:
            fi = interp1d(bc_pm[v], bv[v], kind='linear',
                          bounds_error=False, fill_value='extrapolate')
            bv = fi(bc_pm)
        else: bv.fill(np.mean(tr))
        bv = gf(bv, sigma=0.8)
        bi = np.clip(np.digitize(phase, be_pm[1:]), 0, NBpm-1)
        rc[:, py, px] = bv[bi]
    # Background
    bg = ~mask
    if bg.any():
        sg = np.argsort(phase); vs = rc[:, bg][sg]
        sp = np.fft.rfft(vs, axis=0); sp[6:] = 0.0
        rc[:, bg] = np.fft.irfft(sp, n=N, axis=0)[np.argsort(sg)]
    rc = mf(rc, size=(3,1,1), mode='reflect')
    for t in range(N): rc[t] = gf(rc[t], sigma=0.5)
    return rc.astype(np.float32)


def warp_sequence(raw_npy, phi_frames):
    """Lanczos-3 warp of raw data with phi frames."""
    raw = np.load(raw_npy).astype(np.float32)
    raw_n = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
    N, H, W = raw_n.shape
    pn = phi_frames.cpu().numpy()
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    rw = np.zeros_like(raw_n)
    for t in range(N):
        mx = (X + pn[t,:,:,0]).astype(np.float32)
        my = (Y + pn[t,:,:,1]).astype(np.float32)
        rw[t] = cv2.remap(raw_n[t], mx, my, cv2.INTER_LANCZOS4,
                           borderMode=cv2.BORDER_REPLICATE)
    return rw


def make_video(orig_npy, reg_seq, out_path, fps=700.0):
    """Generate side-by-side comparison video."""
    orig = np.load(orig_npy).astype(np.float32)
    orig_n = (orig - orig.min()) / (orig.max() - orig.min() + 1e-8)
    N, H, W = orig_n.shape
    vw = W*2 + 5
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    w = cv2.VideoWriter(str(out_path), fourcc, fps, (vw, H))
    vmin = min(orig_n.min(), reg_seq.min())
    vmax = max(orig_n.max(), reg_seq.max())
    for i in range(N):
        c = np.zeros((H, vw), dtype=np.uint8)
        c[:, :W] = ((orig_n[i]-vmin)/(vmax-vmin+1e-8)*255).astype(np.uint8)
        c[:, W+5:] = ((reg_seq[i]-vmin)/(vmax-vmin+1e-8)*255).astype(np.uint8)
        w.write(cv2.cvtColor(c, cv2.COLOR_GRAY2BGR))
    w.release()


# ================================================================
# MAIN PIPELINE
# ================================================================
def main():
    parser = argparse.ArgumentParser(description='AP+Ca Dual-Channel Registration')
    parser.add_argument('c1', help='C1 (AP) .npy file')
    parser.add_argument('c2', help='C2 (Ca) .npy file')
    parser.add_argument('ecg', help='ECG .csv file')
    parser.add_argument('--paced', action='store_true',
                        help='Use stimulus-based phase (for paced data)')
    parser.add_argument('--out', default='outputs', help='Output directory')
    args = parser.parse_args()

    OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("AP+Ca Dual-Channel Registration Pipeline v2.0")
    print("=" * 60)
    print(f'  C1: {args.c1}')
    print(f'  C2: {args.c2}')
    print(f'  ECG: {args.ecg}')
    print(f'  Mode: {"PACED" if args.paced else "SINUS"}')
    print(f'  Output: {OUT}/')

    N, H, W = 3500, 256, 256

    # ---- Step 1: Phase ----
    print("\n[Step 1] Phase extraction...")
    t0 = time.time()
    phase, bc_reg, ba, events, method = extract_phase(args.ecg, args.paced)
    np.save(str(OUT/'phase.npy'), phase)
    np.save(str(OUT/'bin_centers_25.npy'), bc_reg)
    np.save(str(OUT/'bin_assignments_25.npy'), ba)
    np.save(str(OUT/'rpeak_frames.npy'), events)
    print(f'  Time: {time.time()-t0:.0f}s')

    # ---- Step 2: Preprocessing ----
    print("\n[Step 2] Preprocessing + bin images...")
    t0 = time.time()
    bin_c1 = build_bin_images(args.c1, ba, NB_REG)
    bin_c2 = build_bin_images(args.c2, ba, NB_REG)
    ref1 = bin_c1[0].to(device).unsqueeze(0).unsqueeze(0)
    ref2 = bin_c2[0].to(device).unsqueeze(0).unsqueeze(0)
    print(f'  Time: {time.time()-t0:.0f}s')

    # ---- Step 3: Contour ----
    print("\n[Step 3] Contour segmentation...")
    t0 = time.time()
    ref_img = bin_c1[0].numpy()
    ct = segment_epicardium(ref_img)
    mask = ct['mask']; sdf = compute_sdf(mask, normalize=True)
    np.save(str(OUT/'contour_mask.npy'), mask)
    np.save(str(OUT/'contour_sdf.npy'), sdf)
    print(f'  Mask: {mask.sum()} px ({100*mask.sum()/H/W:.1f}%), time={time.time()-t0:.0f}s')

    # ---- Step 4: Pass 1 (V8, joint C1+C2) ----
    print(f"\n[Step 4] Pass 1 ({NB_REG} bins, joint C1+C2)...")
    t0 = time.time()
    reg = SVFRegistration(h=H, w=W, device=device, ln_kernel=21,
                           lambda_ssd=1.0, lambda_reg=LAMBDA_REG_STD)
    phi_p1 = torch.zeros(NB_REG, H, W, 2)
    for b in range(NB_REG):
        if b % 5 == 0: print(f'  Bin {b}/{NB_REG} ({(time.time()-t0):.0f}s)')
        mc1 = bin_c1[b].to(device).unsqueeze(0).unsqueeze(0)
        mc2 = bin_c2[b].to(device).unsqueeze(0).unsqueeze(0)
        p1 = reg.register(mc1, ref1, n_iter_per_level=[500,300,200,300],
                           moving2=mc2, fixed2=ref2, alpha_c2=ALPHA_C2).cpu().numpy()
        p2 = reg.register(mc2, ref2, n_iter_per_level=[500,300,200,300],
                           moving2=mc1, fixed2=ref1, alpha_c2=ALPHA_C2).cpu().numpy()
        phi_p1[b] = torch.from_numpy(((p1 + p2)/2.0).astype(np.float32))
    np.save(str(OUT/'phi_per_bin_25.npy'), phi_p1.numpy())
    for b in [0, NB_REG//4, NB_REG//2]:
        p = phi_p1[b].numpy(); mag = np.sqrt(p[:,:,0]**2 + p[:,:,1]**2)
        print(f'  Bin {b}: phi mean={mag[mask].mean():.2f} max={mag.max():.1f} px')
    print(f'  Time: {time.time()-t0:.0f}s')

    # ---- Step 5: Per-pixel phase offset ----
    print("\n[Step 5] Per-pixel phase offset...")
    t0 = time.time()
    po = compute_per_pixel_phase(args.c1, phi_p1, bc_reg, phase, mask)
    np.save(str(OUT/'phase_offset.npy'), po)
    print(f'  Time: {time.time()-t0:.0f}s')

    # Fourier smooth Pass 1
    phi_sm = fourier_smooth(phi_p1, n_harmonics=N_HARM_PRIOR)
    phi_sm = enforce_cyclic_boundary(phi_sm, blend_width=1)
    phi_sm_np = phi_sm.cpu().numpy()

    # ---- Step 6: Pass 2 (joint + prior + per-pixel + atrial-weak) ----
    print(f"\n[Step 6] Pass 2 ({NB_REG} bins, joint + prior + per-pixel + atrial-weak)...")
    t0 = time.time()

    # Edge blend + atrial weight
    ew = np.exp(-np.abs(sdf)/5.0); ew[~mask] = 1.0; ew = np.clip(ew, 0, 1)[:, :, np.newaxis]
    yc = np.arange(H)[:, np.newaxis]
    aw = np.broadcast_to(1.0/(1.0+np.exp(-(yc-ATRIAL_BOUNDARY)/ATRIAL_TRANSITION)),
                          (H, W)).copy(); aw[~mask] = 1.0; aw_3d = aw[:, :, np.newaxis]
    yi = np.arange(H)[:, np.newaxis]; xi = np.arange(W)[np.newaxis, :]
    bww = 2 * np.pi / NB_REG

    reg_s = SVFRegistration(h=H, w=W, device=device, ln_kernel=21,
                             lambda_ssd=1.0, lambda_reg=LAMBDA_REG_STD)
    reg_w = SVFRegistration(h=H, w=W, device=device, ln_kernel=21,
                             lambda_ssd=1.0, lambda_reg=LAMBDA_REG_WEAK)
    phi_p2 = torch.zeros(NB_REG, H, W, 2)
    ni, lr = [150,75,50,0], [0.01,0.005,0.002,0.001]

    for b in range(NB_REG):
        if b % 5 == 0: print(f'  Bin {b}/{NB_REG} ({(time.time()-t0):.0f}s)')
        mc1 = bin_c1[b].to(device).unsqueeze(0).unsqueeze(0)
        mc2 = bin_c2[b].to(device).unsqueeze(0).unsqueeze(0)
        vp = build_prior(b, phi_sm_np, bc_reg, po, ew, yi, xi, bww, NB_REG, H, W)

        s1 = reg_s.register(mc1, ref1, n_iter_per_level=ni, lr_per_level=lr,
                             verbose=False, init_v_prior=vp, lambda_prior=LAMBDA_PRIOR,
                             moving2=mc2, fixed2=ref2, alpha_c2=ALPHA_C2).cpu().numpy()
        s2 = reg_s.register(mc2, ref2, n_iter_per_level=ni, lr_per_level=lr,
                             verbose=False, init_v_prior=vp, lambda_prior=LAMBDA_PRIOR,
                             moving2=mc1, fixed2=ref1, alpha_c2=ALPHA_C2).cpu().numpy()
        ps = (s1 + s2) / 2.0

        w1 = reg_w.register(mc1, ref1, n_iter_per_level=ni, lr_per_level=lr,
                             verbose=False, init_v_prior=vp, lambda_prior=0.02,
                             moving2=mc2, fixed2=ref2, alpha_c2=ALPHA_C2).cpu().numpy()
        w2 = reg_w.register(mc2, ref2, n_iter_per_level=ni, lr_per_level=lr,
                             verbose=False, init_v_prior=vp, lambda_prior=0.02,
                             moving2=mc1, fixed2=ref1, alpha_c2=ALPHA_C2).cpu().numpy()
        pw = (w1 + w2) / 2.0
        phi_p2[b] = torch.from_numpy((aw_3d*ps + (1-aw_3d)*pw).astype(np.float32))
    print(f'  Time: {time.time()-t0:.0f}s')

    # Save Pass 2 phi (per-bin + frame-level)
    np.save(str(OUT/'phi_per_bin_25_p2.npy'), phi_p2.numpy())
    print(f'  Saved phi_per_bin_25_p2.npy')

    # ---- Step 7: Final warp + PhaseMedian ----
    print("\n[Step 7] Final warp + PhaseMedian...")
    t0 = time.time()
    phi_sf = fourier_smooth(phi_p2, n_harmonics=N_HARM_FINAL)
    phi_sf = enforce_cyclic_boundary(phi_sf, blend_width=1)
    pf = interpolate_phi(np.clip(phase, 0, 2*np.pi-1e-6), bc_reg, phi_sf)
    # Save frame-level phi
    np.save(str(OUT/'phi_frames_p2.npy'), pf.cpu().numpy())
    print(f'  Saved phi_frames_p2.npy')

    # C1 warp + PM
    rw_c1 = warp_sequence(args.c1, pf)
    rc_c1 = phase_median_clean(rw_c1, phase, mask, NB_PM)
    np.save(str(OUT/'registered_c1.npy'), rc_c1)

    # C2 warp + PM
    rw_c2 = warp_sequence(args.c2, pf)
    rc_c2 = phase_median_clean(rw_c2, phase, mask, NB_PM)
    np.save(str(OUT/'registered_c2.npy'), rc_c2)
    print(f'  Time: {time.time()-t0:.0f}s')

    # ---- Step 8: Metrics + Video ----
    print("\n[Step 8] Metrics + Videos...")
    t0 = time.time()
    from scipy.ndimage import distance_transform_edt
    d2e = distance_transform_edt(mask)
    er = (d2e > 0) & (d2e < 10); cr = d2e > 25
    tc = rc_c1[:, H//2, W//2]; up = np.max(np.abs(np.diff(tc)))
    fd = np.abs(np.diff(rc_c1, axis=0)).mean()
    ef = np.abs(np.diff(rc_c1, axis=0))[:, er].mean()
    print(f'  C1: f_diff={fd:.6f} upstroke={up:.5f} edge={ef:.6f}')

    tc2 = rc_c2[:, H//2, W//2]; up2 = np.max(np.abs(np.diff(tc2)))
    fd2 = np.abs(np.diff(rc_c2, axis=0)).mean()
    print(f'  C2: f_diff={fd2:.6f} upstroke={up2:.5f}')

    make_video(args.c1, rc_c1, OUT/'comparison_c1.mp4')
    make_video(args.c2, rc_c2, OUT/'comparison_c2.mp4')
    print(f'  Time: {time.time()-t0:.0f}s')

    print(f"\n{'='*60}")
    print(f"[Complete] Results in {OUT}/")
    print(f"  registered_c1.npy  — C1 (AP) registered sequence")
    print(f"  registered_c2.npy  — C2 (Ca) registered sequence")
    print(f"  comparison_c1.mp4  — C1 before/after video")
    print(f"  comparison_c2.mp4  — C2 before/after video")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
