# Cardiac Fluorescence Image Registration via ECG-Gated SVF Diffeomorphic Mapping

**Motion-compensated registration of dual-dye (AP + Ca) guinea pig cardiac fluorescence imaging at 700fps.**

This repository provides two complete registration pipelines for motion stabilization of optical mapping data, using ECG-derived cardiac phase to guide stationary velocity field (SVF) diffeomorphic registration with local normalized SSD (LN-SSD) as the data term.

---

## Repository Structure

```
code/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── core/                              # Shared core modules
│   ├── svf_registration.py            # SVF diffeomorphic registration engine (LN-SSD)
│   ├── phase_smooth.py                # Fourier phase smoothing & interpolation
│   ├── preprocess.py                  # Data loading, denoising, bin averaging
│   └── contour.py                     # Epicardial contour segmentation & SDF
├── experiment_apca_sinus/             # Experiment 1: Sinus rhythm (single-channel)
│   └── pipeline_apca.py               # 100-bin φ-averaging pipeline
└── experiment_xbdp_paced/             # Experiment 2: Paced rhythm (dual-channel)
    └── pipeline_dual.py               # 25-bin joint-optimization pipeline
```

---

## Installation

```bash
# Create conda environment
conda create -n cardiac_reg python=3.11
conda activate cardiac_reg

# Install dependencies
pip install -r requirements.txt
```

**Hardware requirement**: NVIDIA GPU with CUDA support (recommended). CPU-only mode is supported but significantly slower.

---

## Quick Start

### Experiment 1: Sinus Rhythm (AP channel only)

```bash
cd experiment_apca_sinus
python pipeline_apca.py
```

Edit the paths in `pipeline_apca.py` to point to your data:

```python
C1_PATH = Path('path/to/C1_AP.npy')    # AP channel, shape (3500, 256, 256) uint16
C2_PATH = Path('path/to/C2_Ca.npy')    # Ca channel, shape (3500, 256, 256) uint16
ECG_PATH = Path('path/to/ecg.csv')     # ECG, columns: Time(s), AI1(mV), 5000Hz
```

**Output**: `outputs/registered_dualchannel.npy` — motion-compensated AP sequence.

### Experiment 2: Paced Rhythm (AP + Ca dual-channel)

```bash
cd experiment_xbdp_paced
python pipeline_dual.py C1.npy C2.npy ECG.csv --paced
```

For sinus rhythm data, omit `--paced`:

```bash
python pipeline_dual.py C1.npy C2.npy ECG.csv
```

**Outputs**:

| File | Description |
|------|-------------|
| `registered_c1.npy` | Motion-compensated AP (C1) sequence |
| `registered_c2.npy` | Motion-compensated Ca (C2) sequence |
| `phi_per_bin_25_p2.npy` | Final per-bin displacement field (25 bins) |
| `phi_frames_p2.npy` | Frame-level displacement field (all frames) |
| `comparison_c1.mp4` | C1 before/after side-by-side video |
| `comparison_c2.mp4` | C2 before/after side-by-side video |

---

## Input Data Format

| File | Format | Description |
|------|--------|-------------|
| C1 (AP) `.npy` | (N, 256, 256) uint16 | AP fluorescence channel, 700fps |
| C2 (Ca) `.npy` | (N, 256, 256) uint16 | Ca fluorescence channel, 700fps |
| ECG `.csv` | Columns: `Time(s), AI1(mV)` | 5000Hz synchronized ECG |

**Important**: C1 and C2 must be strictly frame-synchronized (same acquisition).

---

## Algorithm Overview

### Shared Pipeline

```
ECG (5000Hz) → Phase extraction → θ(t) ∈ [0, 2π)
    ├── Sinus: R-peak detection (scipy.signal.find_peaks)
    └── Paced: Stimulus artifact detection (dECG threshold)

Raw images → Gaussian (σ=1.0) + Temporal median (w=5) → Bin averaging

Reference frame (bin 0, θ≈0) → Li threshold segmentation → Mask + SDF
```

### Experiment 1 (APCA Sinus): 100-bin φ-Averaging

```
Pass 1: C1-only SVF Registration (100 bins)
    φ_C1(b) = SVF(C1_bin[b] → Ref_C1)

Pass 2: Independent Dual-Channel Registration + φ-Level Fusion
    φ₁ = SVF(C1_bin[b] → Ref_C1)     # C1-only optimization
    φ₂ = SVF(C2_bin[b] → Ref_C2)     # C2-only optimization
    φ_joint = (φ₁ + 0.7·φ₂) / 1.7    # Post-hoc weighted average

Final: Fourier smooth (12 harmonics) → Lanczos-3 warp → 100-bin PhaseMedian
```

### Experiment 2 (Paced): 25-bin Joint Optimization

```
Pass 1: True Joint Optimization (25 bins)
    p₁ = SVF(C1→Ref₁, C2_aux, α=0.7)  # Joint loss: L(C1) + 0.7·L(C2)
    p₂ = SVF(C2→Ref₂, C1_aux, α=0.7)  # Joint loss: L(C2) + 0.7·L(C1)
    φ_p1 = (p₁ + p₂) / 2               # Bidirectional consensus

Per-pixel Activation Phase Offset
    PhaseMedian → detect max dI/dt → spatial smooth (σ=5px)

Pass 2: Joint + Temporal Prior + Atrial-Weak Regularization
    Dual regularization per bin:
        Std reg (λ=0.003):  s₁, s₂ = joint + prior; ps = (s₁+s₂)/2
        Weak reg (λ=0.0005): w₁, w₂ = joint + prior; pw = (w₁+w₂)/2
        φ_p2 = aw·ps + (1-aw)·pw   # Atrial/ventricular adaptive fusion
    Temporal prior: ||v - v_prior||² (λ=0.05)

Final: Fourier smooth (6 harmonics) → Lanczos-3 warp → 50-bin PhaseMedian
```

---

## Key Parameters

| Parameter | APCA (Exp 1) | Paced (Exp 2) | Description |
|-----------|-------------|---------------|-------------|
| NB_REG | 100 | **25** | Registration bins |
| NB_PM | 100 | **50** | PhaseMedian bins |
| LN kernel | 21 | 21 | Local normalization window |
| λ_diffusion | 0.003 | 0.003 (ventricle) / 0.0005 (atrium) | Regularization strength |
| λ_prior | — | 0.05 | Temporal prior strength |
| α_C2 | 0.7 (φ-level) | 0.7 (loss-level) | C2 channel weight |
| N_harmonics | 15 / 12 | 8 / 6 | Fourier harmonics (prior / final) |

---

## Species-Specific ECG Parameters

### Guinea Pig (Cavia porcellus)

| Mode | HR range | R-peak prominence | R-peak distance | Stimulus distance |
|------|----------|-------------------|-----------------|-------------------|
| Sinus | 180–300 bpm | 3.0 | fps × 0.12 | — |
| Paced | 240–300 bpm | — | — | 100 frames |

### Rat (Rattus norvegicus)

| Mode | HR range | R-peak prominence | R-peak distance |
|------|----------|-------------------|-----------------|
| Sinus | 250–400 bpm | 2.0 | fps × 0.08 |
| Paced | 300–400 bpm | — | 80 frames |

### Mouse (Mus musculus)

| Mode | HR range | R-peak prominence | R-peak distance |
|------|----------|-------------------|-----------------|
| Sinus | 400–600 bpm | 1.5 | fps × 0.05 |
| Paced | 500–600 bpm | — | 50 frames |

> **Note**: Small-animal ECG QRS width shortens significantly with body size. The Pantompkins algorithm (designed for human ECG) is unreliable for rodents. This pipeline uses `scipy.signal.find_peaks` on raw ECG.

---

## Runtime Estimates (GPU: NVIDIA CUDA)

| Step | Time |
|------|------|
| Phase extraction | <1 s |
| Preprocessing + bin averaging | ~30 s |
| Contour segmentation | ~2 s |
| Pass 1 (25 bins × bidirectional) | ~5 min |
| Per-pixel phase offset | ~5 min |
| Pass 2 (25 bins × 4 registrations) | ~3 min |
| Warp + PhaseMedian | ~3 min |
| **Total** | **~16 min** |

---

## Output Metrics

| Metric | Description |
|--------|-------------|
| `f_diff` | Mean absolute frame-to-frame intensity difference (lower = better stabilization) |
| `edge_f` | f_diff restricted to edge region (<10px from mask boundary) |
| `center_f` | f_diff restricted to center region (>25px inside mask) |
| `upstroke` | Maximum AP waveform upstroke amplitude (preserved by PhaseMedian) |
| `e/c ratio` | Edge-to-center ratio (closer to 1.0 = uniform stabilization) |

---

## Performance Notes

### Paced (Exp 2) vs Sinus (Exp 1)

| Feature | Paced (Exp 2) | Sinus (Exp 1) |
|---------|--------------|---------------|
| ECG detection | Stimulus artifact | R-peak |
| Bin count | 25 (high SNR/bin) | 100 (high temporal resolution) |
| C2 integration | Joint loss function | Post-hoc φ averaging |
| Temporal prior | ✓ | — |
| Atrial-weak regularization | ✓ | — |
| Output channels | C1 + C2 | C1 only |

### When to use which pipeline

- **Experiment 1** (`pipeline_apca.py`): For legacy datasets processed with the original 100-bin φ-averaging approach. Suitable for sinus rhythm data where C2 structural information is used as supplementary guidance.
- **Experiment 2** (`pipeline_dual.py`): **Recommended for all new data**. The 25-bin joint optimization with bidirectional consensus provides superior SNR per bin, better C2 integration, and handles both sinus and paced rhythms via the `--paced` flag.

---

## Citation

If you use this code in your research, please cite:

> *[Paper title TBD]*. ECG-Gated SVF Diffeomorphic Registration for Motion-Compensated Dual-Dye Cardiac Fluorescence Imaging. (2026)

---

## License

MIT License

---

## Contact

For questions or collaboration, please open an issue on this repository.
