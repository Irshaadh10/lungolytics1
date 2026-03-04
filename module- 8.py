"""
Module 8 — 3D Final End-to-End Prediction Pipeline
====================================================
PURPOSE: Given a patient ID, run the complete pipeline:
  CT scan → lung segmentation → MONAI nodule detection
  → 3D cube extraction → fusion model classification → risk score

PIPELINE:
  Step 1: Load CT volume via pylidc
  Step 2: Segment lungs (correct version — no 13L bug)
  Step 3: Detect nodule candidates (MONAI pretrained LUNA16 detector)
  Step 4: Extract 64x64x64 cube for each candidate
  Step 5: Classify each candidate with FusionModel3D (2-stream)
  Step 6: Patient-level decision + risk score + visualization

MODEL: lung_cancer_fusion_model_3d.pth (83.33% accuracy, malignant recall 0.82)
       This is module 4's best weights — copied as the official fusion model.

ARCHITECTURE RULE: FusionModel3D here must match module 7 EXACTLY.
                   Any mismatch causes wrong predictions silently.

SCALER RULE: fusion_scaler_clinical_3d.pkl must be applied before inference.
             Raw unscaled features give completely wrong predictions.
"""

import os
import joblib
import numpy as np
import torch
import torch.nn as nn
import scipy.ndimage as ndimage
from scipy.ndimage import binary_fill_holes
import pylidc as pl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ── MONAI imports ──────────────────────────────────────────
from monai.bundle import ConfigParser, download

# ── Device ─────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ── Paths ──────────────────────────────────────────────────
BASE_DIR    = r"F:\lytics\lung-detection-3d"
MODEL_PATH  = os.path.join(BASE_DIR, "lung_cancer_fusion_model_3d.pth")
SCALER_PATH = os.path.join(BASE_DIR, "fusion_scaler_clinical_3d.pkl")
MONAI_CACHE = os.path.join(r"F:\lytics\lung-cancer-detection-main",
                           "monai_model_cache")
OUTPUT_IMG  = os.path.join(BASE_DIR, "final_prediction_output_3d.png")


# ══════════════════════════════════════════════════════════
# 1. Lung segmentation — correct version (no 13L bug)
# ══════════════════════════════════════════════════════════
def segment_lung(volume):
    """
    Correct lung segmentation with scanner artifact removal.
    Identical to module 6 — the only correct version.
    """
    volume_clean = volume.astype(np.float32)
    volume_clean[volume_clean < -1000] = 0

    binary = volume_clean < -500
    del volume_clean

    labeled, num_features = ndimage.label(binary)
    del binary

    if num_features == 0:
        print("  WARNING: No components found, using full volume")
        return np.ones(volume.shape, dtype=bool)

    counts = np.bincount(labeled.ravel())
    counts[0] = 0

    valid = np.where(counts > 100000)[0]
    print(f"  Components > 100k voxels: {len(valid)}")

    if len(valid) == 0:
        valid = np.argsort(counts)[-2:]
        print("  WARNING: fallback to top 2 largest")
    elif len(valid) > 2:
        valid = valid[np.argsort(counts[valid])[-2:]]
        print("  Keeping 2 largest (excluded trachea/bronchi)")

    lung_mask = np.zeros(volume.shape, dtype=bool)
    for idx in valid:
        single = labeled == idx
        single = binary_fill_holes(single)
        lung_mask |= single

    del labeled
    return lung_mask


# ══════════════════════════════════════════════════════════
# 2. MONAI pretrained nodule detector
# ══════════════════════════════════════════════════════════
def load_monai_detector():
    """Load MONAI pretrained LUNA16 detector. Uses cached weights."""
    print("  Loading MONAI pretrained detector...")

    bundle_name = "lung_nodule_ct_detection"
    download(name=bundle_name, bundle_dir=MONAI_CACHE, source="monaihosting")

    bundle_path = os.path.join(MONAI_CACHE, bundle_name)
    config = ConfigParser()
    config.read_config(os.path.join(bundle_path, "configs", "inference.json"))
    config["device"] = str(device)

    detector = config.get_parsed_content("detector")
    detector = detector.to(device)

    ckpt_path = os.path.join(bundle_path, "models", "model.pt")
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(bundle_path, "models", "model.ts")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    if "state_dict" in checkpoint:
        raw_sd = checkpoint["state_dict"]
    elif "network" in checkpoint:
        raw_sd = checkpoint["network"]
    else:
        raw_sd = checkpoint

    sample_key = next(iter(raw_sd.keys()))
    if not sample_key.startswith("network."):
        raw_sd = {"network." + k: v for k, v in raw_sd.items()}

    detector.load_state_dict(raw_sd)
    detector.eval()
    print("  MONAI detector loaded successfully")
    return detector


def resample_volume(volume, original_spacing, target_spacing=(1.0, 1.0, 1.0)):
    """Resample to 1mm isotropic — required by MONAI LUNA16 model."""
    orig_y, orig_x, orig_z = volume.shape
    orig_sy, orig_sx, orig_sz = original_spacing

    new_y = int(round(orig_y * orig_sy / target_spacing[0]))
    new_x = int(round(orig_x * orig_sx / target_spacing[1]))
    new_z = int(round(orig_z * orig_sz / target_spacing[2]))

    print(f"  Resampling: {volume.shape} → ({new_y}, {new_x}, {new_z})")

    resampled = ndimage.zoom(
        volume.astype(np.float32),
        (new_y / orig_y, new_x / orig_x, new_z / orig_z),
        order=1
    )

    scale_factors = (orig_y / new_y, orig_x / new_x, orig_z / new_z)
    return resampled, scale_factors


def detect_candidates_monai(volume, lung_mask, pixel_spacing,
                             slice_thickness, confidence_threshold=0.3):
    """
    Detect nodule candidates using MONAI pretrained LUNA16 detector.
    Falls back to HU thresholding if MONAI fails.
    """
    try:
        detector = load_monai_detector()
    except Exception as e:
        print(f"  WARNING: MONAI failed ({e}), using HU fallback...")
        return _detect_candidates_fallback(volume, lung_mask,
                                           pixel_spacing, slice_thickness)

    try:
        resampled, scale_factors = resample_volume(
            volume, (pixel_spacing, pixel_spacing, slice_thickness))
    except Exception as e:
        print(f"  WARNING: Resampling failed ({e}), using HU fallback...")
        return _detect_candidates_fallback(volume, lung_mask,
                                           pixel_spacing, slice_thickness)

    normalized = (np.clip(resampled, -1024, 1024).astype(np.float32)
                  + 1024) / 2048.0
    img_tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(device)
    del normalized

    try:
        with torch.no_grad():
            outputs = detector(img_tensor)
    except Exception as e:
        print(f"  WARNING: Inference failed ({e}), using HU fallback...")
        del img_tensor
        torch.cuda.empty_cache()
        return _detect_candidates_fallback(volume, lung_mask,
                                           pixel_spacing, slice_thickness)

    del img_tensor
    torch.cuda.empty_cache()

    candidates = []
    try:
        if len(outputs) == 0:
            return candidates

        result = outputs[0]
        boxes  = result['boxes'].cpu().numpy()
        scores = result['labels_scores'].cpu().numpy()
        if scores.ndim == 2:
            scores = scores.max(axis=1)

        sy, sx, sz = scale_factors

        for box, score in zip(boxes, scores):
            if score < confidence_threshold:
                continue

            x1_r, y1_r, z1_r, x2_r, y2_r, z2_r = box

            y1 = int(np.clip(y1_r * sy, 0, volume.shape[0] - 1))
            y2 = int(np.clip(y2_r * sy, 0, volume.shape[0] - 1))
            x1 = int(np.clip(x1_r * sx, 0, volume.shape[1] - 1))
            x2 = int(np.clip(x2_r * sx, 0, volume.shape[1] - 1))
            z1 = int(np.clip(z1_r * sz, 0, volume.shape[2] - 1))
            z2 = int(np.clip(z2_r * sz, 0, volume.shape[2] - 1))

            y1, y2 = min(y1, y2), max(y1, y2)
            x1, x2 = min(x1, x2), max(x1, x2)
            z1, z2 = min(z1, z2), max(z1, z2)

            y_span = max(y2 - y1 + 1, 1)
            x_span = max(x2 - x1 + 1, 1)
            z_span = max(z2 - z1 + 1, 1)

            candidates.append({
                'y':           (y1, y2),
                'x':           (x1, x2),
                'z':           (z1, z2),
                'diameter_mm': round(np.mean([
                    y_span * pixel_spacing,
                    x_span * pixel_spacing,
                    z_span * slice_thickness]), 1),
                'z_center':    int((z1 + z2) // 2),
                'confidence':  round(float(score), 3)
            })

        candidates.sort(key=lambda c: c['confidence'], reverse=True)
        print(f"  MONAI detections (conf>={confidence_threshold}): "
              f"{len(candidates)}")

    except Exception as e:
        print(f"  WARNING: Could not parse MONAI output ({e})")

    return candidates


def _detect_candidates_fallback(volume, lung_mask,
                                 pixel_spacing=0.65, slice_thickness=3.0):
    """HU thresholding fallback — only used if MONAI fails."""
    print("  [FALLBACK] Using HU thresholding...")
    nodule_mask = (volume > -300) & (volume < 300) & lung_mask
    labeled, _  = ndimage.label(nodule_mask)
    counts      = np.bincount(labeled.ravel())
    counts[0]   = 0
    valid_ids   = np.where((counts > 15) & (counts < 8000))[0]

    candidates = []
    for comp_id in valid_ids:
        coords  = np.where(labeled == comp_id)
        y_span  = int(coords[0].max() - coords[0].min() + 1)
        x_span  = int(coords[1].max() - coords[1].min() + 1)
        z_span  = int(coords[2].max() - coords[2].min() + 1)
        max_dim = max(y_span, x_span, z_span)
        min_dim = min(y_span, x_span, z_span)
        if min_dim == 0 or max_dim > 5 * min_dim:
            continue
        y1 = int(coords[0].min()); y2 = int(coords[0].max())
        x1 = int(coords[1].min()); x2 = int(coords[1].max())
        z1 = int(coords[2].min()); z2 = int(coords[2].max())
        candidates.append({
            'y': (y1, y2), 'x': (x1, x2), 'z': (z1, z2),
            'diameter_mm': round(np.mean([
                y_span * pixel_spacing,
                x_span * pixel_spacing,
                z_span * slice_thickness]), 1),
            'z_center':   int((z1 + z2) // 2),
            'confidence': None
        })
    candidates.sort(key=lambda c: c['diameter_mm'], reverse=True)
    print(f"  HU fallback candidates: {len(candidates)}")
    return candidates


# ══════════════════════════════════════════════════════════
# 3. Extract 3D cube from candidate bounding box
# ══════════════════════════════════════════════════════════
def preprocess_candidate_3d(volume, bbox, target_size=64):
    """
    Extract and preprocess a 64x64x64 cube from candidate bounding box.

    Identical preprocessing to module 3 preprocess_cube():
      1. Clip HU to [-1000, +400]
      2. Normalize to [0, 1]
      3. Pad to cubic shape
      4. Zoom to 64x64x64

    This ensures inference uses the same preprocessing the model was trained on.
    """
    y1, y2 = bbox['y']
    x1, x2 = bbox['x']
    z1, z2 = bbox['z']

    # Extract 3D bounding box
    cube = volume[y1:y2, x1:x2, z1:z2].astype(np.float32)

    if cube.size == 0 or min(cube.shape) < 2:
        return None

    # Step 1 + 2: Clip and normalize — same as module 3
    cube = np.clip(cube, -1000, 400)
    cube = (cube + 1000) / 1400.0

    # Step 3: Pad to cubic shape
    d0, d1, d2 = cube.shape
    max_dim = max(d0, d1, d2)
    if d0 != max_dim or d1 != max_dim or d2 != max_dim:
        pad_d0 = ((max_dim - d0) // 2, (max_dim - d0 + 1) // 2)
        pad_d1 = ((max_dim - d1) // 2, (max_dim - d1 + 1) // 2)
        pad_d2 = ((max_dim - d2) // 2, (max_dim - d2 + 1) // 2)
        cube   = np.pad(cube, (pad_d0, pad_d1, pad_d2),
                        mode='constant', constant_values=0)

    # Step 4: Zoom to target_size x target_size x target_size
    if cube.shape[0] != target_size:
        zoom_factor = target_size / cube.shape[0]
        cube = ndimage.zoom(cube, zoom_factor, order=1)

    # Ensure exact shape
    if cube.shape != (target_size, target_size, target_size):
        cube = cube[:target_size, :target_size, :target_size]
        pad  = [(0, max(0, target_size - cube.shape[i])) for i in range(3)]
        cube = np.pad(cube, pad, mode='constant', constant_values=0)

    return cube.astype(np.float32)


# ══════════════════════════════════════════════════════════
# 4. FusionModel3D — must match module 7 exactly
# ══════════════════════════════════════════════════════════
class FusionModel3D(nn.Module):
    """
    2-stream 3D plain CNN fusion model.
    Architecture IDENTICAL to module 7 FusionModel3D.
    Any change here breaks weight loading silently.

    Stream 1: 3D CNN → 128 features
    Stream 2: Clinical (4 features) → 16 features
    Fusion:   concat(144) → 2 output classes
    """
    def __init__(self):
        super(FusionModel3D, self).__init__()

        self.cnn = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(16), nn.ReLU(inplace=True), nn.MaxPool3d(2),

            nn.Conv3d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32), nn.ReLU(inplace=True), nn.MaxPool3d(2),

            nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True), nn.MaxPool3d(2),
        )

        self.global_avg_pool = nn.AdaptiveAvgPool3d(1)
        self.flatten         = nn.Flatten()

        self.fc_image = nn.Sequential(
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

        self.fc_clinical = nn.Sequential(
            nn.Linear(4, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU()
        )

        self.fusion = nn.Sequential(
            nn.Linear(144, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 2)
        )

    def forward(self, img, clin):
        x         = self.global_avg_pool(self.cnn(img))
        x         = self.flatten(x)
        img_feat  = self.fc_image(x)
        clin_feat = self.fc_clinical(clin)
        return self.fusion(torch.cat((img_feat, clin_feat), dim=1))


# ══════════════════════════════════════════════════════════
# 5. Load model and scaler
# ══════════════════════════════════════════════════════════
print("\nLoading fusion model and scaler...")
model = FusionModel3D().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device,
                                 weights_only=False))
model.eval()
print(f"  Model loaded: {MODEL_PATH}")

scaler = joblib.load(SCALER_PATH)
print(f"  Scaler loaded: {SCALER_PATH}")


# ══════════════════════════════════════════════════════════
# 6. Visualization
# ══════════════════════════════════════════════════════════
def visualize_prediction(scan, volume, lung_mask,
                          candidates, results, patient_id):
    """
    4-panel visualization:
    - Original CT at best candidate z-slice
    - Lung mask
    - Detections colored by risk (red=malignant, green=benign)
    - Risk summary panel
    """
    if not candidates:
        print("  No candidates to visualize")
        return

    best_z = candidates[0]['z_center']
    LW     = dict(vmin=-1350, vmax=150)

    fig = plt.figure(figsize=(20, 5))
    fig.patch.set_facecolor('#1a1a1a')

    # Panel 1: Original CT
    ax1 = fig.add_subplot(1, 4, 1)
    ax1.imshow(volume[:, :, best_z], cmap='gray', **LW)
    ax1.set_title(f'Original CT (z={best_z})', color='white', fontsize=9)
    ax1.axis('off')

    # Panel 2: Lung mask
    ax2 = fig.add_subplot(1, 4, 2)
    mask_rgb = np.zeros((*lung_mask[:, :, best_z].shape, 3))
    mask_rgb[lung_mask[:, :, best_z]] = [0.2, 0.5, 0.9]
    ax2.imshow(mask_rgb)
    ax2.set_title('Lung Mask', color='white', fontsize=9)
    ax2.axis('off')

    # Panel 3: Detections colored by risk
    ax3 = fig.add_subplot(1, 4, 3)
    display = np.where(lung_mask[:, :, best_z],
                       volume[:, :, best_z], -1500)
    ax3.imshow(display, cmap='gray', **LW)

    for c, r in zip(candidates, results):
        if c['z'][0] <= best_z <= c['z'][1]:
            x1, x2 = c['x']
            y1, y2 = c['y']
            color  = 'red' if r['prediction'] == 'MALIGNANT' else 'lime'
            ax3.add_patch(patches.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                lw=2, edgecolor=color, facecolor=color, alpha=0.15))
            ax3.add_patch(patches.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                lw=2, edgecolor=color, facecolor='none'))
            ax3.text(x1, y1 - 4, f"{r['risk_pct']:.0f}%",
                     color=color, fontsize=7,
                     bbox=dict(boxstyle='round,pad=0.1',
                               facecolor='black', alpha=0.6))

    ax3.set_title(f'Detections (z={best_z})\nRed=Malignant  Green=Benign',
                  color='white', fontsize=9)
    ax3.axis('off')

    # Panel 4: Risk summary
    ax4 = fig.add_subplot(1, 4, 4)
    ax4.set_facecolor('#111')
    ax4.axis('off')

    max_risk  = max(r['risk_pct'] for r in results) if results else 0
    mal_count = sum(1 for r in results if r['prediction'] == 'MALIGNANT')

    if max_risk >= 80:
        color = 'red';    label = 'HIGH RISK'
    elif max_risk >= 50:
        color = 'orange'; label = 'MODERATE RISK'
    else:
        color = 'lime';   label = 'LOW RISK'

    ax4.text(0.5, 0.5,
             f"Patient: {patient_id}\n\n"
             f"Nodules found: {len(candidates)}\n"
             f"Malignant:     {mal_count}\n"
             f"Max risk:      {max_risk:.1f}%\n\n"
             f"{label}",
             transform=ax4.transAxes,
             color=color, fontsize=11,
             ha='center', va='center',
             bbox=dict(boxstyle='round', facecolor='#222', alpha=0.8))
    ax4.set_title('Risk Summary', color='white', fontsize=9)

    plt.suptitle(
        f"3D Pipeline — {patient_id} | "
        f"Candidates: {len(candidates)} | Max Risk: {max_risk:.1f}%",
        color='white', fontsize=10, y=1.01
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_IMG, dpi=150, bbox_inches='tight',
                facecolor='#1a1a1a')
    plt.close()
    print(f"  Visualization saved: {OUTPUT_IMG}")


# ══════════════════════════════════════════════════════════
# 7. Main prediction function
# ══════════════════════════════════════════════════════════
def predict_patient(patient_id,
                    subtlety=3.0, spiculation=2.0,
                    margin=3.0, texture=3.0):
    """
    Full end-to-end 3D prediction pipeline.

    Args:
        patient_id:   LIDC-IDRI patient ID e.g. "LIDC-IDRI-0078"
        subtlety:     default nodule subtlety score (1-5)
        spiculation:  default nodule spiculation score (1-5)
        margin:       default nodule margin score (1-5)
        texture:      default nodule texture score (1-5)

    Note: Clinical features are scaled with fusion_scaler_clinical_3d.pkl.
          Default values represent an average nodule when no annotation
          is available for auto-detected candidates.
    """
    print(f"\n{'='*60}")
    print(f"3D LUNG CANCER DETECTION — Patient: {patient_id}")
    print('='*60)

    # ── Step 1: Load scan ──────────────────────────────────
    print("\nStep 1: Loading CT volume...")
    scan = pl.query(pl.Scan)\
             .filter(pl.Scan.patient_id == patient_id)\
             .first()

    if scan is None:
        print("  ERROR: Patient not found!")
        return

    volume = scan.to_volume(verbose=False)
    px     = float(scan.pixel_spacing)
    st     = float(scan.slice_thickness)
    print(f"  Volume: {volume.shape} | Spacing: {px}mm | Thickness: {st}mm")

    # ── Step 2: Segment lungs ──────────────────────────────
    print("\nStep 2: Segmenting lungs...")
    lung_mask = segment_lung(volume)
    lung_L    = np.sum(lung_mask) * px * px * st / 1e6
    print(f"  Lung voxels: {np.sum(lung_mask):,} | Volume: ~{lung_L:.2f}L")

    # ── Step 3: Detect candidates ──────────────────────────
    print("\nStep 3: Detecting nodule candidates (MONAI)...")
    candidates = detect_candidates_monai(volume, lung_mask, px, st)
    print(f"  Candidates found: {len(candidates)}")

    if len(candidates) == 0:
        print("\n" + "="*60)
        print("🟢 NO CANCER DETECTED — No nodule candidates found")
        print("   Risk Level: LOW")
        print("   Recommendation: Routine annual screening")
        print("="*60)
        print("\n⚠️  AI-assisted screening only.")
        print("   Always consult a qualified radiologist.")
        return

    # ── Step 4 + 5: Extract 3D cube and classify ──────────
    print("\nStep 4: Extracting 3D cubes and classifying...")

    # Scale default clinical features once — same for all candidates
    raw_clin   = np.array([[subtlety, spiculation, margin, texture]],
                          dtype=np.float32)
    scaled_clin = scaler.transform(raw_clin)
    clin_tensor = torch.tensor(scaled_clin, dtype=torch.float32).to(device)

    results = []

    for i, candidate in enumerate(candidates):
        cube_3d = preprocess_candidate_3d(volume, candidate, target_size=64)

        if cube_3d is None:
            print(f"  Candidate {i+1}: skipped (empty patch)")
            continue

        # Shape: (1, 1, 64, 64, 64) — batch=1, channel=1
        img_tensor = torch.tensor(
            cube_3d, dtype=torch.float32
        ).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img_tensor, clin_tensor)
            probs  = torch.softmax(output, dim=1)[0]
            risk   = probs[1].item()

        prediction = "MALIGNANT" if risk >= 0.5 else "BENIGN"
        risk_pct   = risk * 100

        results.append({
            'candidate':  i + 1,
            'prediction': prediction,
            'risk_pct':   risk_pct,
            'diameter':   candidate['diameter_mm'],
            'z':          candidate['z_center'],
            'confidence': candidate.get('confidence')
        })

        conf_str = (f" | MONAI conf={candidate['confidence']:.3f}"
                    if candidate.get('confidence') else "")
        status   = "🔴" if prediction == "MALIGNANT" else "🟢"
        print(f"  {status} Candidate {i+1}: {prediction} | "
              f"Risk: {risk_pct:.1f}% | "
              f"Size: {candidate['diameter_mm']}mm | "
              f"z={candidate['z_center']}{conf_str}")

    if not results:
        print("\n🟢 NO CANCER DETECTED — All candidates skipped")
        return

    # ── Step 6: Patient-level decision ────────────────────
    max_risk       = max(r['risk_pct'] for r in results)
    mal_count      = sum(1 for r in results if r['prediction'] == 'MALIGNANT')
    highest_nodule = max(results, key=lambda r: r['risk_pct'])

    print(f"\n{'='*60}")
    print("FINAL DIAGNOSIS")
    print('='*60)
    print(f"  Nodules analyzed:    {len(results)}")
    print(f"  Malignant nodules:   {mal_count}")
    print(f"  Max malignancy risk: {max_risk:.1f}%")
    print(f"  Highest risk nodule: Candidate {highest_nodule['candidate']} "
          f"at z={highest_nodule['z']} ({highest_nodule['diameter']}mm)")
    print()

    if max_risk >= 80:
        print("🔴 CANCER DETECTED")
        print("   Risk Level: HIGH")
        print("   Recommendation: Urgent radiologist review required")
    elif max_risk >= 50:
        print("🟡 CANCER SUSPECTED")
        print("   Risk Level: MODERATE")
        print("   Recommendation: Follow-up CT scan recommended")
    else:
        print("🟢 NO CANCER DETECTED")
        print("   Risk Level: LOW")
        print("   Recommendation: Routine annual screening")

    print(f"\n{'='*60}")
    print("⚠️  AI-assisted screening tool only.")
    print("   Results must be confirmed by a qualified radiologist.")
    print("   Do not use for clinical diagnosis.")
    print('='*60)

    # ── Visualization ──────────────────────────────────────
    print("\nStep 5: Generating visualization...")
    visualize_prediction(scan, volume, lung_mask,
                         candidates, results, patient_id)
    print("\nDone!")
    return results


# ══════════════════════════════════════════════════════════
# 8. Run prediction
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    predict_patient(
        patient_id  = "LIDC-IDRI-0073",
        subtlety    = 1.0,
        spiculation = 2.0,
        margin      = 1.0,
        texture     = 1.0
    )