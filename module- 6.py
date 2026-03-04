"""
Module 6 — Lung Segmentation + Nodule Candidate Visualization
==============================================================
PURPOSE: Visualization and exploration tool.
UPGRADE: detect_nodule_candidates() now uses MONAI pretrained
         lung_nodule_ct_detection model (RetinaNet, LUNA16-trained)
         instead of HU thresholding. All other functions unchanged.

NOTE: First run downloads pretrained weights (~200MB) to MONAI cache.
      Subsequent runs use cached weights — no re-download needed.
"""
import numpy as np
import scipy.ndimage as ndimage
import cv2
import os
import pylidc as pl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ── MONAI imports for pretrained detector ──────────────────
import torch
import monai
from monai.bundle import ConfigParser, download
from monai.transforms import (
    Compose,
    ScaleIntensityRanged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    ToTensord,
)
from monai.data import MetaTensor
import tempfile

# ── Paths ──────────────────────────────────────────────────
BASE_DIR    = r"F:\lytics\lung-cancer-detection-main"
OUTPUT_IMG  = os.path.join(BASE_DIR, "lung_segmentation_output.png")
MONAI_CACHE = os.path.join(BASE_DIR, "monai_model_cache")
os.makedirs(MONAI_CACHE, exist_ok=True)

# ── Device ─────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# ── Lung segmentation ──────────────────────────────────────
def segment_lung(volume):
    """
    Correct lung segmentation with scanner artifact removal.

    Key decisions:
    - Set < -1000 to 0: removes -2048 scanner boundary artifacts
    - Threshold at -500: isolates air-filled lung spaces only
    - Filter > 100k voxels: removes trachea (~30-50k) and noise
    - Fill holes PER LUNG SEPARATELY: prevents mediastinum fill
      which caused the 13L bug in previous version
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
        print(f"  Keeping 2 largest (excluded trachea/bronchi)")

    print(f"  Using {len(valid)} lung components")

    lung_mask = np.zeros(volume.shape, dtype=bool)
    for idx in valid:
        single = labeled == idx
        single = ndimage.binary_fill_holes(single)
        lung_mask |= single

    del labeled
    return lung_mask


# ── MONAI pretrained nodule detection ─────────────────────
def load_monai_detector():
    """
    Downloads (first run only) and loads the MONAI pretrained
    lung_nodule_ct_detection model from MONAI Model Zoo.

    Model details:
    - Architecture: RetinaNet-style 3D detector
    - Trained on: LUNA16 dataset (888 CT scans)
    - Input: 1mm isotropic resampled CT volume
    - Output: bounding boxes + confidence scores
    """
    print("  Loading MONAI pretrained detector (downloading if first run)...")

    bundle_name = "lung_nodule_ct_detection"

    # Download bundle to our cache folder (skips if already cached)
    download(
        name=bundle_name,
        bundle_dir=MONAI_CACHE,
        source="monaihosting"
    )

    bundle_path = os.path.join(MONAI_CACHE, bundle_name)

    # Load inference config from the bundle
    config = ConfigParser()
    config.read_config(os.path.join(bundle_path, "configs", "inference.json"))

    # Override device to use our RTX 3090
    config["device"] = str(device)

    # Build the detector network from bundle config
    detector = config.get_parsed_content("detector")
    detector = detector.to(device)

    # Load pretrained weights
    ckpt_path = os.path.join(bundle_path, "models", "model.pt")
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(bundle_path, "models", "model.ts")

    # Load checkpoint — weights_only=False needed for MONAI bundles
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Get the raw state dict regardless of checkpoint format
    if "state_dict" in checkpoint:
        raw_sd = checkpoint["state_dict"]
    elif "network" in checkpoint:
        raw_sd = checkpoint["network"]
    else:
        raw_sd = checkpoint

    # Bundle config wraps model under "network." prefix — add it if missing.
    # This fixes the key mismatch between saved weights and bundle architecture.
    sample_key = next(iter(raw_sd.keys()))
    if not sample_key.startswith("network."):
        raw_sd = {"network." + k: v for k, v in raw_sd.items()}

    detector.load_state_dict(raw_sd)
    detector.eval()
    print("  Pretrained detector loaded successfully on", device)
    return detector, config


def resample_volume(volume, original_spacing, target_spacing=(1.0, 1.0, 1.0)):
    """
    Resample volume to target isotropic spacing (1mm x 1mm x 1mm).
    Required preprocessing for MONAI LUNA16 pretrained model.

    Args:
        volume: numpy array (H, W, D) in HU values
        original_spacing: tuple (pixel_spacing_mm, pixel_spacing_mm, slice_thickness_mm)
        target_spacing: target voxel spacing in mm (default 1mm isotropic)

    Returns:
        resampled_volume: numpy array at target spacing
        scale_factors: tuple used to map coordinates back to original space
    """
    orig_y, orig_x, orig_z = volume.shape
    orig_sy, orig_sx, orig_sz = original_spacing

    # Calculate new dimensions
    new_y = int(round(orig_y * orig_sy / target_spacing[0]))
    new_x = int(round(orig_x * orig_sx / target_spacing[1]))
    new_z = int(round(orig_z * orig_sz / target_spacing[2]))

    # scipy zoom factors
    zoom_y = new_y / orig_y
    zoom_x = new_x / orig_x
    zoom_z = new_z / orig_z

    print(f"  Resampling: {volume.shape} → ({new_y}, {new_x}, {new_z})")
    print(f"  Spacing: {original_spacing} → {target_spacing} mm")

    resampled = ndimage.zoom(
        volume.astype(np.float32),
        (zoom_y, zoom_x, zoom_z),
        order=1  # linear interpolation — fast and good enough for detection
    )

    # Scale factors to map resampled coords → original coords
    scale_factors = (
        orig_y / new_y,
        orig_x / new_x,
        orig_z / new_z
    )

    return resampled, scale_factors


def detect_nodule_candidates(volume, lung_mask,
                              pixel_spacing=0.65, slice_thickness=3.0,
                              confidence_threshold=0.3):
    """
    Detect nodule candidates using MONAI pretrained LUNA16 detector.

    Replaces HU thresholding with a learned 3D RetinaNet detector.
    Detects solid, part-solid, and ground glass nodules that HU
    thresholding cannot reliably find.

    Pipeline:
    1. Resample to 1mm isotropic (required by pretrained model)
    2. Clip + normalize HU values (model-expected preprocessing)
    3. Run MONAI detector inference on GPU
    4. Filter by confidence threshold
    5. Map bounding boxes back to original volume coordinates
    6. Return in same dict format as before (visualize() unchanged)

    Args:
        volume:               numpy (H, W, D) HU values
        lung_mask:            boolean numpy (H, W, D)
        pixel_spacing:        mm per pixel in xy plane
        slice_thickness:      mm per slice in z
        confidence_threshold: minimum detection confidence (0-1)
                              0.3 = balanced sensitivity/specificity
                              lower = more candidates (more false positives)
                              higher = fewer candidates (may miss nodules)
    """
    print(f"  Running MONAI pretrained nodule detector...")
    print(f"  Confidence threshold: {confidence_threshold}")

    # ── Step 1: Load pretrained detector ──────────────────
    try:
        detector, config = load_monai_detector()
    except Exception as e:
        print(f"  WARNING: MONAI detector failed to load: {e}")
        print(f"  Falling back to HU thresholding...")
        return _detect_candidates_fallback(volume, lung_mask,
                                           pixel_spacing, slice_thickness)

    # ── Step 2: Resample to 1mm isotropic ─────────────────
    original_spacing = (pixel_spacing, pixel_spacing, slice_thickness)
    try:
        resampled, scale_factors = resample_volume(volume, original_spacing)
    except Exception as e:
        print(f"  WARNING: Resampling failed: {e}")
        return _detect_candidates_fallback(volume, lung_mask,
                                           pixel_spacing, slice_thickness)

    # ── Step 3: Preprocess — clip and normalize HU ────────
    # LUNA16 model expects HU clipped to [-1024, +1024] normalized to [0, 1]
    clipped = np.clip(resampled, -1024, 1024).astype(np.float32)
    normalized = (clipped + 1024) / 2048.0  # maps [-1024,+1024] → [0,1]
    del clipped

    # Convert to tensor: (1, 1, H, W, D) — batch=1, channel=1
    # MONAI detector expects (C, H, W, D) then we add batch dim
    img_tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(device)
    del normalized
    print(f"  Input tensor shape: {img_tensor.shape}")

    # ── Step 4: Run inference ──────────────────────────────
    try:
        with torch.no_grad():
            # MONAI detection bundle returns list of dicts with 'box', 'label', 'score'
            outputs = detector(img_tensor)
    except Exception as e:
        print(f"  WARNING: Detector inference failed: {e}")
        print(f"  Falling back to HU thresholding...")
        del img_tensor
        torch.cuda.empty_cache()
        return _detect_candidates_fallback(volume, lung_mask,
                                           pixel_spacing, slice_thickness)

    del img_tensor
    torch.cuda.empty_cache()

    # ── Step 5: Parse detections ───────────────────────────
    # outputs is a list (one per batch item) of dicts
    # Each dict has keys: 'box' (N,6) in [x1,y1,z1,x2,y2,z2], 'score' (N,)
    candidates = []

    try:
        if len(outputs) == 0:
            print("  No detections returned by model")
            return candidates

        result = outputs[0]  # first (only) batch item

        # Key names from this bundle version: 'boxes' and 'labels_scores'
        boxes  = result['boxes'].cpu().numpy()         # shape (N, 6)
        scores = result['labels_scores'].cpu().numpy() # shape (N, num_classes)
        # labels_scores is per-class — take max score across classes for each box
        if scores.ndim == 2:
            scores = scores.max(axis=1)  # (N, C) → (N,)

        print(f"  Raw detections: {len(boxes)}")

        sy, sx, sz = scale_factors  # resampled → original coordinate scale

        for i, (box, score) in enumerate(zip(boxes, scores)):
            if score < confidence_threshold:
                continue

            # box is [x1, y1, z1, x2, y2, z2] in resampled space
            # MONAI RetinaNet uses (x,y,z) ordering — map to our (y,x,z)
            x1_r, y1_r, z1_r, x2_r, y2_r, z2_r = box

            # Map back to original volume coordinates
            y1 = int(np.clip(y1_r * sy, 0, volume.shape[0] - 1))
            y2 = int(np.clip(y2_r * sy, 0, volume.shape[0] - 1))
            x1 = int(np.clip(x1_r * sx, 0, volume.shape[1] - 1))
            x2 = int(np.clip(x2_r * sx, 0, volume.shape[1] - 1))
            z1 = int(np.clip(z1_r * sz, 0, volume.shape[2] - 1))
            z2 = int(np.clip(z2_r * sz, 0, volume.shape[2] - 1))

            # Ensure min < max (occasionally flipped in output)
            y1, y2 = min(y1, y2), max(y1, y2)
            x1, x2 = min(x1, x2), max(x1, x2)
            z1, z2 = min(z1, z2), max(z1, z2)

            y_span = max(y2 - y1 + 1, 1)
            x_span = max(x2 - x1 + 1, 1)
            z_span = max(z2 - z1 + 1, 1)

            diameter_mm = round(np.mean([
                y_span * pixel_spacing,
                x_span * pixel_spacing,
                z_span * slice_thickness
            ]), 1)

            # Estimate voxel count from bounding box volume
            size_vox = y_span * x_span * z_span

            candidates.append({
                'y':           (y1, y2),
                'x':           (x1, x2),
                'z':           (z1, z2),
                'size':        size_vox,
                'diameter_mm': diameter_mm,
                'z_center':    int((z1 + z2) // 2),
                'confidence':  round(float(score), 3)  # extra info vs old version
            })

            print(f"    Detection {i+1}: score={score:.3f} | "
                  f"z={z1}-{z2} | {diameter_mm}mm")

        candidates.sort(key=lambda c: c['confidence'], reverse=True)
        print(f"  After confidence filter (>={confidence_threshold}): "
              f"{len(candidates)} candidates")

    except Exception as e:
        print(f"  WARNING: Could not parse detector output: {e}")
        print(f"  Output structure: {type(outputs)}")
        if len(outputs) > 0:
            print(f"  Output keys: {outputs[0].keys() if hasattr(outputs[0], 'keys') else type(outputs[0])}")

    return candidates


def _detect_candidates_fallback(volume, lung_mask,
                                 pixel_spacing=0.65, slice_thickness=3.0):
    """
    Fallback HU thresholding detector — only used if MONAI fails.
    This is your original detect_nodule_candidates() logic preserved exactly.
    """
    print("  [FALLBACK] Using HU thresholding...")
    nodule_mask = (volume > -300) & (volume < 300) & lung_mask

    labeled, num = ndimage.label(nodule_mask)
    print(f"  Raw candidates: {num}")

    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    valid_ids = np.where((counts > 15) & (counts < 8000))[0]
    print(f"  After size filter: {len(valid_ids)}")

    candidates = []
    for comp_id in valid_ids:
        coords = np.where(labeled == comp_id)
        y_span = int(coords[0].max() - coords[0].min() + 1)
        x_span = int(coords[1].max() - coords[1].min() + 1)
        z_span = int(coords[2].max() - coords[2].min() + 1)
        max_span = max(y_span, x_span, z_span)
        min_span = min(y_span, x_span, z_span)
        if min_span == 0 or max_span > 5 * min_span:
            continue
        y1 = int(coords[0].min()); y2 = int(coords[0].max())
        x1 = int(coords[1].min()); x2 = int(coords[1].max())
        z1 = int(coords[2].min()); z2 = int(coords[2].max())
        diameter_mm = round(np.mean([
            y_span * pixel_spacing,
            x_span * pixel_spacing,
            z_span * slice_thickness
        ]), 1)
        candidates.append({
            'y': (y1, y2), 'x': (x1, x2), 'z': (z1, z2),
            'size': int(counts[comp_id]),
            'diameter_mm': diameter_mm,
            'z_center': int((z1 + z2) // 2)
        })
    candidates.sort(key=lambda c: c['size'], reverse=True)
    print(f"  After shape filter: {len(candidates)}")
    return candidates


# ── Radiologist annotations ────────────────────────────────
def get_radiologist_info(scan):
    all_boxes  = []
    z_coverage = {}

    try:
        nodules = scan.cluster_annotations()
        print(f"  Known radiologist nodules: {len(nodules)}")

        for ni, cluster in enumerate(nodules):
            try:
                ann     = cluster[0]
                bbox    = ann.bbox()
                z1, z2  = bbox[2].start, bbox[2].stop
                avg_mal = round(float(np.mean([a.malignancy for a in cluster])), 1)

                all_boxes.append({
                    'y':      (bbox[0].start, bbox[0].stop),
                    'x':      (bbox[1].start, bbox[1].stop),
                    'z':      (z1, z2),
                    'mal':    avg_mal,
                    'nodule': ni + 1
                })

                for z in range(z1, z2 + 1):
                    z_coverage[z] = z_coverage.get(z, 0) + 1

                print(f"    Nodule {ni+1}: z={z1}-{z2} | malignancy={avg_mal}/5")

            except Exception as e:
                print(f"    Nodule {ni+1}: error — {e}")

    except Exception as e:
        print(f"  Could not get annotations: {e}")

    best_z = max(z_coverage, key=z_coverage.get) if z_coverage else None
    if best_z:
        print(f"  Best z slice: {best_z} ({z_coverage[best_z]} nodules visible)")

    return all_boxes, best_z


# ── Visualization ──────────────────────────────────────────
def visualize(scan, volume, lung_mask, candidates, ann_boxes, best_z):
    D      = volume.shape[2]
    z_main = best_z if best_z is not None else D // 2
    z_top  = D // 4
    z_mid  = D // 2
    z_bot  = 3 * D // 4

    # Lung window: W=1500, L=-600
    LW = dict(vmin=-1350, vmax=150)

    fig = plt.figure(figsize=(24, 11))
    fig.patch.set_facecolor('#1a1a1a')

    def draw_slice(ax, z_idx, title,
                   show_cands=False, show_ann=False, show_boundary=False):
        orig    = volume[:, :, z_idx]
        mask    = lung_mask[:, :, z_idx]
        display = np.where(mask, orig, -1500)
        ax.imshow(display, cmap='gray', **LW)

        if show_boundary:
            boundary = mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(
                boundary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                cnt = cnt.squeeze()
                if cnt.ndim == 2 and len(cnt) > 2:
                    ax.plot(cnt[:, 0], cnt[:, 1],
                            'cyan', lw=0.8, alpha=0.7)

        if show_cands:
            for c in [c for c in candidates
                      if c['z'][0] <= z_idx <= c['z'][1]]:
                x1, x2 = c['x']
                y1, y2 = c['y']
                ax.add_patch(patches.Rectangle(
                    (x1, y1), x2-x1, y2-y1,
                    lw=1.5, edgecolor='red',
                    facecolor='red', alpha=0.15))
                ax.add_patch(patches.Rectangle(
                    (x1, y1), x2-x1, y2-y1,
                    lw=1.5, edgecolor='red', facecolor='none'))
                # Show confidence score if available (MONAI detections)
                if 'confidence' in c:
                    ax.text(x1, y2 + 10,
                            f"{c['confidence']:.2f}",
                            color='red', fontsize=6,
                            bbox=dict(boxstyle='round,pad=0.1',
                                      facecolor='black', alpha=0.6))

        if show_ann:
            for b in [b for b in ann_boxes
                      if b['z'][0] <= z_idx <= b['z'][1]]:
                x1, x2 = b['x']
                y1, y2 = b['y']
                ax.add_patch(patches.Rectangle(
                    (x1, y1), x2-x1, y2-y1,
                    lw=2, edgecolor='lime',
                    facecolor='lime', alpha=0.15))
                ax.add_patch(patches.Rectangle(
                    (x1, y1), x2-x1, y2-y1,
                    lw=2, edgecolor='lime', facecolor='none'))
                ax.text(x1, y1 - 4,
                        f"N{b['nodule']} {b['mal']}/5",
                        color='lime', fontsize=6,
                        bbox=dict(boxstyle='round,pad=0.1',
                                  facecolor='black', alpha=0.6))

        ax.set_title(title, color='white', fontsize=9, pad=4)
        ax.axis('off')

    # Row 1 ────────────────────────────────────────────────
    # Panel 1: Original CT
    ax1 = fig.add_subplot(2, 4, 1)
    ax1.imshow(volume[:, :, z_main], cmap='gray', **LW)
    ax1.set_title(f'Original CT (z={z_main})', color='white', fontsize=9)
    ax1.axis('off')

    # Panel 2: Lung mask
    ax2 = fig.add_subplot(2, 4, 2)
    ax2.set_facecolor('black')
    mask_rgb = np.zeros((*lung_mask[:, :, z_main].shape, 3))
    mask_rgb[lung_mask[:, :, z_main]] = [0.2, 0.5, 0.9]
    ax2.imshow(mask_rgb)
    ax2.set_title('Lung Mask\n(2 separate lobes = correct)',
                  color='white', fontsize=9)
    ax2.axis('off')

    # Panel 3: Segmented + boundary
    ax3 = fig.add_subplot(2, 4, 3)
    draw_slice(ax3, z_main,
               f'Segmented + Boundary (z={z_main})',
               show_boundary=True)

    # Panel 4: Auto (MONAI) vs radiologist comparison
    ax4 = fig.add_subplot(2, 4, 4)
    vis_c = [c for c in candidates
             if c['z'][0] <= z_main <= c['z'][1]]
    vis_a = [b for b in ann_boxes
             if b['z'][0] <= z_main <= b['z'][1]]
    draw_slice(ax4, z_main,
               f'Red=MONAI({len(vis_c)}) vs Green=Radiologist({len(vis_a)})\n'
               f'Best annotation slice (z={z_main})',
               show_cands=True, show_ann=True)
    ax4.legend(handles=[
        patches.Patch(facecolor='red',  label=f'MONAI ({len(vis_c)})'),
        patches.Patch(facecolor='lime', label=f'Radiologist ({len(vis_a)})')
    ], loc='lower right', fontsize=7,
       facecolor='#333', labelcolor='white')

    # Row 2: multi-depth ───────────────────────────────────
    for col, (zi, lbl) in enumerate([
            (z_top, f'Top (z={z_top})'),
            (z_mid, f'Middle (z={z_mid})'),
            (z_bot, f'Bottom (z={z_bot})')]):
        ax = fig.add_subplot(2, 4, 5 + col)
        draw_slice(ax, zi, lbl, show_cands=True, show_ann=True)

    # Panel 8: HU histogram
    ax_h = fig.add_subplot(2, 4, 8)
    lu   = np.where(lung_mask)
    samp = np.random.choice(len(lu[0]),
                             min(200000, len(lu[0])),
                             replace=False)
    hu   = volume[lu[0][samp], lu[1][samp], lu[2][samp]]
    hu   = hu[(hu > -1100) & (hu < 500)]
    ax_h.hist(hu, bins=100, color='steelblue', alpha=0.8, edgecolor='none')
    ax_h.axvline(-500, color='cyan',   lw=1.5, label='Lung air (-500)')
    ax_h.axvline(-100, color='orange', lw=1.5, label='Nodule min (-100)')
    ax_h.axvline(300,  color='red',    lw=1.5, label='Nodule max (+300)')
    ax_h.set_title('HU Distribution\n(lung region sample)',
                   color='white', fontsize=9)
    ax_h.set_xlabel('HU Value', color='white', fontsize=7)
    ax_h.set_ylabel('Count',    color='white', fontsize=7)
    ax_h.tick_params(colors='white', labelsize=6)
    ax_h.legend(fontsize=6, facecolor='#333', labelcolor='white')
    ax_h.set_facecolor('#2a2a2a')
    for sp in ax_h.spines.values():
        sp.set_edgecolor('#555')

    lung_L = np.sum(lung_mask) * scan.pixel_spacing**2 * scan.slice_thickness / 1e6
    plt.suptitle(
        f"Lung Segmentation — Patient: {scan.patient_id}  |  "
        f"Volume: {volume.shape}  |  Lung: ~{lung_L:.2f}L  |  "
        f"MONAI Auto: {len(candidates)}  |  Radiologist: {len(ann_boxes)}  |  "
        f"Lung Window W:1500 L:-600",
        color='white', fontsize=10, y=1.01
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_IMG, dpi=150, bbox_inches='tight',
                facecolor='#1a1a1a')
    plt.close()
    print(f"Visualization saved: {OUTPUT_IMG}")


# ── Main ───────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading patient scan...")
    scan = pl.query(pl.Scan)\
             .filter(pl.Scan.patient_id == "LIDC-IDRI-0078")\
             .first()

    if scan is None:
        print("Patient not found!")
        exit()

    volume = scan.to_volume(verbose=False)
    px = float(scan.pixel_spacing)
    st = float(scan.slice_thickness)

    print(f"Volume shape:    {volume.shape}")
    print(f"HU range:        {volume.min():.0f} to {volume.max():.0f}")
    print(f"Pixel spacing:   {px} mm")
    print(f"Slice thickness: {st} mm")

    print("\nSegmenting lungs...")
    lung_mask = segment_lung(volume)
    lung_L    = np.sum(lung_mask) * px * px * st / 1e6
    print(f"Lung voxels:     {np.sum(lung_mask):,}")
    print(f"Lung volume:     ~{lung_L:.2f} liters (normal = 4-6L)")
    if   lung_L > 8: print("  WARNING: too high")
    elif lung_L < 2: print("  WARNING: too low")
    else:            print("  Lung volume looks correct!")

    print("\nReading radiologist annotations...")
    ann_boxes, best_z = get_radiologist_info(scan)

    print("\nDetecting nodule candidates (MONAI pretrained detector)...")
    candidates = detect_nodule_candidates(volume, lung_mask, px, st,
                                          confidence_threshold=0.3)

    print(f"\nSummary:")
    print(f"  Auto-detected (MONAI): {len(candidates)}")
    print(f"  Radiologist-marked:    {len(ann_boxes)}")
    if ann_boxes and candidates:
        print(f"  False positive ratio: {len(candidates)/len(ann_boxes):.1f}x")
    if candidates:
        print(f"\n  Top 5 candidates:")
        for i, c in enumerate(candidates[:5]):
            conf_str = f" | conf={c['confidence']:.3f}" if 'confidence' in c else ""
            print(f"    {i+1}. {c['diameter_mm']}mm | "
                  f"size={c['size']}vox | "
                  f"z={c['z'][0]}-{c['z'][1]}{conf_str}")

    print("\nGenerating visualization...")
    visualize(scan, volume, lung_mask, candidates, ann_boxes, best_z)
    print("Done!")