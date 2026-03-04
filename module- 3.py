"""
Module 3 — 3D Nodule Extraction (Upgraded for 3D ResNet)
=========================================================
PURPOSE: Extract nodule cubes from LIDC-IDRI CT scans and save as
         64x64x64 3D numpy arrays for training the 3D ResNet fusion model.

CHANGE FROM 2D VERSION:
  - preprocess_slice() → preprocess_cube()
  - Saves full 64x64x64 cube instead of single 64x64 center slice
  - Everything else identical — same checkpoint, same CSVs, same loop

OUTPUT:
  F:\lytics\lung-detection-3d\dataset\cubes\nodule_0.npy  → shape (64,64,64)
  F:\lytics\lung-detection-3d\dataset\clinical.csv
  F:\lytics\lung-detection-3d\dataset\labels.csv
  F:\lytics\lung-detection-3d\dataset\extraction_checkpoint.txt
"""

import pylidc as pl
import numpy as np
import os
import cv2
import pandas as pd
import scipy.ndimage as ndimage
from scipy.ndimage import label, binary_fill_holes

# ── Paths ──────────────────────────────────────────────────
BASE_DIR = r"F:\lytics\lung-detection-3d"
CUBE_DIR = os.path.join(BASE_DIR, "dataset", "cubes")
os.makedirs(CUBE_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "dataset"), exist_ok=True)

print(f"Output folder: {BASE_DIR}")
print(f"Cubes folder:  {CUBE_DIR}")

# ── Checkpoint file — for crash recovery ──────────────────
CHECKPOINT_FILE = os.path.join(BASE_DIR, "dataset", "extraction_checkpoint.txt")

def get_last_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r") as f:
            return int(f.read().strip())
    return 0

def save_checkpoint(scan_idx):
    with open(CHECKPOINT_FILE, "w") as f:
        f.write(str(scan_idx))


# ── Core functions ─────────────────────────────────────────
def segment_lung(volume):
    """
    Correct lung segmentation with scanner artifact removal.
    Identical to module 6 — the only correct version.
    - Set <-1000 to 0: removes -2048 scanner artifacts
    - Threshold at -500: correct lung air range
    - np.bincount: fast, no freeze
    - Fill holes PER LUNG separately: prevents 13L mediastinum bug
    """
    volume_clean = volume.astype(np.float32)
    volume_clean[volume_clean < -1000] = 0

    binary = volume_clean < -500
    del volume_clean

    labeled, num_features = label(binary)
    del binary

    if num_features == 0:
        return np.ones(volume.shape, dtype=bool)

    counts = np.bincount(labeled.ravel())
    counts[0] = 0

    valid = np.where(counts > 100000)[0]

    if len(valid) == 0:
        valid = np.argsort(counts)[-2:]
    elif len(valid) > 2:
        valid = valid[np.argsort(counts[valid])[-2:]]

    lung_mask = np.zeros(volume.shape, dtype=bool)
    for idx in valid:
        single = labeled == idx
        single = binary_fill_holes(single)  # per lung — prevents 13L bug
        lung_mask |= single

    del labeled
    return lung_mask


def malignancy_label(nodule_cluster):
    """Average malignancy across ALL radiologists in the cluster."""
    scores = [ann.malignancy for ann in nodule_cluster]
    return 1 if np.mean(scores) >= 3 else 0


def get_clinical_features(nodule_cluster):
    """Average clinical features across ALL radiologists."""
    subtlety    = np.mean([ann.subtlety    for ann in nodule_cluster])
    spiculation = np.mean([ann.spiculation for ann in nodule_cluster])
    margin      = np.mean([ann.margin      for ann in nodule_cluster])
    texture     = np.mean([ann.texture     for ann in nodule_cluster])
    return [subtlety, spiculation, margin, texture]


def preprocess_cube(cube_3d, target_size=64):
    """
    Preprocess 3D nodule bounding box into a fixed 64x64x64 cube.

    Steps:
    1. Clip HU values to [-1000, +400] — removes artifacts
    2. Normalize to [0, 1] using same formula as 2D version
    3. Pad to cubic shape if bounding box is not already cubic
       (nodule bboxes are often rectangular, not cubic)
    4. Zoom/resample to exactly 64x64x64 using scipy.ndimage.zoom

    Args:
        cube_3d:     3D numpy array of HU values (any shape)
        target_size: output cube dimension (default 64 → 64x64x64)

    Returns:
        numpy array of shape (64, 64, 64), dtype float32, values [0,1]
    """
    cube = cube_3d.astype(np.float32)

    # Step 1: Clip HU — same range as 2D version
    cube = np.clip(cube, -1000, 400)

    # Step 2: Normalize to [0, 1] — same formula as 2D version
    cube = (cube + 1000) / 1400.0

    # Step 3: Pad to cubic shape
    # Nodule bounding boxes are often taller/wider than deep (z is thin)
    # We pad the shortest dimensions with zeros (background = 0 after norm)
    d0, d1, d2 = cube.shape
    max_dim = max(d0, d1, d2)

    # Only pad if not already cubic
    if d0 != max_dim or d1 != max_dim or d2 != max_dim:
        pad_d0 = (max_dim - d0) // 2, (max_dim - d0 + 1) // 2
        pad_d1 = (max_dim - d1) // 2, (max_dim - d1 + 1) // 2
        pad_d2 = (max_dim - d2) // 2, (max_dim - d2 + 1) // 2
        cube = np.pad(cube, (pad_d0, pad_d1, pad_d2),
                      mode='constant', constant_values=0)

    # Step 4: Zoom to target_size x target_size x target_size
    current_size = cube.shape[0]  # now cubic so all dims equal
    if current_size != target_size:
        zoom_factor = target_size / current_size
        cube = ndimage.zoom(cube, zoom_factor, order=1)  # linear interpolation

    # Ensure exact shape (zoom can be off by 1 pixel due to rounding)
    if cube.shape != (target_size, target_size, target_size):
        cube = cube[:target_size, :target_size, :target_size]
        # Pad if undersized
        pad_needed = [
            (0, max(0, target_size - cube.shape[i]))
            for i in range(3)
        ]
        cube = np.pad(cube, pad_needed, mode='constant', constant_values=0)

    return cube.astype(np.float32)


def has_dicom_files(scan):
    """
    Check if DICOM files actually exist for this scan
    before attempting to load — avoids wasting time on
    patients we don't have downloaded.
    """
    patient_path = os.path.join(
        r"F:\lytics\patient files\manifest-1771922231069\LIDC-IDRI",
        scan.patient_id
    )
    return os.path.exists(patient_path)


# ── Main extraction loop ───────────────────────────────────
scans = pl.query(pl.Scan).all()
print(f"\nTotal scans in database: {len(scans)}")

available = [s for s in scans if has_dicom_files(s)]
print(f"Scans available locally: {len(available)}")
print(f"Scans to skip (not downloaded): {len(scans) - len(available)}")

# Load existing data if resuming from checkpoint
clinical_rows = []
labels_list   = []
idx           = 0

start_from = get_last_checkpoint()
if start_from > 0:
    clinical_path = os.path.join(BASE_DIR, "dataset", "clinical.csv")
    labels_path   = os.path.join(BASE_DIR, "dataset", "labels.csv")
    if os.path.exists(clinical_path) and os.path.exists(labels_path):
        existing_clinical = pd.read_csv(clinical_path)
        existing_labels   = pd.read_csv(labels_path)
        clinical_rows = existing_clinical.values.tolist()
        labels_list   = existing_labels["label"].tolist()
        idx = len(labels_list)
        print(f"\nResuming from scan {start_from} | "
              f"Already extracted: {idx} nodules")
    else:
        print("\nCheckpoint found but CSVs missing — starting fresh")
        start_from = 0
else:
    print("\nStarting fresh 3D extraction...")

skipped_missing = 0
skipped_error   = 0
processed       = 0

for i, scan in enumerate(scans):

    # Skip already-processed scans (checkpoint resume)
    if i < start_from:
        continue

    # Skip patients we don't have downloaded
    if not has_dicom_files(scan):
        skipped_missing += 1
        save_checkpoint(i + 1)
        continue

    # Try to load and process this scan
    try:
        print(f"  Processing scan {i} ({scan.patient_id})...",
              end=" ", flush=True)
        volume    = scan.to_volume(verbose=False)
        lung_mask = segment_lung(volume)

        # Apply lung mask to volume
        lung_volume = volume.astype(np.float32).copy()
        lung_volume[~lung_mask] = -1000  # set outside lung to air HU

        nodules  = scan.cluster_annotations()
        processed += 1

        if len(nodules) == 0:
            print("No nodules found")
            save_checkpoint(i + 1)
            continue

        print(f"{len(nodules)} nodule cluster(s) found")

    except Exception as e:
        print(f"ERROR: {e}")
        skipped_error += 1
        save_checkpoint(i + 1)
        continue

    # Extract each nodule from this scan
    nodules_this_scan = 0
    for nodule_cluster in nodules:
        try:
            ann  = nodule_cluster[0]  # first annotation for bbox
            bbox = ann.bbox()

            # Extract 3D bounding box from lung volume
            cube_3d = lung_volume[
                bbox[0].start:bbox[0].stop,
                bbox[1].start:bbox[1].stop,
                bbox[2].start:bbox[2].stop
            ]

            # Skip empty or tiny cubes — need at least 5 voxels per dim
            if cube_3d.size == 0 or min(cube_3d.shape) < 5:
                continue

            # Preprocess: normalize + pad to cubic + zoom to 64x64x64
            cube_processed = preprocess_cube(cube_3d, target_size=64)

            # Verify shape before saving
            if cube_processed.shape != (64, 64, 64):
                print(f"    WARNING: unexpected shape "
                      f"{cube_processed.shape}, skipping")
                continue

            # Save 3D cube — shape (64, 64, 64)
            np.save(os.path.join(CUBE_DIR, f"nodule_{idx}.npy"),
                    cube_processed)

            # Save averaged clinical features + label
            clinical_rows.append(get_clinical_features(nodule_cluster))
            labels_list.append(malignancy_label(nodule_cluster))
            idx += 1
            nodules_this_scan += 1

        except Exception as e:
            continue

    print(f"    -> Saved {nodules_this_scan} nodules "
          f"from {scan.patient_id} (3D 64x64x64)")

    # Save checkpoint + CSVs after every scan
    clinical_df = pd.DataFrame(
        clinical_rows,
        columns=["subtlety", "spiculation", "margin", "texture"]
    )
    labels_df = pd.DataFrame(labels_list, columns=["label"])
    clinical_df.to_csv(
        os.path.join(BASE_DIR, "dataset", "clinical.csv"), index=False)
    labels_df.to_csv(
        os.path.join(BASE_DIR, "dataset", "labels.csv"),   index=False)
    save_checkpoint(i + 1)


# ── Final save + summary ───────────────────────────────────
clinical_df = pd.DataFrame(
    clinical_rows,
    columns=["subtlety", "spiculation", "margin", "texture"]
)
labels_df = pd.DataFrame(labels_list, columns=["label"])
clinical_df.to_csv(
    os.path.join(BASE_DIR, "dataset", "clinical.csv"), index=False)
labels_df.to_csv(
    os.path.join(BASE_DIR, "dataset", "labels.csv"),   index=False)
save_checkpoint(len(scans))

print(f"\n{'='*50}")
print(f"3D EXTRACTION COMPLETE")
print(f"{'='*50}")
print(f"Scans processed successfully: {processed}")
print(f"Skipped (not downloaded):     {skipped_missing}")
print(f"Skipped (load errors):        {skipped_error}")
print(f"Total nodules extracted:      {idx}")
if len(labels_list) > 0:
    mal = sum(labels_list)
    print(f"Malignant:                    {mal}")
    print(f"Benign:                       {len(labels_list) - mal}")
    print(f"\nCube shape: (64, 64, 64) — ready for 3D ResNet")
    print(f"Output folder: {BASE_DIR}")

# ── Verify one cube ────────────────────────────────────────
if idx > 0:
    sample = np.load(os.path.join(CUBE_DIR, "nodule_0.npy"))
    print(f"\nVerification — nodule_0.npy:")
    print(f"  Shape:  {sample.shape}")
    print(f"  Dtype:  {sample.dtype}")
    print(f"  Min:    {sample.min():.4f}")
    print(f"  Max:    {sample.max():.4f}")
    print(f"  Expected: shape=(64,64,64), dtype=float32, range=[0,1]")