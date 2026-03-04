import pylidc as pl
import numpy as np
import cv2
import torch
import torch.nn as nn
import joblib
from scipy.ndimage import label, binary_fill_holes

# ── Paths (GPU system) ─────────────────────────────────────
BASE_DIR    = r"F:\lytics\lung-cancer-detection-main"
MODEL_PATH  = r"F:\lytics\lung-cancer-detection-main\lung_cancer_model.pth"
SCALER_PATH = r"F:\lytics\lung-cancer-detection-main\scaler.pkl"

# ── Device ─────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── Model architecture — must match 4_train_model.py EXACTLY
class MultiModalCNN(nn.Module):
    def __init__(self):
        super(MultiModalCNN, self).__init__()

        # 3 Conv layers with BatchNorm
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),                    # 64 -> 32

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),                    # 32 -> 16

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),                    # 16 -> 8
        )
        self.flatten = nn.Flatten()

        self.fc_image = nn.Sequential(
            nn.Linear(64 * 8 * 8, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

        self.fc_clinical = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )

        self.fc_combined = nn.Sequential(
            nn.Linear(128 + 16, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )

    def forward(self, img, clin):
        img_feat  = self.cnn(img)
        img_feat  = self.flatten(img_feat)
        img_feat  = self.fc_image(img_feat)
        clin_feat = self.fc_clinical(clin)
        combined  = torch.cat((img_feat, clin_feat), dim=1)
        return self.fc_combined(combined)

# ── Load model + scaler ────────────────────────────────────
print("Loading model and scaler...")
model = MultiModalCNN().to(device)
model.load_state_dict(torch.load(MODEL_PATH, weights_only=True, map_location=device))
model.eval()

scaler = joblib.load(SCALER_PATH)
print("Model and scaler loaded!")

# ── Helper functions ───────────────────────────────────────
def segment_lung(volume):
    """Same segmentation as used in training."""
    binary = volume < -400
    labeled, num_features = label(binary)
    if num_features == 0:
        return np.ones_like(binary)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    if len(counts) < 3:
        return np.ones_like(binary)
    top2 = np.argsort(counts)[-2:]
    lung_mask = np.isin(labeled, top2).astype(bool)
    lung_mask = binary_fill_holes(lung_mask)
    return lung_mask

def preprocess_slice(slice_2d):
    """Same preprocessing as training."""
    slice_2d = np.clip(slice_2d, -1000, 400)
    slice_2d = (slice_2d + 1000) / 1400.0
    slice_2d = cv2.resize(slice_2d.astype(np.float32), (64, 64))
    return slice_2d

def get_risk_level(max_prob):
    """Convert max malignancy probability to risk level."""
    if max_prob >= 0.75:
        return "HIGH"
    elif max_prob >= 0.50:
        return "MODERATE"
    else:
        return "LOW"

def get_clinical_features(nodule_cluster):
    """Average clinical features across ALL radiologists."""
    subtlety    = np.mean([ann.subtlety    for ann in nodule_cluster])
    spiculation = np.mean([ann.spiculation for ann in nodule_cluster])
    margin      = np.mean([ann.margin      for ann in nodule_cluster])
    texture     = np.mean([ann.texture     for ann in nodule_cluster])
    return [subtlety, spiculation, margin, texture]

# ── Main prediction function ───────────────────────────────
def predict_patient(patient_id):
    print(f"\n{'='*50}")
    print(f"Analyzing patient: {patient_id}")
    print(f"{'='*50}")

    # Find scan
    scans = pl.query(pl.Scan).filter(pl.Scan.patient_id == patient_id).all()
    if len(scans) == 0:
        print("Patient not found in database!")
        return

    scan = scans[0]

    # Load volume + segment lungs
    try:
        print("Loading CT volume and segmenting lungs...")
        volume      = scan.to_volume(verbose=False)
        lung_mask   = segment_lung(volume)
        lung_volume = volume * lung_mask
        nodules     = scan.cluster_annotations()
        print(f"Volume loaded: {volume.shape}")
    except Exception as e:
        print(f"Error loading scan: {e}")
        return

    if len(nodules) == 0:
        print("No annotated nodules found")
        print("\nFINAL RESULT: NO CANCER DETECTED (no nodules)")
        return

    print(f"Found {len(nodules)} nodule cluster(s). Analyzing...")

    nodule_predictions = []
    nodule_probs       = []

    for i, nodule_cluster in enumerate(nodules):
        try:
            ann  = nodule_cluster[0]
            bbox = ann.bbox()

            # Extract cube from lung-segmented volume
            cube = lung_volume[
                bbox[0].start:bbox[0].stop,
                bbox[1].start:bbox[1].stop,
                bbox[2].start:bbox[2].stop
            ]

            if cube.size == 0 or min(cube.shape) < 5:
                print(f"  Nodule {i+1}: skipped (too small)")
                continue

            # Preprocess image
            z_center = cube.shape[2] // 2
            slice_2d = cube[:, :, z_center].astype(np.float32)
            slice_2d = preprocess_slice(slice_2d)

            img_tensor = torch.tensor(slice_2d)\
                             .unsqueeze(0).unsqueeze(0)\
                             .to(device)               # (1, 1, 64, 64)

            # Clinical features — averaged + scaled
            raw_features = get_clinical_features(nodule_cluster)
            scaled       = scaler.transform([raw_features])
            clin_tensor  = torch.tensor(scaled, dtype=torch.float32).to(device)

            # Predict
            model.eval()
            with torch.no_grad():
                output   = model(img_tensor, clin_tensor)
                probs    = torch.softmax(output, dim=1)
                mal_prob = probs[0][1].item()
                pred     = 1 if mal_prob >= 0.5 else 0

            result = "MALIGNANT" if pred == 1 else "BENIGN"
            print(f"  Nodule {i+1}: {result} ({mal_prob*100:.1f}% malignancy probability)")

            nodule_predictions.append(pred)
            nodule_probs.append(mal_prob)

        except Exception as e:
            print(f"  Nodule {i+1}: error — {e}")
            continue

    if len(nodule_predictions) == 0:
        print("\nFINAL RESULT: Could not analyze any nodules")
        return

    # ── Patient level decision ─────────────────────────────
    max_prob    = max(nodule_probs)
    risk_level  = get_risk_level(max_prob)
    has_cancer  = any(p == 1 for p in nodule_predictions)

    print(f"\n{'='*50}")
    print(f"FINAL DIAGNOSIS")
    print(f"{'='*50}")

    if has_cancer:
        print(f"RESULT:     CANCER DETECTED")
        print(f"RISK LEVEL: {risk_level}")
        print(f"NODULES:    {sum(nodule_predictions)}/{len(nodule_predictions)} malignant")
        print(f"MAX PROB:   {max_prob*100:.1f}%")
    else:
        print(f"RESULT:     NO CANCER DETECTED")
        print(f"RISK LEVEL: {risk_level}")
        print(f"NODULES:    All {len(nodule_predictions)} nodule(s) benign")
        print(f"MAX PROB:   {max_prob*100:.1f}%")

    print(f"{'='*50}")
    return has_cancer, max_prob, risk_level

# ── Run prediction ─────────────────────────────────────────
predict_patient("LIDC-IDRI-0078")