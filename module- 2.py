import pylidc as pl
import numpy as np

# Query all scans
scans = pl.query(pl.Scan).all()
print(f"Total scans found: {len(scans)}")

# Basic scan metadata from first scan
scan = scans[0]
print(f"\n--- First Scan Info ---")
print(f"Patient ID:      {scan.patient_id}")
print(f"Slice thickness: {scan.slice_thickness} mm")
print(f"Pixel spacing:   {scan.pixel_spacing} mm")

# -----------------------------------------------
# DATASET-WIDE STATISTICS (important for report)
# -----------------------------------------------

total_annotations = 0
nodule_counts = []
malignancy_scores = []
patients_with_nodules = 0
patients_without_nodules = 0

print("\nScanning all patients... (this may take a moment)")

for scan in scans:
    anns = scan.annotations
    total_annotations += len(anns)

    if len(anns) > 0:
        patients_with_nodules += 1
        nodule_counts.append(len(anns))

        for ann in anns:
            malignancy_scores.append(ann.malignancy)
    else:
        patients_without_nodules += 1

# Summary
print(f"\n--- Dataset Summary ---")
print(f"Total scans:                  {len(scans)}")
print(f"Patients WITH annotations:    {patients_with_nodules}")
print(f"Patients WITHOUT annotations: {patients_without_nodules}")
print(f"Total annotation objects:     {total_annotations}")

print(f"\n--- Nodule Statistics ---")
print(f"Avg annotations per patient (with nodules): {np.mean(nodule_counts):.2f}")
print(f"Max annotations in one patient:             {np.max(nodule_counts)}")
print(f"Min annotations in one patient:             {np.min(nodule_counts)}")

print(f"\n--- Malignancy Score Distribution (1=benign, 5=malignant) ---")
for score in range(1, 6):
    count = malignancy_scores.count(score)
    bar = '#' * (count // 2)
    print(f"  Score {score}: {count:4d}  {bar}")

# Threshold check — how many would be "malignant" at score >= 3
malignant_count = sum(1 for s in malignancy_scores if s >= 3)
benign_count    = sum(1 for s in malignancy_scores if s < 3)
print(f"\nUsing threshold >= 3 as malignant:")
print(f"  Malignant annotations: {malignant_count}")
print(f"  Benign annotations:    {benign_count}")