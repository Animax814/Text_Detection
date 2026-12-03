import os
import json
import re
from rapidfuzz import fuzz

# -----------------------------
# Normalize text
# -----------------------------
def normalize(text):
    text = text.upper()
    text = re.sub(r'[^A-Z0-9]', '', text)
    return text

# -----------------------------
# Load OCR Results
# -----------------------------
with open(
    "results/ocr_results.json",
    "r",
    encoding="utf-8"
) as f:
    ocr_data = json.load(f)

# -----------------------------
# Group OCR by image
# -----------------------------
ocr_by_image = {}

for item in ocr_data:

    image = item["image"]

    if image not in ocr_by_image:
        ocr_by_image[image] = []

    ocr_by_image[image].append(
        normalize(item["text"])
    )

print("=" * 60)
print("OCR DATABASE")
print("=" * 60)

print("OCR Entries :", len(ocr_data))
print("Images Found :", len(ocr_by_image))

# -----------------------------
# Annotation Folder
# -----------------------------
annotation_folder = "dataset/annotations"

annotation_files = sorted(
    [
        f
        for f in os.listdir(annotation_folder)
        if f.endswith(".txt")
    ]
)

print("Annotation Files :", len(annotation_files))

# -----------------------------
# Metrics
# -----------------------------
TP = 0
FP = 0
FN = 0
TOTAL_GT = 0
TOTAL_OCR = 0

# -----------------------------
# Process Every Annotation File
# -----------------------------
for annotation_name in annotation_files:

    image_name = annotation_name.replace(
        "gt_",
        ""
    ).replace(
        ".txt",
        ".jpg"
    )

    gt_words = []

    annotation_path = os.path.join(
        annotation_folder,
        annotation_name
    )

    with open(
        annotation_path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            match = re.search(
                r'"(.*?)"',
                line
            )

            if match:

                gt_words.append(
                    normalize(
                        match.group(1)
                    )
                )

    TOTAL_GT += len(gt_words)

    if image_name in ocr_by_image:
        ocr_words = ocr_by_image[image_name]

    else:
        ocr_words = []
    TOTAL_OCR += len(ocr_words)
    # -----------------------------
    # Match OCR with Ground Truth
    # -----------------------------
    matched_gt = set()
    matched_ocr = set()

    for i, gt in enumerate(gt_words):

        best_score = 0
        best_index = -1

        for j, ocr in enumerate(ocr_words):

            if j in matched_ocr:
                continue

            score = max(
                fuzz.ratio(gt, ocr),
                fuzz.partial_ratio(gt, ocr),
                fuzz.token_set_ratio(gt, ocr)
            )

            if score > best_score:
                best_score = score
                best_index = j

        if best_score >= 85:

            TP += 1
            matched_gt.add(i)
            matched_ocr.add(best_index)

    FN += len(gt_words) - len(matched_gt)
    FP += len(ocr_words) - len(matched_ocr)

    print(
        image_name,
        "| TP:",
        len(matched_gt),
        "| FP:",
        len(ocr_words) - len(matched_ocr),
        "| FN:",
        len(gt_words) - len(matched_gt)
    )

# -----------------------------
# Final Results
# -----------------------------
print("\n" + "=" * 60)
print("TOTAL COUNTS")
print("=" * 60)

print("Ground Truth Words :", TOTAL_GT)
print("OCR Words          :", TOTAL_OCR)

print("TP =", TP)
print("FP =", FP)
print("FN =", FN)

# -----------------------------
# Calculate Metrics
# -----------------------------
precision = TP / (TP + FP) if (TP + FP) > 0 else 0

recall = TP / (TP + FN) if (TP + FN) > 0 else 0

f1 = (
    2 * precision * recall /
    (precision + recall)
    if (precision + recall) > 0
    else 0
)

accuracy = (
    TP / (TP + FP + FN)
    if (TP + FP + FN) > 0
    else 0
)

print("\n" + "=" * 60)
print("FINAL METRICS")
print("=" * 60)

print(f"Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall   : {recall:.4f} ({recall*100:.2f}%)")
print(f"F1 Score : {f1:.4f} ({f1*100:.2f}%)")