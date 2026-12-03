import os
import json
import time
from paddleocr import PaddleOCR

# =====================================================
# INITIALIZE PADDLEOCR
# =====================================================

ocr = PaddleOCR(
    lang="en",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False
)

# =====================================================
# FOLDERS
# =====================================================

IMAGE_FOLDER = "icdar_dataset/images"

OUTPUT_FILE = "results/paddle_results.json"

os.makedirs("results", exist_ok=True)

# =====================================================
# GET IMAGE LIST
# =====================================================

image_files = sorted(

    [
        f
        for f in os.listdir(IMAGE_FOLDER)
        if f.lower().endswith(".jpg")
    ],

    key=lambda x: int(
        x.replace("img_", "").replace(".jpg", "")
    )

)

print("=" * 60)
print("TOTAL IMAGES :", len(image_files))
print("=" * 60)

# =====================================================
# LOAD OLD RESULTS (Resume)
# =====================================================

ocr_results = []

processed_images = set()

if os.path.exists(OUTPUT_FILE):

    with open(
        OUTPUT_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        ocr_results = json.load(f)

    processed_images = {

        item["image"]

        for item in ocr_results

    }

    print(
        "Already Processed :",
        len(processed_images)
    )

start_time = time.time()

processed_count = len(processed_images)

total_images = len(image_files)
# =====================================================
# PROCESS IMAGES
# =====================================================

for image_name in image_files:

    # Skip already processed images
    if image_name in processed_images:
        continue

    image_path = os.path.join(
        IMAGE_FOLDER,
        image_name
    )

    processed_count += 1

    print(
        f"\n[{processed_count}/{total_images}] Processing : {image_name}"
    )

    try:
         results = ocr.predict(image_path)

         print("\n========================")
         print(type(results))
         print(results)
         print("========================")
         break

    except Exception as e:

        print(
            f"Error processing {image_name}"
        )

        print(e)
    # =====================================================
# AUTO SAVE + PROGRESS
# =====================================================

    # Save every 10 processed images
    if processed_count % 10 == 0:

        with open(
            OUTPUT_FILE,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                ocr_results,
                f,
                ensure_ascii=False
            )

        print(
            "\n>>> Auto Saved Successfully"
        )

    # -----------------------------
    # Time Estimation
    # -----------------------------
    elapsed = time.time() - start_time

    current_processed = processed_count - len(processed_images)

    if current_processed > 0:

        avg_time = elapsed / current_processed

        remaining_images = total_images - processed_count

        remaining_time = avg_time * remaining_images

        print(
            f"Elapsed Time   : {elapsed/60:.2f} min"
        )

        print(
            f"Remaining Time : {remaining_time/60:.2f} min"
        ) 
# =====================================================
# FINAL SAVE
# =====================================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        ocr_results,
        f,
        ensure_ascii=False
    )

# =====================================================
# SUMMARY
# =====================================================

total_time = time.time() - start_time

print("\n" + "=" * 60)
print("OCR PROCESSING COMPLETED")
print("=" * 60)

print("Total Images      :", total_images)
print("Processed Images  :", processed_count)
print("OCR Entries       :", len(ocr_results))  
print("Output File       :", OUTPUT_FILE)
print(f"Total Time        : {total_time/60:.2f} minutes")

print("=" * 60)