import easyocr
import json
import os

# Initialize OCR Reader
reader = easyocr.Reader(['en'])

# Images to process
image_files = [
    "100.jpg",
    "101.jpg",
    "102.jpg",
    "103.jpg",
    "104.jpg"
]

# Store all OCR results
data = []

# Process each image
for image_name in image_files:

    image_path = os.path.join("dataset", "images", image_name)

    print(f"\nProcessing: {image_name}")

    results = reader.readtext(image_path)

    for result in results:

        bbox, text, confidence = result

        print(f"Text: {text} | Confidence: {confidence:.2f}")

        # Keep only reliable detections
        if confidence >= 0.5 and text.strip() != "":

            data.append({
                "image": image_name,
                "text": text,
                "confidence": float(confidence),
                "bbox": [
                    [int(point[0]), int(point[1])]
                    for point in bbox
                ]
            })

# Save JSON file
with open(
    "results/ocr_results.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        data,
        f,
        indent=4,
        ensure_ascii=False
    )

print("\n===================================")
print(f"Saved {len(data)} OCR entries")
print("Results saved to results/ocr_results.json")
print("===================================")