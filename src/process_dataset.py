import easyocr
import json
import os
import cv2

# Initialize OCR
reader = easyocr.Reader(['en'])

# OCR corrections
corrections = {
    "DALL": "DELL"
}

image_folder = "dataset/images"

data = []

image_files = sorted(
    [
        f for f in os.listdir(image_folder)
        if f.lower().endswith(".jpg")
    ]
)

for image_name in image_files:

    image_path = os.path.join(
        image_folder,
        image_name
    )

    print(f"Processing {image_name}")

    try:

        # Read image
        img = cv2.imread(image_path)

        if img is None:
            continue

        # Convert to grayscale
        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        # Enlarge image 2x
        gray = cv2.resize(
            gray,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        # OCR with Beam Search
        results = reader.readtext(
            gray,
            decoder="beamsearch"
        )

        for result in results:

            bbox, text, confidence = result

            text = text.strip()

            # Apply corrections
            if text in corrections:
                text = corrections[text]

            # Keep good detections only
            if confidence >= 0.6 and len(text) > 2:

                data.append({
                    "image": image_name,
                    "text": text,
                    "confidence": float(confidence),
                    "bbox": [
                        [int(point[0]), int(point[1])]
                        for point in bbox
                    ]
                })

                print(
                    f"Text: {text} | "
                    f"Confidence: {confidence:.2f}"
                )

    except Exception as e:

        print(
            f"Error processing {image_name}: {e}"
        )

# Save OCR database
os.makedirs(
    "results",
    exist_ok=True
)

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

print("\n========================")
print(f"Saved {len(data)} OCR entries")
print("Results saved to results/ocr_results.json")
print("========================")