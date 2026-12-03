import json
import re
import cv2

# Ask question
question = input("Ask a question: ").lower()

# Load OCR database
with open(
    "results/ocr_results.json",
    "r",
    encoding="utf-8"
) as f:
    ocr_data = json.load(f)

# OCR corrections
corrections = {
    "daal": "dell",
    "dall": "dell",
    "dkia": "ikea",
    "noxia": "nokia"
}

# Common words to ignore
stop_words = {
    "show",
    "me",
    "find",
    "where",
    "is",
    "the",
    "a",
    "an",
    "what",
    "which",
    "are",
    "of",
    "in",
    "on",
    "at"
}

# Extract keywords
keywords = re.findall(
    r'\b[a-zA-Z0-9]+\b',
    question
)

keywords = [
    k for k in keywords
    if k not in stop_words
]

matches = []

# Search OCR database
for item in ocr_data:

    text = item["text"].lower()

    # Apply OCR corrections
    if text in corrections:
        text = corrections[text]

    text_words = set(
        re.findall(
            r'\b[a-zA-Z0-9]+\b',
            text
        )
    )

    if any(
        keyword in text_words
        for keyword in keywords
    ):

        item_copy = item.copy()
        item_copy["text"] = text.upper()

        matches.append(item_copy)

# Remove duplicates
unique_matches = []
seen = set()

for item in matches:

    key = (
        item["image"],
        item["text"]
    )

    if key not in seen:

        seen.add(key)
        unique_matches.append(item)

matches = unique_matches

# Display results
if matches:

    print(f"\nFound {len(matches)} matches:\n")

    for index, item in enumerate(
        matches,
        start=1
    ):

        print(f"Match {index}")
        print("Answer:", item["text"])
        print("Image:", item["image"])
        print(
            "Confidence:",
            round(item["confidence"], 2)
        )
        print(
            "Bounding Box:",
            item["bbox"]
        )

        print("-" * 50)

        image_path = (
            f"dataset/images/{item['image']}"
        )

        image = cv2.imread(
            image_path
        )

        if image is None:

            print(
                f"Could not open image: {image_path}"
            )
            continue

        bbox = item["bbox"]

        x1 = int(bbox[0][0] / 2)
        y1 = int(bbox[0][1] / 2)

        x2 = int(bbox[2][0] / 2)
        y2 = int(bbox[2][1] / 2)
        # Green rectangle
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        # Label
        cv2.putText(
            image,
            item["text"],
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            f"Match {index}: {item['text']}",
            image
        )

        print(
            "\nPress any key to see next result..."
        )

        cv2.waitKey(0)
        cv2.destroyAllWindows()

else:

    print("No answer found")