import json

with open(
    "results/ocr_results.json",
    "r",
    encoding="utf-8"
) as f:
    data = json.load(f)

print("Total OCR Entries:", len(data))

# Sort by confidence
data = sorted(
    data,
    key=lambda x: x["confidence"]
)

print("\nLowest Confidence Predictions:\n")

for item in data[:50]:

    print(
        f'{item["image"]} | '
        f'{item["text"]} | '
        f'{item["confidence"]:.2f}'
    )