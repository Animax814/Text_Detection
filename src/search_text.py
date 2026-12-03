import json

query = input("Enter text to search: ").lower()

with open(
    "results/ocr_results.json",
    "r",
    encoding="utf-8"
) as f:
    data = json.load(f)

found = False

for item in data:

    if query in item["text"].lower():

        found = True

        print("\nFound Match")
        print("Image:", item["image"])
        print("Text:", item["text"])
        print("Confidence:", round(item["confidence"], 2))
        print("Bounding Box:", item["bbox"])

if not found:
    print("No match found")