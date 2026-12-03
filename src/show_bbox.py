import json
import cv2

query = input("Enter text to search: ").lower()

with open("results/ocr_results.json", "r", encoding="utf-8") as f:
    data = json.load(f)

for item in data:

    if query in item["text"].lower():

        image_path = f"dataset/images/{item['image']}"

        image = cv2.imread(image_path)

        bbox = item["bbox"]

        x1 = bbox[0][0]
        y1 = bbox[0][1]

        x2 = bbox[2][0]
        y2 = bbox[2][1]

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        cv2.putText(
            image,
            item["text"],
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Grounded Result", image)

        cv2.waitKey(0)
        cv2.destroyAllWindows()

        break