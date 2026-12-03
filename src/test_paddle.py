from paddleocr import PaddleOCR

# Initialize PaddleOCR
ocr = PaddleOCR(
    lang="en"
)

# Test image
image_path = "icdar_dataset/images/img_1.jpg"

# Run OCR
results = ocr.predict(image_path)

print("\n==========================")
print("OCR RESULTS")
print("==========================")

for result in results:

    texts = result["rec_texts"]
    scores = result["rec_scores"]

    for text, score in zip(texts, scores):
        print(f"{text} | Confidence: {score:.2f}")