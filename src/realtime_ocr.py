import cv2 
import easyocr
import time

# Initialize EasyOCR
reader = easyocr.Reader(['en'], gpu=True)

# Open webcam
cap = cv2.VideoCapture(0)

# Webcam resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

frame_count = 0
process_every = 3

detected_results = []

prev_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    # Perform OCR only on selected frames
    if frame_count % process_every == 0:

        # Resize frame for faster OCR
        small_frame = cv2.resize(
            frame,
            (480, 360)
        )

        results = reader.readtext(
            small_frame,
            detail=1,
            paragraph=False,
            canvas_size=640,
            mag_ratio=1.0
        )

        detected_results = []

        for bbox, text, confidence in results:

            if confidence >= 0.3:

                # Scale bounding boxes to original frame
                x1 = int(bbox[0][0] * frame.shape[1] / 480)
                y1 = int(bbox[0][1] * frame.shape[0] / 360)

                x2 = int(bbox[2][0] * frame.shape[1] / 480)
                y2 = int(bbox[2][1] * frame.shape[0] / 360)

                detected_results.append(
                    (x1, y1, x2, y2, text, confidence)
                )

    # Draw previously detected results
    for x1, y1, x2, y2, text, confidence in detected_results:

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Calculate FPS
    current_time = time.time()
    fps = 1 / max(current_time - prev_time, 0.0001)
    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS: {fps:.2f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2
    )

    cv2.imshow("Optimized Real-Time OCR", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
