# Scene Text Detection and Recognition using YOLO11s and PARSeq

An end-to-end OCR framework for natural scene images. **YOLO11s** detects text regions, and **PARSeq** (Permutation-based Autoregressive Scene Text Recognition) recognizes the text in each cropped region. Trained and evaluated on the **ICDAR 2015** Scene Text Dataset.

## Pipeline

1. Input scene image (dataset image or camera)
2. Pre-processing (resize, normalization, denoising, contrast enhancement)
3. Text detection with YOLO11s (bounding boxes + confidence scores)
4. Cropping of detected text regions
5. Text recognition with PARSeq (transformer encoder-decoder)
6. Merge bounding boxes with recognized text to produce the final OCR output
7. Evaluation (Precision, Recall, F1-score, Word/Character Accuracy, mAP)

## Results (ICDAR 2015)

| Metric              | Value  |
|---------------------|--------|
| Precision           | 85.62% |
| Recall              | 85.62% |
| F1-score            | 85.62% |
| Overall Accuracy    | 82.57% |
| Word Accuracy       | 85.62% |
| Character Accuracy  | 96.93% |
| mAP                 | 85.62% |

The framework is compared against EasyOCR, PaddleOCR, Tesseract, and other detector/recognizer combinations in the paper.

## Tech Stack

- Python 3.x
- PyTorch
- Ultralytics (YOLO11s)
- PARSeq (https://github.com/baudm/parseq)
- OpenCV, NumPy, Pandas

## Project Structure

```
Text_Detection/
├── main.py              # inference script (rename to match yours)
├── weights/             # trained YOLO11s weights (best.pt)
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
git clone https://github.com/Animax814/Text_Detection.git
cd Text_Detection
python -m venv paddle_env
paddle_env\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py --image path/to/image.jpg
```

Replace with your actual script name and arguments. The output is the image with bounding boxes and recognized text.

## Dataset

ICDAR 2015 Scene Text Dataset (Challenge 4: Incidental Scene Text), available at https://rrc.cvc.uab.es/. The dataset is not included in this repository.

## Authors

- Mr. Suman
- Anil N
- Rakshith Sindhe E
- Rohit J

Department of Computer Science and Engineering, SJC Institute of Technology, Chikkaballapur, Karnataka, India.

## Citation

If you use this work, please cite the accompanying paper: *Deep Learning-Based Scene Text Recognition Using YOLO11s and PARSeq*.
