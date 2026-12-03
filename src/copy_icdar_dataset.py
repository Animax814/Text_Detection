import os
import shutil

# -----------------------------
# SOURCE FOLDERS
# -----------------------------
source_images = r"C:\Users\aanil\Downloads\archive (3)\ch4_training_images"

source_annotations = r"C:\Users\aanil\Downloads\archive (3)\ch4_training_localization_transcription_gt"

# -----------------------------
# DESTINATION FOLDERS
# -----------------------------
destination_images = "icdar_dataset/images"

destination_annotations = "icdar_dataset/annotations"

# Create folders if they don't exist
os.makedirs(destination_images, exist_ok=True)
os.makedirs(destination_annotations, exist_ok=True)

# -----------------------------
# Get all image files
# -----------------------------
image_files = sorted(
    os.listdir(source_images),
    key=lambda x: int(
        x.replace("img_", "").replace(".jpg", "")
    )
)

# -----------------------------
# Copy first 600 images
# -----------------------------
count = 0

for image in image_files[:600]:

    image_source = os.path.join(
        source_images,
        image
    )

    image_destination = os.path.join(
        destination_images,
        image
    )

    shutil.copy2(
        image_source,
        image_destination
    )

    annotation = "gt_" + image.replace(
        ".jpg",
        ".txt"
    )

    annotation_source = os.path.join(
        source_annotations,
        annotation
    )

    annotation_destination = os.path.join(
        destination_annotations,
        annotation
    )

    if os.path.exists(annotation_source):

        shutil.copy2(
            annotation_source,
            annotation_destination
        )

        count += 1

print("=" * 50)
print("Copied Images :", count)
print("Copied Annotations :", count)
print("=" * 50)