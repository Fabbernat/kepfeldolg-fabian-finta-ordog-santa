import cv2
import numpy as np
from pathlib import Path

from algorithm import find_text_lines
from image_io import list_images

IMAGE_DIR = Path("sample_images")
GROUND_TRUTH_DIR = Path("ground_truth")

IOU_THRESHOLD = 0.5


def get_ground_truth(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_green = np.array([35, 60, 40])
    upper_green = np.array([90, 255, 255])

    mask = cv2.inRange(hsv, lower_green, upper_green)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    boxes = []

    for i in range(1, count):
        x, y, width, height, area = stats[i]

        if width >= 10 and height >= 5 and width > 1.2 * height:
            boxes.append((int(x), int(y), int(x + width), int(y + height)))

    return boxes


def get_predictions(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    light_text = np.median(gray) < 128

    lines = find_text_lines(gray, light_text)
    rotated = False

    if not lines:
        lines = find_text_lines(gray, not light_text)

    if not lines:
        trial = np.rot90(gray).copy()

        for polarity in (light_text, not light_text):
            lines = find_text_lines(trial, polarity)

            if lines:
                rotated = True
                break

    predictions = []

    for line in lines:
        left = min(box[0] for box in line)
        top = min(box[1] for box in line)
        right = max(box[2] for box in line)
        bottom = max(box[3] for box in line)

        if rotated:
            original_height = gray.shape[0]

            predictions.append(
                (top, original_height - right, bottom, original_height - left)
            )
        else:
            predictions.append((left, top, right, bottom))

    return predictions


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    if union == 0:
        return 0

    return intersection / union


def evaluate(ground_truth, predictions):
    matches = []

    for i, gt in enumerate(ground_truth):
        for j, prediction in enumerate(predictions):
            iou = calculate_iou(gt, prediction)

            if iou >= IOU_THRESHOLD:
                matches.append((iou, i, j))

    matches.sort(reverse=True)

    used_gt = set()
    used_predictions = set()

    tp = 0

    for iou, gt_index, prediction_index in matches:
        if gt_index not in used_gt and prediction_index not in used_predictions:
            tp += 1
            used_gt.add(gt_index)
            used_predictions.add(prediction_index)

    fp = len(predictions) - tp
    fn = len(ground_truth) - tp

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0

    return tp, fp, fn, precision, recall


def main():
    total_tp = 0
    total_fp = 0
    total_fn = 0

    files = sorted(
        p
        for p in GROUND_TRUTH_DIR.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )

    if not files:
        print("Nem találhatók megjelölt képek a ground_truth mappában.")
        return

    image_paths = list_images(IMAGE_DIR, include_categories=True) if IMAGE_DIR.is_dir() else []
    originals = {path.name.casefold(): path for path in reversed(image_paths)}
    for gt_path in files:

        original_path = None

        for extension in [".png", ".jpg", ".jpeg", ".bmp"]:
            original_path = originals.get((gt_path.stem + extension).casefold())
            if original_path is not None:
                break

        if original_path is None:
            print(f"Nem található eredeti kép: {gt_path.stem}")
            continue

        original = cv2.imread(str(original_path))
        marked = cv2.imread(str(gt_path))

        if original is None or marked is None:
            print(f"Nem sikerült beolvasni: {gt_path.name}")
            continue

        if original.shape[:2] != marked.shape[:2]:
            print(f"Eltérő képméret: {gt_path.name}")
            continue

        ground_truth = get_ground_truth(marked)
        predictions = get_predictions(original)

        tp, fp, fn, precision, recall = evaluate(ground_truth, predictions)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        print("\n==========", gt_path.name, "==========")

        print("\nTÉGLALAP-ALAPÚ EREDMÉNYEK")
        print("Kézi jelölések:", len(ground_truth))
        print("Algoritmus találatai:", len(predictions))
        print("TP:", tp)
        print("FP:", fp)
        print("FN:", fn)
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp > 0 else 0

    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn > 0 else 0

    print("\n========== ÖSSZESÍTÉS ==========")

    print("\nTÉGLALAP-ALAPÚ EREDMÉNYEK")
    print("TP:", total_tp)
    print("FP:", total_fp)
    print("FN:", total_fn)
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")


if __name__ == "__main__":
    main()
