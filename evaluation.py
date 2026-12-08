import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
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


def collect_results():
    results = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    files = sorted(
        p
        for p in GROUND_TRUTH_DIR.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )

    if not files:
        raise ValueError("Nem találhatók megjelölt képek a ground_truth mappában.")

    image_paths = list_images(IMAGE_DIR, include_categories=True) if IMAGE_DIR.is_dir() else []
    originals = {path.name.casefold(): path for path in reversed(image_paths)}
    for gt_path in files:
        original_path = None

        for extension in [".png", ".jpg", ".jpeg", ".bmp"]:
            original_path = originals.get((gt_path.stem + extension).casefold())
            if original_path is not None:
                break

        if original_path is None:
            continue

        original = cv2.imread(str(original_path))
        marked = cv2.imread(str(gt_path))

        if original is None or marked is None:
            continue

        if original.shape[:2] != marked.shape[:2]:
            continue

        ground_truth = get_ground_truth(marked)
        predictions = get_predictions(original)

        tp, fp, fn, precision, recall = evaluate(ground_truth, predictions)

        results.append(
            {
                "name": gt_path.name,
                "ground_truth": len(ground_truth),
                "predictions": len(predictions),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
            }
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

    total_precision = total_tp / (total_tp + total_fp) if total_tp + total_fp > 0 else 0

    total_recall = total_tp / (total_tp + total_fn) if total_tp + total_fn > 0 else 0

    totals = {
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": total_precision,
        "recall": total_recall,
    }

    return results, totals


def show_evaluation_window(parent):
    try:
        results, totals = collect_results()
    except Exception as error:
        messagebox.showerror("Kiértékelési hiba", str(error), parent=parent)
        return

    if not results:
        messagebox.showwarning(
            "Kiértékelés", "Nem sikerült egyetlen képet sem kiértékelni.", parent=parent
        )
        return

    window = tk.Toplevel(parent)
    window.title("Szövegdetektálás - Kiértékelés")
    window.geometry("850x550")
    window.minsize(700, 450)

    main_frame = ttk.Frame(window, padding=20)
    main_frame.pack(fill="both", expand=True)

    title = ttk.Label(
        main_frame, text="Kiértékelés eredményei", font=("Arial", 18, "bold")
    )
    title.pack(pady=(0, 20))

    summary_frame = ttk.LabelFrame(
        main_frame, text="Összesített eredmények", padding=15
    )
    summary_frame.pack(fill="x", pady=(0, 20))

    summary_frame.columnconfigure((0, 1, 2, 3, 4), weight=1)

    summary_items = [
        ("TP", totals["tp"]),
        ("FP", totals["fp"]),
        ("FN", totals["fn"]),
        ("Precision", f'{totals["precision"] * 100:.2f}%'),
        ("Recall", f'{totals["recall"] * 100:.2f}%'),
    ]

    for i, (name, value) in enumerate(summary_items):
        ttk.Label(summary_frame, text=name, font=("Arial", 10)).grid(
            row=0, column=i, padx=8, pady=5
        )

        ttk.Label(summary_frame, text=str(value), font=("Arial", 16, "bold")).grid(
            row=1, column=i, padx=8, pady=5
        )

    table_frame = ttk.LabelFrame(main_frame, text="Képenkénti eredmények", padding=10)
    table_frame.pack(fill="both", expand=True)

    columns = (
        "image",
        "ground_truth",
        "predictions",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
    )

    table = ttk.Treeview(table_frame, columns=columns, show="headings")

    headings = {
        "image": "Kép",
        "ground_truth": "Kézi jelölés",
        "predictions": "Találatok",
        "tp": "TP",
        "fp": "FP",
        "fn": "FN",
        "precision": "Precision",
        "recall": "Recall",
    }

    widths = {
        "image": 190,
        "ground_truth": 90,
        "predictions": 90,
        "tp": 55,
        "fp": 55,
        "fn": 55,
        "precision": 90,
        "recall": 90,
    }

    for column in columns:
        table.heading(column, text=headings[column])
        table.column(column, width=widths[column], anchor="center")

    for result in results:
        table.insert(
            "",
            "end",
            values=(
                result["name"],
                result["ground_truth"],
                result["predictions"],
                result["tp"],
                result["fp"],
                result["fn"],
                f'{result["precision"] * 100:.2f}%',
                f'{result["recall"] * 100:.2f}%',
            ),
        )

    scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=table.yview)

    table.configure(yscrollcommand=scrollbar.set)

    table.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    close_button = ttk.Button(main_frame, text="Bezárás", command=window.destroy)
    close_button.pack(pady=(15, 0))
    return window


def main():
    root = tk.Tk()
    root.withdraw()
    try:
        window = show_evaluation_window(root)
        if window is not None:
            root.wait_window(window)
    finally:
        root.destroy()


if __name__ == "__main__":
    main()
