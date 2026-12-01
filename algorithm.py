"""Karakterek és szövegsorok detektálása képeken."""

import cv2
import numpy as np


def find_text_lines(gray, light_text):
    source = cv2.bitwise_not(gray) if light_text else gray

    mask = cv2.adaptiveThreshold(
        source, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 41, 9
    )

    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    x, y, width, height, area = stats.T

    valid = (
        (width >= 2) & (height >= 5) & (area >= 12)
        & (width <= 2.2 * height)
        & (height <= 18 * width)
        & (area >= 0.12 * width * height)
        & (height <= 0.30 * gray.shape[0])
    )

    valid[0] = False
    ids = np.flatnonzero(valid)

    if len(ids) < 3:
        return []

    text_mask = valid[labels].astype(np.uint8)
    typical_height = np.median(height[ids])

    kernel = np.ones(
        (3, max(9, int(1.9 * typical_height) | 1)),
        np.uint8
    )

    joined = cv2.dilate(text_mask, kernel)

    _, regions, _, _ = cv2.connectedComponentsWithStats(
        joined, connectivity=8
    )

    groups = {}

    for i in ids:
        patch = labels[
            y[i]:y[i] + height[i],
            x[i]:x[i] + width[i]
        ]

        row, col = divmod(
            int(np.argmax(patch == i)), int(width[i])
        )

        region = regions[y[i] + row, x[i] + col]
        groups.setdefault(region, []).append(i)

    lines = []

    for group in groups.values():
        size = np.median(height[group])

        chars = [
            i for i in group
            if 0.55 * size <= height[i] <= 1.7 * size
        ]

        if len(chars) < 3:
            continue

        bottom = y[chars] + height[chars]

        if np.std(bottom) > 0.29 * size:
            continue

        left, top = min(x[chars]), min(y[chars])
        right, end = max(x[chars] + width[chars]), max(bottom)

        if right - left < 1.5 * (end - top):
            continue

        boxes = []

        for i in chars:
            centre = x + width / 2

            marks = np.flatnonzero(
                (area >= 3)
                & (height <= 0.42 * height[i])
                & (width <= max(width[i], 0.65 * height[i]))
                & (centre >= x[i])
                & (centre < x[i] + width[i])
                & (y + height <= y[i])
                & (y[i] - y - height <= 0.35 * height[i])
            )

            parts = [i, *(m for m in marks if m != 0)]

            boxes.append((
                int(min(x[parts])),
                int(min(y[parts])),
                int(max(x[parts] + width[parts])),
                int(max(y[parts] + height[parts]))
            ))

        lines.append(boxes)

    return lines


def detect_text(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    light_text = np.median(gray) < 128
    lines = find_text_lines(gray, light_text)

    turns = 0

    if not lines:
        for turns, trial in (
            (0, gray),
            (1, np.rot90(gray).copy())
        ):
            polarities = (
                (not light_text,) if turns == 0
                else (light_text, not light_text)
            )

            for polarity in polarities:
                lines = find_text_lines(trial, polarity)

                if lines:
                    break

            if lines:
                break

    result = cv2.cvtColor(
        np.rot90(gray, turns).copy(),
        cv2.COLOR_GRAY2BGR
    )

    for boxes in lines:
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(
                result,
                (x1, y1), (x2 - 1, y2 - 1),
                (0, 255, 0), 1
            )

        left = min(b[0] for b in boxes)
        top = min(b[1] for b in boxes)
        right = max(b[2] for b in boxes)
        bottom = max(b[3] for b in boxes)

        cv2.rectangle(
            result,
            (left, top), (right - 1, bottom - 1),
            (0, 165, 255), 2
        )

    return (
        np.rot90(result, -turns).copy(),
        sum(map(len, lines)),
        len(lines)
    )


def detect_text_debug():
    return None