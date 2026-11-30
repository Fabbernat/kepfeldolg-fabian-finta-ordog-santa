"""Automatic deskew and OCR orientation selection, usable from the Tkinter GUI.

Input and output: OpenCV BGR numpy image. No windows, no file I/O.
"""
import cv2
import numpy as np
import pytesseract
from pytesseract import Output

# Set only when Tesseract is installed in this Windows location.
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def forgatas(kep, szog, hatter=255, interpolacio=cv2.INTER_LINEAR):
    h, w = kep.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), szog, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    uj_w = int(np.ceil(w * cos + h * sin))
    uj_h = int(np.ceil(h * cos + w * sin))
    M[0, 2] += (uj_w - w) / 2
    M[1, 2] += (uj_h - h) / 2
    if kep.ndim == 3:
        hatter = (hatter,) * kep.shape[2]
    return cv2.warpAffine(
        kep, M, (uj_w, uj_h), flags=interpolacio,
        borderMode=cv2.BORDER_CONSTANT, borderValue=hatter
    )


def szog_becsles(kep):
    gray = cv2.cvtColor(kep, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    arany = min(1.0, 900 / max(h, w))
    if arany < 1:
        gray = cv2.resize(gray, None, fx=arany, fy=arany,
                          interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    db, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    good = np.zeros(db, dtype=np.uint8)
    for i in range(1, db):
        cw = stats[i, cv2.CC_STAT_WIDTH]
        ch = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        if 2 <= cw <= 100 and 3 <= ch <= 100 and area >= 5:
            good[i] = 255
    mask = good[labels]
    if np.count_nonzero(mask) < 50:
        return 0.0

    def pontszam(szog):
        rotated = forgatas(mask, szog, hatter=0,
                           interpolacio=cv2.INTER_NEAREST)
        projection = np.count_nonzero(rotated, axis=1).astype(np.float64)
        return float(np.sum(projection ** 2))

    coarse = np.arange(-90, 90.1, 2.0)
    best = float(max(coarse, key=pontszam))
    fine = np.arange(max(-90, best - 2), min(90, best + 2) + 0.01, 0.25)
    return float(max(fine, key=pontszam))


def ocr_pontszam(kep):
    rgb = cv2.cvtColor(kep, cv2.COLOR_BGR2RGB)
    try:
        data = pytesseract.image_to_data(
            rgb, lang="eng", config="--psm 11",
            output_type=Output.DICT, timeout=30
        )
    except (pytesseract.TesseractError,
            pytesseract.TesseractNotFoundError, RuntimeError) as error:
        print("OCR hiba:", error)
        return 0, 0.0
    confidences = []
    for word, confidence in zip(data["text"], data["conf"]):
        word = word.strip()
        confidence = float(confidence)
        if sum(c.isalnum() for c in word) >= 3 and confidence >= 35:
            confidences.append(confidence)
    return len(confidences), float(sum(confidences))


def legjobb_orientacio(kep):
    candidates = {
        0: kep,
        90: cv2.rotate(kep, cv2.ROTATE_90_CLOCKWISE),
        180: cv2.rotate(kep, cv2.ROTATE_180),
        270: cv2.rotate(kep, cv2.ROTATE_90_COUNTERCLOCKWISE),
    }
    scores = {angle: ocr_pontszam(candidate)
              for angle, candidate in candidates.items()}
    best_angle = max(scores, key=lambda angle: scores[angle][1])
    count, score = scores[best_angle]
    return candidates[best_angle], best_angle, count, score


def kiegyenesites(kep):
    """Return deskewed BGR image. Retain original if evidence is weak."""
    angle = szog_becsles(kep)
    print(f"Becsult korrekcios szog: {angle:.2f} fok")
    original_candidate, original_orientation, original_count, original_score = (
        legjobb_orientacio(kep)
    )
    rotated = kep.copy() if abs(angle) < 0.5 else forgatas(kep, angle)
    rotated_candidate, rotated_orientation, rotated_count, rotated_score = (
        legjobb_orientacio(rotated)
    )
    print(f"Eredeti: {original_count} szo, {original_score:.1f} pont; "
          f"forgatott: {rotated_count} szo, {rotated_score:.1f} pont")
    if (rotated_count >= 3
            and rotated_score > original_score * 1.25
            and rotated_score - original_score > 100):
        print(f"Alkalmazott szog: {angle:.2f}; "
              f"tovabbi orientacio: {rotated_orientation}")
        return rotated_candidate
    if original_count >= 3:
        print(f"Alkalmazott orientacio: {original_orientation}")
        return original_candidate
    print("Bizonytalan felismeres: eredeti kep marad")
    return kep.copy()
