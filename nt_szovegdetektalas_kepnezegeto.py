"""Eredeti es detektalt kepek lapozhato osszehasonlitasa.
Futtatas: python nt_szovegdetektalas_kepnezegeto.py
Fuggosegek: python -m pip install opencv-python numpy
"""
from pathlib import Path
import cv2
import numpy as np

# ===================== ITT ÁLLÍTHATÓ =====================
SELECTION_MODE = "range"       # "range", "last", "recent"
START_INDEX = 1       # 1-től számozva; 11 esetén a 11. képtől indul
IMAGE_COUNT = 20
DISPLAY_SCALE = 1.2             # Megjelenítési nagyítás
MAX_WINDOW_WIDTH = 1500
MAX_WINDOW_HEIGHT = 850
MIN_GROUP_COMPONENTS = 5
MAX_COMPONENT_WIDTH = 100
MAX_COMPONENT_HEIGHT = 100
LIGHT_TEXT_ON_DARK = False
IMAGE_FOLDER = Path(__file__).resolve().parent / "sample-images"
# Első 10:       MOD = "range", KEZDO_SORSZAM = 1
# 11–20.:        MOD = "range", KEZDO_SORSZAM = 11
# Utolsó 10:     MOD = "last" (ábécés lista vége, növekvő sorrendben)
# Legfrissebb 10: MOD = "recent" (módosítási idő, legújabb elöl)
# =========================================================
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def select_images(folder, mode, start, count):
    if not folder.is_dir():
        raise FileNotFoundError(f"Nem talalhato a kepmappa: {folder}")
    if count < 1 or start < 1:
        raise ValueError("A DARAB es a KEZDO_SORSZAM legalabb 1 legyen!")
    files = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: (p.name.casefold(), p.name)
    )
    if mode == "range":
        return files[start - 1:start - 1 + count]
    if mode == "last":
        return files[-count:]
    if mode == "recent":
        return sorted(files, key=lambda p: (-p.stat().st_mtime_ns, p.name.casefold(), p.name))[:count]
    raise ValueError('A MOD erteke "range", "last" vagy "recent" lehet.')


def detect_text(image):
    # Geometric text candidates; stricter filtering can miss small or short text.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    working_gray = cv2.bitwise_not(gray) if LIGHT_TEXT_ON_DARK else gray
    blurred = cv2.GaussianBlur(working_gray, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
    )
    inverted = cv2.bitwise_not(binary)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(inverted, connectivity=8)
    components = []
    for i in range(1, count):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        if not (
                2 <= w <= MAX_COMPONENT_WIDTH
                and 3 <= h <= MAX_COMPONENT_HEIGHT
        ):
            continue
        if area < 12 or not (0.08 <= w / h <= 1.4) or area / (w * h) < 0.12: # ezeket lehet állítgatni
            continue
        components.append({"x": x, "y": y, "w": w, "h": h, "cx": x + w / 2, "cy": y + h / 2})
    components.sort(key=lambda k: k["x"])
    parent = list(range(len(components)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a = find(i)
        b = find(j)
        if a != b:
            parent[b] = a

    for i, a in enumerate(components):
        for j in range(i + 1, len(components)):
            b = components[j]
            gap = b["x"] - (a["x"] + a["w"])
            if gap > 1.5 * a["h"]:
                break
            height_ratio = min(a["h"], b["h"]) / max(a["h"], b["h"])
            vertical_offset = abs(a["cy"] - b["cy"])
            if (-0.2 * min(a["h"], b["h"]) <= gap
                    and height_ratio >= 0.6
                    and vertical_offset <= 0.3 * max(a["h"], b["h"])):
                union(i, j)
    groups = {}
    for i, component in enumerate(components):
        root = find(i)
        groups.setdefault(root, []).append(component)
    result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    lines = []
    for group in groups.values():
        if len(group) < MIN_GROUP_COMPONENTS:
            continue
        heights = np.array([k["h"] for k in group])
        baselines = np.array([k["y"] + k["h"] for k in group])
        typical_height = float(np.median(heights))
        if np.std(heights) / typical_height > 0.3:
            continue
        if np.std(baselines) / typical_height > 0.2:
            continue
        x1 = min(k["x"] for k in group)
        y1 = min(k["y"] for k in group)
        x2 = max(k["x"] + k["w"] for k in group)
        y2 = max(k["y"] + k["h"] for k in group)
        w = x2 - x1
        h = y2 - y1
        if w / h < 2.5:
            continue
        lines.append((x1, y1, x2, y2))
        for k in group:
            cv2.rectangle(result, (k["x"], k["y"]),
                          (k["x"] + k["w"], k["y"] + k["h"]), (0, 255, 0), 1)
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 165, 255), 2)
    return result, len(components), len(lines)


def get_display_size():
    # Ha elérhető a Tkinter, a képernyőhöz is igazítjuk az ablakot.
    width, height = MAX_WINDOW_WIDTH, MAX_WINDOW_HEIGHT
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        try:
            width = min(width, root.winfo_screenwidth() - 100)
            height = min(height, root.winfo_screenheight() - 150)
        finally:
            root.destroy()
    except Exception:
        pass
    return max(320, width), max(200, height)


def build_preview(image, result, index, total, components, lines, window_size):
    max_w, max_h = window_size
    h, w = image.shape[:2]
    scale = min(DISPLAY_SCALE, (max_w - 12) / (2 * w), (max_h - 90) / h)
    new_width, new_height = max(1, int(w * scale)), max(1, int(h * scale))
    canvas = np.full((new_height + 90, max(2 * new_width + 12, 320), 3), 35, dtype=np.uint8)
    for panel, x, title in ((image, 0, "Eredeti"), (result, new_width + 12, "Detektalt")):
        canvas[40:40 + new_height, x:x + new_width] = cv2.resize(panel, (new_width, new_height))
        cv2.putText(canvas, title, (x + 5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1)
    cv2.putText(canvas, f"{index + 1}/{total} | Komponensek: {components} | Sorok: {lines}",
                (5, new_height + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
    cv2.putText(canvas, "Jobbra nyil / N / Space: kovetkezo | Balra nyil / P: elozo | R: forgatas | Q / Esc: kilepes",
                (5, new_height + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (240, 240, 240), 1)
    return canvas



def main():
    if DISPLAY_SCALE <= 0:
        raise ValueError("A MERET legyen pozitiv!")
    files = select_images(IMAGE_FOLDER, SELECTION_MODE, START_INDEX, IMAGE_COUNT)
    if not files:
        print("Nincs kep a kivalasztott tartomanyban.")
        return
    print(f"Kivalasztott kepek ({len(files)}):")
    for i, path in enumerate(files, 1):
        print(f"  {i}. {path.name}")
    print("Kattints a kepablakra! Jobbra nyil / N / szokoz: kovetkezo; balra nyil / P: elozo; R: forgatas; Q / Esc: kilepes.")
    window = "Szovegdetektalas - kepnezegeto"
    window_size = get_display_size()
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    rotations = {}
    index = 0
    refresh = True
    try:
        while True:
            if refresh:
                path = files[index]
                print(f"\n[{index + 1}/{len(files)}] {path.name}")
                try:
                    # Az imdecode az ékezetes Windows-útvonalakat is kezeli.
                    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError("Nem sikerult beolvasni a kepet.")
                except (OSError, ValueError, cv2.error) as error:
                    print(f"Beolvasasi hiba: {error}")
                    canvas = np.full((180, 700, 3), 35, dtype=np.uint8)
                    cv2.putText(canvas, "Nem olvashato a kep. Jobbra nyil / N / Space: tovabb | Balra nyil / P: vissza | Q: kilepes",
                                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
                else:
                    image = np.ascontiguousarray(np.rot90(image, -rotations.get(path, 0)))
                    result, components, lines = detect_text(image)
                    print(f"Komponensek szama: {components}; szovegsorjeloltek szama: {lines}")
                    canvas = build_preview(image, result, index, len(files), components, lines, window_size)
                cv2.imshow(window, canvas)
                cv2.setWindowTitle(window, f"{index + 1}/{len(files)} - {path.name}")
                refresh = False
            key = cv2.waitKeyEx(50)
            if key in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (32, ord("n"), ord("N"), 2555904, 65363, 16777236):
                index = (index + 1) % len(files)
                refresh = True
            elif key in (ord("r"), ord("R")):
                rotations[files[index]] = (rotations.get(files[index], 0) + 1) % 4
                refresh = True
            elif key in (ord("p"), ord("P"), 2424832, 65361, 16777234):
                index = (index - 1) % len(files)
                refresh = True
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
