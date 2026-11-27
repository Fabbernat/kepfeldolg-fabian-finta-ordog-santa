"""Eredeti es detektalt kepek lapozhato osszehasonlitasa.
Futtatas: python algorithm.py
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


def find_text_lines(gray, light_text):
    source = cv2.bitwise_not(gray) if light_text else gray # átalakítja teljesen fekete-fehérré
    mask = cv2.adaptiveThreshold(
        source, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 9
    ) # src, maxValue, adaptiveMethod, thresholdType, blockSize
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x, y, width, height, area = stats.T
    valid = ((width >= 2) & (height >= 5) & (area >= 12)
             & (width <= 2.2 * height) & (height <= 18 * width)
             & (area >= 0.12 * width * height) & (height <= 0.30 * gray.shape[0]))
    valid[0] = False
    ids = np.flatnonzero(valid)
    if len(ids) < 3:
        return []

    # Join nearby marks on a separate mask. Keep original components for the boxes.
    text_mask = valid[labels].astype(np.uint8)
    typical_height = np.median(height[ids])
    kernel = np.ones((3, max(9, int(1.9 * typical_height) | 1)), np.uint8)
    joined = cv2.dilate(text_mask, kernel)
    _, regions, _, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)

    groups = {}
    for i in ids:
        patch = labels[y[i]:y[i] + height[i], x[i]:x[i] + width[i]]
        row, col = divmod(int(np.argmax(patch == i)), int(width[i]))
        region = regions[y[i] + row, x[i] + col]
        groups.setdefault(region, []).append(i)

    lines = []
    for group in groups.values():
        size = np.median(height[group])
        chars = [i for i in group if 0.55 * size <= height[i] <= 1.7 * size]
        if len(chars) < 3:
            continue
        bottom = y[chars] + height[chars]
        if np.std(bottom) > 0.29 * size: # emiatt nem ismeri fel a ferde szövegeket
            continue
        left, top = min(x[chars]), min(y[chars])
        right, end = max(x[chars] + width[chars]), max(bottom)
        if right - left < 1.5 * (end - top):
            continue

        boxes = []
        for i in chars:
            # Attach small marks above a body when their horizontal centre fits.
            centre = x + width / 2
            marks = np.flatnonzero(
                (area >= 3) & (height <= 0.42 * height[i])
                & (width <= max(width[i], 0.65 * height[i]))
                & (centre >= x[i]) & (centre < x[i] + width[i])
                & (y + height <= y[i]) & (y[i] - y - height <= 0.35 * height[i])
            )
            parts = [i, *(m for m in marks if m != 0)]
            boxes.append((int(min(x[parts])), int(min(y[parts])),
                          int(max(x[parts] + width[parts])), int(max(y[parts] + height[parts]))))
        lines.append(boxes)
    return lines


def detect_text(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    light_text = np.median(gray) < 128 # True, ha sötét a kép mediánja
    lines = find_text_lines(gray, light_text)
    turns = 0
    if not lines:
        for turns, trial in ((0, gray), (1, np.rot90(gray).copy())): # Ha nem álló a kép, megpróbáljuk forgatással
            polarities = (not light_text,) if turns == 0 else (light_text, not light_text)
            for polarity in polarities:
                lines = find_text_lines(trial, polarity)
                if lines:
                    break
            if lines:
                break

    result = cv2.cvtColor(np.rot90(gray, turns).copy(), cv2.COLOR_GRAY2BGR)
    for boxes in lines:
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(result, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), 1)
        left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
        right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
        cv2.rectangle(result, (left, top), (right - 1, bottom - 1), (0, 165, 255), 2) # négyzetek rajzolása
    return np.rot90(result, -turns).copy(), sum(map(len, lines)), len(lines)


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
    cv2.putText(canvas, f"{index + 1}/{total} | Karakterjeloltek: {components} | Sorok: {lines}",
                (5, new_height + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
    cv2.putText(canvas, "Jobbra nyil / N / Space: kovetkezo | Balra nyil / P: elozo | R: forgatas | Q / Esc: kilepes",
                (5, new_height + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (240, 240, 240), 1)
    return canvas


def save_results(files):
    folder = Path(__file__).resolve().parent / "results"
    folder.mkdir(parents=True, exist_ok=True)

    def write_if_missing(output, data):
        try:
            file = output.open("xb")
        except FileExistsError:
            return

        try:
            with file:
                file.write(data)
        except OSError:
            output.unlink(missing_ok=True)
            raise

        print(f"Mentve: {output.name}")

    for index, path in enumerate(files[:20], start=1):
        prefix = f"{index:02d}_{path.stem}"
        original_output = folder / f"{prefix}_eredeti{path.suffix}"
        result_output = folder / f"{prefix}_detektalt.png"

        try:
            # Az eredeti fájl másolása, újrakódolás nélkül.
            if not original_output.exists():
                write_if_missing(original_output, path.read_bytes())

            # A már meglévő eredményt nem számoljuk újra.
            if result_output.exists():
                continue

            image = cv2.imdecode(
                np.fromfile(str(path), dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if image is None:
                raise ValueError("A bemeneti kép nem olvasható.")

            result, _, _ = detect_text(image)
            ok, png = cv2.imencode(".png", result)
            if not ok:
                raise ValueError("A PNG-kódolás sikertelen.")

            write_if_missing(result_output, png.tobytes())

        except (OSError, ValueError, cv2.error) as error:
            print(f"Nem sikerült menteni ({path.name}): {error}")

def main():
    if DISPLAY_SCALE <= 0:
        raise ValueError("A MERET legyen pozitiv!")
    files = select_images(IMAGE_FOLDER, SELECTION_MODE, START_INDEX, IMAGE_COUNT)
    if not files:
        print("Nincs kep a kivalasztott tartomanyban.")
        return

    save_results(files)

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
                    print(f"Karakterjeloltek szama: {components}; szovegsorjeloltek szama: {lines}")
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
