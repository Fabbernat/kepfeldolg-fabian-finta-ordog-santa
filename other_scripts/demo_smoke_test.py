"""Szintetikus működési ellenőrzések, nem valós adathalmazos kiértékelés."""
from pathlib import Path
import json
import tempfile

import cv2
import numpy as np

from tesseract import detect, read_image, save_results


def sample():
    image = np.full((280, 1100, 3), 255, dtype=np.uint8)
    texts = ["HELLO WORLD", "Text detection 123", "OpenCV Python"]
    for y, text in zip([65, 145, 225], texts):
        # Széthúzott karakterek: a tesztben ismert és egyértelmű dobozszám.
        x = 35
        for char in text:
            cv2.putText(image, char, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1, (0, 0, 0), 2, cv2.LINE_AA)
            x += 34
    return image, sum(len(t.replace(" ", "")) for t in texts)


def check_boxes(result):
    width, height = result["image"]["width"], result["image"]["height"]
    for line in result["lines"]:
        for box in [line["bbox"]] + [c["bbox"] for c in line["characters"]]:
            x, y, w, h = box
            assert 0 <= x < x+w <= width and 0 <= y < y+h <= height


def main():
    image, expected = sample()
    for method in ["otsu", "adaptive"]:
        result, overlay, binary = detect(image, method=method)
        assert result["line_count"] == 3, result["line_count"]
        assert result["character_candidate_count"] == expected, (result["character_candidate_count"], expected)
        check_boxes(result)
        dark_result, _, _ = detect(255-image, method="otsu", invert=True)
        assert dark_result["character_candidate_count"] == expected
    blank, _, _ = detect(np.full_like(image, 255))
    assert blank["line_count"] == 0
    # Külön komponensből álló ékezet és betűtest közös dobozt kapjon.
    accent = np.full((80, 100, 3), 255, dtype=np.uint8)
    accent[25:55, 30:40] = 0
    accent[19:22, 32:38] = 0
    accented, _, _ = detect(accent, gap=3)
    assert accented["line_count"] == 1 and accented["character_candidate_count"] == 1
    with tempfile.TemporaryDirectory() as folder:
        # Ékezetes útvonal és JSON-export ellenőrzése.
        from PIL import Image
        path = Path(folder) / "árvíztűrő.png"
        Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(path)
        assert np.array_equal(read_image(path), image)
        save_results(folder, path, result, overlay, binary)
        loaded = json.loads((Path(folder) / "árvíztűrő_result.json").read_text(encoding="utf-8"))
        assert loaded["line_count"] == 3
    print(f"OK: két küszöbölés, 3 sor/{expected} jelölt, üres kép, inverz kép, ékezetegyesítés, koordináták, Unicode-útvonal, export.")


if __name__ == "__main__":
    main()
