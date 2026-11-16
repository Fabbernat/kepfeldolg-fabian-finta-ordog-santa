"""Nyomtatott szöveg sor- és karakterjelölt-detektálása. Python 3.10+.

GUI: python tesseract.py
CLI: python tesseract.py kep.png --output eredmenyek
OCR (Optical Character Recognition): python tesseract.py kep.png --output eredmenyek --ocr --lang eng
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps


def read_image(path):
    # A Pillow kezeli az ékezetes Windows-útvonalakat és az EXIF-orientációt.
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
        bg = Image.new("RGBA", im.size, "white")
        bg.alpha_composite(im)
        return cv2.cvtColor(np.array(bg.convert("RGB")), cv2.COLOR_RGB2BGR)


def runs(mask):
    """Igaz szakaszok [kezdet, vég) indexekkel."""
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def union_box(boxes):
    x = min(b[0] for b in boxes)
    y = min(b[1] for b in boxes)
    right = max(b[0] + b[2] for b in boxes)
    bottom = max(b[1] + b[3] for b in boxes)
    return [int(x), int(y), int(right - x), int(bottom - y)]


def detect(image, method="otsu", median=False, min_area=3, gap=3,
           invert=False, ocr=False, lang="eng", tesseract_cmd=""):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if min(gray.shape) < 3:
        raise ValueError("Legalább 3×3 pixeles kép szükséges.")
    if median:
        gray = cv2.medianBlur(gray, 3)
    if method == "adaptive":
        block = min(51, min(gray.shape))
        if block % 2 == 0:
            block -= 1
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, block, 15)
    else:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if invert:
        binary = cv2.bitwise_not(binary)

    # Apró zajpontok törlése; a betűtestek és az ékezetek egyelőre külön komponensek.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    components = [tuple(map(int, s[:4])) for s in stats[1:]
                  if int(s[cv2.CC_STAT_AREA]) >= min_area]
    keep = np.zeros(n, dtype=np.uint8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[i] = 255
    clean = keep[labels]

    # Vízszintes vetület: minden sorban van-e előtérpixel? A függőleges zárás
    # összeköti az ékezetet a törzzsel, ha köztük legfeljebb 'gap' üres sor van.
    occupied = (np.count_nonzero(clean, axis=1) > 0).astype(np.uint8)[:, None]
    occupied = cv2.morphologyEx(occupied, cv2.MORPH_CLOSE,
                              np.ones((gap + 1, 1), np.uint8))[:, 0] > 0
    lines = []
    for y0, y1 in runs(occupied):
        parts = [b for b in components if y0 <= b[1] + b[3] / 2 < y1]
        if not parts:
            continue
        # Egy soron belül az x irányban átfedő komponenseket egyesítjük.
        # Így például az 'i' pontja és a betűteste közös téglalapot kap.
        parts.sort(key=lambda b: b[0])
        groups = []
        for box in parts:
            if groups and box[0] < groups[-1][0] + groups[-1][2]:
                groups[-1] = union_box([groups[-1], box])
            else:
                groups.append(list(box))
        line = {"id": len(lines) + 1, "bbox": union_box(groups),
                "text": None, "ocr_words": [],
                "characters": [{"id": i + 1, "bbox": b, "text": None}
                               for i, b in enumerate(groups)]}
        lines.append(line)

    warnings = ["A karakterdobozok geometriai jelöltek, nem garantált betűfelismerések."]
    ocr_status = "disabled"
    if ocr:
        try:
            import pytesseract
            if tesseract_cmd.strip():
                pytesseract.pytesseract.tesseract_cmd = tesseract_cmd.strip().strip('"')
            for line in lines:
                x, y, w, h = line["bbox"]
                pad = 12
                crop = cv2.copyMakeBorder(255 - clean[y:y+h, x:x+w],
                                          pad, pad, pad, pad,
                                          cv2.BORDER_CONSTANT, value=255)
                data = pytesseract.image_to_data(
                    crop, lang=lang, config="--psm 7", timeout=20,
                    output_type=pytesseract.Output.DICT)
                for i, word in enumerate(data["text"]):
                    if not word.strip():
                        continue
                    # A koordináták az eredeti kép terébe kerülnek vissza.
                    left = max(x, x + int(data["left"][i]) - pad)
                    top = max(y, y + int(data["top"][i]) - pad)
                    right = min(x+w, x + int(data["left"][i]) - pad + int(data["width"][i]))
                    bottom = min(y+h, y + int(data["top"][i]) - pad + int(data["height"][i]))
                    line["ocr_words"].append({"text": word,
                        "confidence": float(data["conf"][i]),
                        "bbox": [left, top, max(0, right-left), max(0, bottom-top)]})
                line["text"] = " ".join(w["text"] for w in line["ocr_words"])
            ocr_status = "completed"
        except Exception as exc:
            # Az opcionális OCR hibája esetén a geometriai eredmény megmarad.
            ocr_status = "failed_or_partial"
            warnings.append(f"OCR nem fejeződött be: {exc}")

    result = {"schema_version": 1, "image": {"width": image.shape[1], "height": image.shape[0]},
              "coordinate_system": "original image pixels; origin top-left; bbox=[x,y,width,height]",
              "parameters": {"threshold": method, "median": median, "min_area": min_area,
                             "line_gap": gap, "invert": invert},
              "ocr_status": ocr_status, "warnings": warnings,
              "line_count": len(lines),
              "character_candidate_count": sum(len(l["characters"]) for l in lines),
              "lines": lines}
    overlay = image.copy()
    for line in lines:
        x, y, w, h = line["bbox"]
        cv2.rectangle(overlay, (x, y), (x+w-1, y+h-1), (0, 170, 0), 2)
        cv2.putText(overlay, str(line["id"]), (x, max(12, y-3)),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 130, 0), 1)
        for char in line["characters"]:
            x, y, w, h = char["bbox"]
            cv2.rectangle(overlay, (x, y), (x+w-1, y+h-1), (0, 0, 230), 1)
    return result, overlay, clean


def save_results(folder, source, result, overlay, binary):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = Path(source).stem
    result["source"] = str(source)
    (folder / f"{stem}_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    Image.fromarray(cv2.cvtColor(src=overlay, code=cv2.COLOR_BGR2RGB)).save(folder / f"{stem}_boxes.png")
    Image.fromarray(binary).save(folder / f"{stem}_binary.png")


def gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import ImageTk
    import queue
    import threading

    root = tk.Tk()
    root.title("Nyomtatott szöveg – sorok és karakterjelöltek")
    root.geometry("1150x820")
    state = {}
    events = queue.Queue()
    method = tk.StringVar(value="otsu")
    median = tk.BooleanVar(value=False)
    invert = tk.BooleanVar(value=False)
    ocr = tk.BooleanVar(value=False)
    lang = tk.StringVar(value="eng")
    executable = tk.StringVar()
    area = tk.StringVar(value="3")
    gap = tk.StringVar(value="3")
    view = tk.StringVar(value="Dobozok")
    status = tk.StringVar(value="Nyiss meg egy képet. Zöld: sor; piros: karakterjelölt.")

    def display(*_):
        if "image" not in state:
            return
        if view.get() == "Bináris" and "binary" in state:
            img = Image.fromarray(255 - state["binary"])
        else:
            source = state.get("overlay", state["image"]) if view.get() == "Dobozok" else state["image"]
            img = Image.fromarray(cv2.cvtColor(source, cv2.COLOR_BGR2RGB))
        img.thumbnail((max(100, canvas.winfo_width()-12), max(100, canvas.winfo_height()-12)))
        state["photo"] = ImageTk.PhotoImage(img)
        canvas.delete("all")
        canvas.create_image(canvas.winfo_width()/2, canvas.winfo_height()/2,
                            image=state["photo"], anchor="center")

    def open_file():
        path = filedialog.askopenfilename(filetypes=[("Képek", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("Összes", "*.*")])
        if not path:
            return
        try:
            image = read_image(path)
            state.clear()
            state.update(path=path, image=image)
            status.set(f"{Path(path).name}: {image.shape[1]} × {image.shape[0]} pixel. Indítsd a feldolgozást.")
            display()
        except Exception as exc:
            messagebox.showerror("Képbetöltési hiba", str(exc))

    def process():
        if "image" not in state:
            messagebox.showinfo("Nincs kép", "Először nyiss meg egy képet.")
            return
        try:
            a, g = int(area.get()), int(gap.get())
            if a < 1 or not 0 <= g <= 100:
                raise ValueError()
        except ValueError:
            messagebox.showerror("Paraméterhiba", "Min. terület: pozitív egész. Sorközáthidalás: 0–100 pixel.")
            return
        options = dict(method=method.get(), median=median.get(), min_area=a,
                       gap=g, invert=invert.get(), ocr=ocr.get(), lang=lang.get(),
                       tesseract_cmd=executable.get())
        image = state["image"].copy()
        for button in buttons:
            button.configure(state="disabled")
        status.set("Feldolgozás folyamatban…")
        def worker():
            try:
                events.put((True, detect(image, **options)))
            except Exception as exc:
                events.put((False, str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def poll():
        try:
            ok, payload = events.get_nowait()
        except queue.Empty:
            root.after(100, poll)
            return
        for button in buttons:
            button.configure(state="normal")
        if ok:
            result, overlay, binary = payload
            state.update(result=result, overlay=overlay, binary=binary)
            status.set(f"{result['line_count']} sor; {result['character_candidate_count']} karakterjelölt. OCR: {result['ocr_status']}.")
            display()
            if result["ocr_status"] == "failed_or_partial":
                messagebox.showwarning("Opcionális OCR", result["warnings"][-1])
        else:
            status.set("A feldolgozás sikertelen.")
            messagebox.showerror("Feldolgozási hiba", payload)
        root.after(100, poll)

    def save():
        if "result" not in state:
            messagebox.showinfo("Nincs eredmény", "Előbb futtasd a feldolgozást.")
            return
        folder = filedialog.askdirectory(title="Eredmények célmappája")
        if folder:
            try:
                stem = Path(state["path"]).stem
                names = [f"{stem}_result.json", f"{stem}_boxes.png", f"{stem}_binary.png"]
                if any((Path(folder)/name).exists() for name in names):
                    if not messagebox.askyesno("Felülírás", "Létező eredményfájlokat írsz felül. Folytatod?"):
                        return
                save_results(folder, state["path"], state["result"], state["overlay"], state["binary"])
                status.set(f"JSON és két PNG elmentve: {folder}")
            except Exception as exc:
                messagebox.showerror("Mentési hiba", str(exc))

    bar = ttk.Frame(root, padding=8)
    bar.pack(fill="x")
    buttons = []
    for label, command in [("1. Kép megnyitása", open_file), ("2. Feldolgozás", process), ("3. Mentés", save)]:
        button = ttk.Button(bar, text=label, command=command)
        button.pack(side="left", padx=4)
        buttons.append(button)
    ttk.Combobox(bar, textvariable=view, values=["Dobozok", "Eredeti", "Bináris"], state="readonly", width=12).pack(side="left", padx=10)
    options = ttk.Frame(root, padding=8)
    options.pack(fill="x")
    ttk.Label(options, text="Küszöbölés:").pack(side="left")
    ttk.Combobox(options, textvariable=method, values=["otsu", "adaptive"], state="readonly", width=9).pack(side="left")
    ttk.Checkbutton(options, text="Medián 3×3", variable=median).pack(side="left", padx=8)
    ttk.Checkbutton(options, text="Világos szöveg", variable=invert).pack(side="left")
    for label, variable in [("Min. terület (px):", area), ("Sorközáthidalás (px):", gap)]:
        ttk.Label(options, text=label).pack(side="left", padx=5)
        ttk.Entry(options, textvariable=variable, width=5).pack(side="left")
    ocrbar = ttk.Frame(root, padding=8)
    ocrbar.pack(fill="x")
    ttk.Checkbutton(ocrbar, text="Opcionális Tesseract OCR", variable=ocr).pack(side="left")
    ttk.Label(ocrbar, text="Nyelv:").pack(side="left", padx=5)
    ttk.Entry(ocrbar, textvariable=lang, width=10).pack(side="left")
    ttk.Label(ocrbar, text="tesseract.exe útvonala (ha nincs PATH-ban):").pack(side="left", padx=5)
    ttk.Entry(ocrbar, textvariable=executable, width=40).pack(side="left", fill="x", expand=True)
    ttk.Label(root, textvariable=status, padding=8, wraplength=1100).pack(side="bottom", fill="x")
    canvas = tk.Canvas(root, bg="#e5e7eb", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    canvas.bind("<Configure>", display)
    view.trace_add("write", display)
    root.after(100, poll)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?")
    parser.add_argument("--output", default="results")
    parser.add_argument("--method", choices=["otsu", "adaptive"], default="otsu")
    parser.add_argument("--median", action="store_true")
    parser.add_argument("--invert", action="store_true")
    parser.add_argument("--min-area", type=int, default=3)
    parser.add_argument("--gap", type=int, default=3)
    parser.add_argument("--ocr", action="store_true")
    parser.add_argument("--lang", default="eng")
    parser.add_argument("--tesseract-cmd", default="")
    args = parser.parse_args()
    if args.min_area < 1 or not 0 <= args.gap <= 100:
        parser.error("--min-area >= 1 és 0 <= --gap <= 100 szükséges")
    if not args.image:
        gui()
    else:
        result, overlay, binary = detect(read_image(args.image), args.method, args.median,
                                         args.min_area, args.gap, args.invert,
                                         args.ocr, args.lang, args.tesseract_cmd)
        save_results(args.output, args.image, result, overlay, binary)
        print(f"{result['line_count']} sor, {result['character_candidate_count']} karakterjelölt. Mentés: {args.output}")
        for warning in result["warnings"]:
            print(warning)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Hiba: {error}", file=sys.stderr)
        sys.exit(1)
