import cv2
import pytesseract
from pytesseract import Output
import sys
import json
from pathlib import Path
import numpy as np
import ctypes
import tkinter as tk

# A Windows kijelzőméretezésének kezelése.
if sys.platform == "win32":
    ctypes.windll.user32.SetProcessDPIAware()

# Ha a Tesseract nincs a PATH-ban, add meg a valódi telepítési helyét:
if Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").is_file():
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def contains_text(kep, threshold=70.0, *, sorok=None):
    """
    Visszatérés:
        contains_text: bool
        score: a legerősebb OCR-szövegjelölt pontszáma (0–100)

    A score nem a szöveg jelenlétének vagy hiányának valószínűsége.
    """
    if kep is None or kep.size == 0:
        raise ValueError("Nem kaptunk érvényes képet.")

    if not 0 <= threshold <= 100:
        raise ValueError("A küszöbértéknek 0 és 100 között kell lennie.")

    # Az OpenCV BGR színsorrendjét RGB-re alakítjuk.
    if kep.ndim == 3:
        ocr_kep = cv2.cvtColor(kep, cv2.COLOR_BGR2RGB)
    else:
        ocr_kep = kep

    adatok = pytesseract.image_to_data(
        ocr_kep,
        lang="eng",
        config="--psm 11",
        output_type=Output.DICT,
        timeout=30,
    )

    pontszamok = []

    csoportok = {}
    for i, (szoveg, confidence) in enumerate(zip(adatok["text"], adatok["conf"])):
        szoveg = szoveg.strip()
        pontszam = float(confidence)

        # Legalább két betűt/számjegyet tartalmazó jelölteket vizsgálunk.
        karakterek_szama = sum(karakter.isalnum() for karakter in szoveg)

        if karakterek_szama >= 2 and pontszam >= 0:
            pontszamok.append(pontszam)

        if szoveg and pontszam >= 0:
            kulcs = tuple(adatok[k][i] for k in ("page_num", "block_num", "par_num", "line_num"))
            csoportok.setdefault(kulcs, []).append(i)

    if sorok is not None:
        for indexek in csoportok.values():
            if not any(float(adatok["conf"][i]) >= threshold and
                       sum(c.isalnum() for c in adatok["text"][i]) >= 2 for i in indexek):
                continue
            dobozok = [tuple(int(adatok[k][i]) for k in ("left", "top", "width", "height"))
                       for i in indexek]
            x = min(b[0] for b in dobozok)
            y = min(b[1] for b in dobozok)
            jobb = max(b[0] + b[2] for b in dobozok)
            also = max(b[1] + b[3] for b in dobozok)
            karakterek = []
            for bx, by, w, h in dobozok:
                # A karaktereket a szó eredeti felbontású kivágásán keressük.
                resz = ocr_kep[by:by+h, bx:bx+w]
                if not resz.size:
                    continue
                szurke = cv2.cvtColor(resz, cv2.COLOR_RGB2GRAY) if resz.ndim == 3 else resz
                _, maszk = cv2.threshold(szurke, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                # A foglalt oszlopok összefüggő szakaszai karakterjelöltek.
                szel = np.diff(np.r_[False, maszk.any(axis=0), False].astype(np.int8))
                for bal, veg in zip(np.flatnonzero(szel == 1), np.flatnonzero(szel == -1)):
                    sorindex = np.flatnonzero(maszk[:, bal:veg].any(axis=1))
                    karakterek.append([bx+int(bal), by+int(sorindex[0]), int(veg-bal),
                                       int(sorindex[-1]-sorindex[0]+1)])
            sorok.append({"bbox": [x, y, jobb-x, also-y], "karakterjeloltek": karakterek})

    score = max(pontszamok, default=0.0)
    contains_text = bool(pontszamok) and score >= threshold

    return contains_text, round(score, 1)


def sorok_keresese(kep):
    magassag, szelesseg = kep.shape[:2]
    eredmenyek = []
    for irany in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        nezeti_kep = kep if irany is None else cv2.rotate(kep, irany)
        sorok = []
        talalat, score = contains_text(nezeti_kep, sorok=sorok)

        def eredeti_doboz(doboz):
            x, y, w, h = doboz
            if irany == cv2.ROTATE_90_CLOCKWISE:
                return [y, magassag-x-w, h, w]
            if irany == cv2.ROTATE_90_COUNTERCLOCKWISE:
                return [szelesseg-y-h, x, h, w]
            return doboz

        for sor in sorok:
            sor["bbox"] = eredeti_doboz(sor["bbox"])
            sor["karakterjeloltek"] = [eredeti_doboz(b) for b in sor["karakterjeloltek"]]
        eredmenyek.append((talalat, score, sorok))
    return max(eredmenyek, key=lambda e: (len(e[2]), e[1]))


def keretez(kep, sorok, meretarany=1.0):
    jelolt = kep.copy()
    for sor in sorok:
        x, y, w, h = sor["bbox"]
        # Kis ráhagyással a piros sorkeret a zöld karakterkereteken kívül látszik.
        cv2.rectangle(jelolt, (round(x*meretarany)-3, round(y*meretarany)-3),
                      (round((x+w)*meretarany)+2, round((y+h)*meretarany)+2), (0, 0, 255), 2)
        for x, y, w, h in sor["karakterjeloltek"]:
            cv2.rectangle(jelolt, (round(x*meretarany), round(y*meretarany)),
                          (round((x+w-1)*meretarany), round((y+h-1)*meretarany)), (0, 255, 0), 1)
    return jelolt


alap = Path(__file__).resolve().parent / "sample-images" / "0aa2df67-8ac8-4d2f-92b2-9736bed97168.jpg"
utvonal = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else alap
kep = cv2.imread(str(utvonal))

if kep is None:
    print("Nem sikerült betölteni a képet.")
else:
    sorok = []
    try:
        contains_text, score, sorok = sorok_keresese(kep)
        cel = utvonal.parent / "eredmenyek"
        cel.mkdir(exist_ok=True)
        if not cv2.imwrite(str(cel / (utvonal.stem + "_jelolt.png")), keretez(kep, sorok)):
            raise OSError("A jelölt kép mentése sikertelen.")
        (cel / (utvonal.stem + ".json")).write_text(json.dumps({
            "containsText": contains_text, "score": score, "bbox_format": "x,y,width,height",
            "sorok": sorok}, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Sorok:", len(sorok), "| Mentés:", cel)

        print("Van-e rajta szöveg?", contains_text)
        print(f"Legmagasabb OCR-pontszám: {score}/100")

        if not contains_text:
            print("Nem találtunk elég erős szövegjelöltet.")

    except pytesseract.TesseractNotFoundError:
        print("A Tesseract nincs telepítve, vagy hibás az útvonala.")

    # Az aktuális főképernyő felbontásának lekérdezése.
    root = tk.Tk()
    root.withdraw()

    kepernyo_szelesseg = root.winfo_screenwidth()
    kepernyo_magassag = root.winfo_screenheight()

    root.destroy()

    # Helyet hagyunk az ablakkeretnek, címsornak és a tálcának.
    max_szelesseg = int(kepernyo_szelesseg * 0.90)
    max_magassag = int(kepernyo_magassag * 0.85)

    magassag, szelesseg = kep.shape[:2]

    # Megőrizzük a képarányt; a kisebb képeket nem nagyítjuk fel.
    meretarany = min(
        max_szelesseg / szelesseg,
        max_magassag / magassag,
        1.0
    )

    uj_szelesseg = max(1, int(szelesseg * meretarany))
    uj_magassag = max(1, int(magassag * meretarany))

    if meretarany < 1.0:
        megjelenitett_kep = cv2.resize(
            kep,
            (uj_szelesseg, uj_magassag),
            interpolation=cv2.INTER_AREA
        )
    else:
        megjelenitett_kep = kep

    # A kép ablakának középre helyezése.
    x = (kepernyo_szelesseg - uj_szelesseg) // 2
    y = (kepernyo_magassag - uj_magassag) // 2

    cv2.namedWindow("Betoltott kep", cv2.WINDOW_AUTOSIZE)
    cv2.imshow("Betoltott kep", keretez(megjelenitett_kep, sorok, meretarany))
    cv2.moveWindow("Betoltott kep", x, y)

    cv2.waitKey(0)  # Vár egy billentyű lenyomására.
    cv2.destroyAllWindows()  # Bezárja a kép ablakát.