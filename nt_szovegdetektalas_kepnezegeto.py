"""Eredeti és detektált képek lapozható összehasonlítása.
Futtatás: python nt_szovegdetektalas_kepnezegeto.py
Függőségek: python -m pip install opencv-python numpy
"""
from pathlib import Path
import cv2
import numpy as np

# ===================== ITT ÁLLÍTHATÓ =====================
MOD = "tartomany"       # "tartomany", "utolso", "legfrissebb"
KEZDO_SORSZAM = 1       # 1-től számozva; 11 esetén a 11. képtől indul
DARAB = 10
MERET = 1.2             # Megjelenítési nagyítás; a feldolgozást nem érinti
MAX_ABLAK_SZELESSEG = 1500
MAX_ABLAK_MAGASSAG = 850
KEPMAPPA = Path(__file__).resolve().parent / "sample-images"
# Első 10:       MOD = "tartomany", KEZDO_SORSZAM = 1
# 11–20.:        MOD = "tartomany", KEZDO_SORSZAM = 11
# Utolsó 10:     MOD = "utolso" (ábécés lista vége, növekvő sorrendben)
# Legfrissebb 10: MOD = "legfrissebb" (módosítási idő, legújabb elöl)
# =========================================================
KEP_KITERJESZTESEK = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def kepek_kivalasztasa(mappa, mod, kezdo, darab):
    if not mappa.is_dir():
        raise FileNotFoundError(f"Nem található a képmappa: {mappa}")
    if darab < 1 or kezdo < 1:
        raise ValueError("A DARAB és a KEZDO_SORSZAM legalább 1 legyen!")
    fajlok = sorted(
        (p for p in mappa.iterdir() if p.is_file() and p.suffix.lower() in KEP_KITERJESZTESEK),
        key=lambda p: (p.name.casefold(), p.name)
    )
    if mod == "tartomany":
        return fajlok[kezdo - 1:kezdo - 1 + darab]
    if mod == "utolso":
        return fajlok[-darab:]
    if mod == "legfrissebb":
        return sorted(fajlok, key=lambda p: (-p.stat().st_mtime_ns, p.name.casefold(), p.name))[:darab]
    raise ValueError('A MOD értéke "tartomany", "utolso" vagy "legfrissebb" lehet.')


def detektal(kep):
    # Az eredeti algoritmus, változatlan küszöbökkel és csoportosítással.
    szurke = cv2.cvtColor(kep, cv2.COLOR_BGR2GRAY)
    szurt = cv2.GaussianBlur(szurke, (3, 3), 0)
    adaptiv = cv2.adaptiveThreshold(
        szurt, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
    )
    inverz = cv2.bitwise_not(adaptiv)
    db, cimkek, statisztika, kozeppontok = cv2.connectedComponentsWithStats(inverz, connectivity=8)
    komponensek = []
    for i in range(1, db):
        x = statisztika[i, cv2.CC_STAT_LEFT]
        y = statisztika[i, cv2.CC_STAT_TOP]
        w = statisztika[i, cv2.CC_STAT_WIDTH]
        h = statisztika[i, cv2.CC_STAT_HEIGHT]
        terulet = statisztika[i, cv2.CC_STAT_AREA]
        if not (2 <= w <= 100 and 3 <= h <= 100):
            continue
        if terulet < 5:
            continue
        komponensek.append({"x": x, "y": y, "w": w, "h": h, "cx": x + w / 2, "cy": y + h / 2})
    komponensek.sort(key=lambda k: k["x"])
    szulo = list(range(len(komponensek)))

    def keres(i):
        while szulo[i] != i:
            szulo[i] = szulo[szulo[i]]
            i = szulo[i]
        return i

    def egyesit(i, j):
        a = keres(i)
        b = keres(j)
        if a != b:
            szulo[b] = a

    for i, a in enumerate(komponensek):
        for j in range(i + 1, len(komponensek)):
            b = komponensek[j]
            tavolsag = b["x"] - (a["x"] + a["w"])
            if tavolsag > 1.5 * a["h"]:
                break
            magassag_arany = min(a["h"], b["h"]) / max(a["h"], b["h"])
            y_elteres = abs(a["cy"] - b["cy"])
            if (-0.2 * min(a["h"], b["h"]) <= tavolsag
                    and magassag_arany >= 0.6
                    and y_elteres <= 0.3 * max(a["h"], b["h"])):
                egyesit(i, j)
    csoportok = {}
    for i, komponens in enumerate(komponensek):
        gyoker = keres(i)
        csoportok.setdefault(gyoker, []).append(komponens)
    eredmeny = cv2.cvtColor(szurke, cv2.COLOR_GRAY2BGR)
    sorok = []
    for csoport in csoportok.values():
        if len(csoport) < 4:
            continue
        x1 = min(k["x"] for k in csoport)
        y1 = min(k["y"] for k in csoport)
        x2 = max(k["x"] + k["w"] for k in csoport)
        y2 = max(k["y"] + k["h"] for k in csoport)
        w = x2 - x1
        h = y2 - y1
        if w / h < 1.8:
            continue
        sorok.append((x1, y1, x2, y2))
        for k in csoport:
            cv2.rectangle(eredmeny, (k["x"], k["y"]),
                          (k["x"] + k["w"], k["y"] + k["h"]), (0, 255, 0), 1)
        cv2.rectangle(eredmeny, (x1, y1), (x2, y2), (0, 165, 255), 2)
    return eredmeny, len(komponensek), len(sorok)


def megjelenitesi_meret():
    # Ha elérhető a Tkinter, a képernyőhöz is igazítjuk az ablakot.
    szelesseg, magassag = MAX_ABLAK_SZELESSEG, MAX_ABLAK_MAGASSAG
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        try:
            szelesseg = min(szelesseg, root.winfo_screenwidth() - 100)
            magassag = min(magassag, root.winfo_screenheight() - 150)
        finally:
            root.destroy()
    except Exception:
        pass
    return max(320, szelesseg), max(200, magassag)


def osszehasonlito_kep(kep, eredmeny, index, osszes, komponensek, sorok, ablakmeret):
    max_w, max_h = ablakmeret
    h, w = kep.shape[:2]
    arany = min(MERET, (max_w - 12) / (2 * w), (max_h - 90) / h)
    uj_w, uj_h = max(1, int(w * arany)), max(1, int(h * arany))
    vaszon = np.full((uj_h + 90, max(2 * uj_w + 12, 320), 3), 35, dtype=np.uint8)
    for kepresz, x, cim in ((kep, 0, "Eredeti"), (eredmeny, uj_w + 12, "Detektalt")):
        vaszon[40:40 + uj_h, x:x + uj_w] = cv2.resize(kepresz, (uj_w, uj_h))
        cv2.putText(vaszon, cim, (x + 5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1)
    cv2.putText(vaszon, f"{index + 1}/{osszes} | Komponensek: {komponensek} | Sorok: {sorok}",
                (5, uj_h + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
    cv2.putText(vaszon, "N/Space: kovetkezo | P: elozo | Q/Esc: kilepes",
                (5, uj_h + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (240, 240, 240), 1)
    return vaszon


def main():
    if MERET <= 0:
        raise ValueError("A MERET legyen pozitív!")
    fajlok = kepek_kivalasztasa(KEPMAPPA, MOD, KEZDO_SORSZAM, DARAB)
    if not fajlok:
        print("Nincs kép a kiválasztott tartományban.")
        return
    print(f"Kiválasztott képek ({len(fajlok)}):")
    for i, fajl in enumerate(fajlok, 1):
        print(f"  {i}. {fajl.name}")
    print("Kattints a képablakra! N / szóköz: következő; P: előző; Q / Esc: kilépés.")
    ablak = "Szovegdetektalas - kepnezegeto"
    ablakmeret = megjelenitesi_meret()
    cv2.namedWindow(ablak, cv2.WINDOW_AUTOSIZE)
    index = 0
    frissit = True
    try:
        while True:
            if frissit:
                fajl = fajlok[index]
                print(f"\n[{index + 1}/{len(fajlok)}] {fajl.name}")
                try:
                    # Az imdecode az ékezetes Windows-útvonalakat is kezeli.
                    kep = cv2.imdecode(np.fromfile(str(fajl), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if kep is None:
                        raise ValueError("Nem sikerült beolvasni a képet.")
                except (OSError, ValueError, cv2.error) as hiba:
                    print(f"Beolvasási hiba: {hiba}")
                    vaszon = np.full((180, 700, 3), 35, dtype=np.uint8)
                    cv2.putText(vaszon, "Nem olvashato kep. N/Space: tovabb, P: vissza, Q: kilepes",
                                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
                else:
                    eredmeny, komponensek, sorok = detektal(kep)
                    print(f"Komponensek száma: {komponensek}; szövegsorjelöltek száma: {sorok}")
                    vaszon = osszehasonlito_kep(kep, eredmeny, index, len(fajlok), komponensek, sorok, ablakmeret)
                cv2.imshow(ablak, vaszon)
                cv2.setWindowTitle(ablak, f"{index + 1}/{len(fajlok)} - {fajl.name}")
                frissit = False
            billentyu = cv2.waitKey(50) & 0xFF
            if billentyu in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(ablak, cv2.WND_PROP_VISIBLE) < 1:
                break
            if billentyu in (32, ord("n"), ord("N")):
                index = (index + 1) % len(fajlok)
                frissit = True
            elif billentyu in (ord("p"), ord("P")):
                index = (index - 1) % len(fajlok)
                frissit = True
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
