(https://www.inf.u-szeged.hu/~pkardos/oktatas/kepfelhalado/projektek.txt)[https://www.inf.u-szeged.hu/~pkardos/oktatas/kepfelhalado/projektek.txt](https://www.inf.u-szeged.hu/~pkardos/oktatas/kepfelhalado/projektek.txt)
# Karakterek, szöveg detektálása képen

## Választott projekttéma:

1. Karakterek, szöveg detektálása képen
	Nyomtatott szövegről készült képeken sorokra bontás és a karakterek befoglaló téglalapjainak megadása

# Szövegdetektálás képeken

A program nyomtatott szöveget tartalmazó képeken keres karakter- és sorjelölteket. A karaktereket zöld, a sorokat narancssárga kerettel jelöli. OpenCV-alapú képfeldolgozást használ, Tesseract nélkül. A szöveg tartalmát nem olvassa ki.

## Fájlok

- **`text_det_gui.py`** – Tkinter-alapú grafikus felület. Egyedi képek és mappák megnyitását, ábécésorrendű lapozást, 90°-os forgatást és az aktuális eredmény mentését biztosítja. Egymás mellett mutatja az eredeti és a feldolgozott képet. Kezeli az EXIF szerinti tájolást és az átlátszó hátteret.
- **`morfologiai_szovegdetektalas.py`** – A detektálási algoritmust tartalmazza. Adaptív küszöböléssel és összefüggőkomponens-kereséssel karakterjelölteket képez, majd morfológiai tágítással sorjelöltekbe csoportosítja őket. Sikertelen első keresés esetén másik kontrasztirányt és 90°-os elforgatást is kipróbál. Önállóan indítva a `sample-images` mappából dolgozik, legfeljebb 20 kiválasztott eredményt automatikusan elment, majd OpenCV-ablakban megjeleníti a képeket.

## Telepítés és indítás

A két Python-fájl legyen ugyanabban a mappában. A grafikus felülethez Tkinter is szükséges.

```bash
python -m pip install opencv-python numpy pillow
python text_det_gui.py
```

Az OpenCV-s nézegető külön is indítható:

```bash
python morfologiai_szovegdetektalas.py
```

## Használat

Támogatott formátumok: PNG, JPG, JPEG, BMP, TIFF és WebP.

| Művelet | Grafikus felület | OpenCV-s nézegető |
|---|---|---|
| Előző / következő kép | Bal / jobb nyíl vagy gombok | Bal / jobb nyíl, P / N; szóköz: következő |
| Forgatás | R vagy Forgatás gomb | R |
| Eredmény mentése | Ctrl+S vagy Mentés gomb | Indításkor automatikus kötegelt mentés |
| Kilépés | Esc vagy ablakbezárás | Q / Esc vagy ablakbezárás |

Az eredmények a program mellett létrehozott **`results`** mappába kerülnek PNG-formátumban, eredeti felbontásban. A már létező eredményfájlokat a program nem írja felül.

## Korlátok

A módszer geometriai szabályok alapján keres szövegjelölteket. Ferde sorok, összeérő karakterek, rövid feliratok és összetett hátterek esetén kihagyások vagy téves találatok előfordulhatnak. A kijelzett darabszámok a detektált jelöltek számát mutatják.
