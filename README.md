
[https://www.inf.u-szeged.hu/~pkardos/oktatas/kepfelhalado/projektek.txt](https://www.inf.u-szeged.hu/~pkardos/oktatas/kepfelhalado/projektek.txt)
# Karakterek, szöveg detektálása képen
## Gyorstalpaló
A program a `gui_app.py` fájlban található.

Futtatás: a `gui_app.py`-t kell elindítani
```powershell
.\.venv\Scripts\python.exe .\gui_app.py
py .\gui_app.py
python .\gui_app.py
python3 .\gui_app.py
stb...
```
A függőségeket nyilván telepíteni kell előtte. Az `algorithm.py` külön is futtatható. Ekkor csak képnézegetésre van lehetőség.

## Példák
<img width="1152" height="795" alt="{45554CBF-3E27-4A70-AFE7-40C7A430DB2E}" src="https://github.com/user-attachments/assets/14eeee81-d277-43d8-8028-7761b359ceff" />
<img width="1151" height="799" alt="{ABF2B79D-84CF-4463-A639-25F2F1CB4C19}" src="https://github.com/user-attachments/assets/14f7aa8d-ecf1-461c-bab2-50ae9a3761ee" />
<img width="1161" height="802" alt="{3E6C0326-FA87-4032-BB4B-18C8BB124686}" src="https://github.com/user-attachments/assets/15451c61-cde7-4752-a02b-1b5211bf4371" />
<img width="1227" height="796" alt="{78B98808-08C3-4A65-A052-AD78F3B04F8A}" src="https://github.com/user-attachments/assets/8e065eb0-7899-4aac-ae4d-0e7e9903d7d5" />
<img width="1231" height="793" alt="{99307F42-EC8B-4E91-A5FB-D61065E066BB}" src="https://github.com/user-attachments/assets/9478580e-db80-44b5-91da-02bd4bd1aff7" />


## Választott projekttéma:

1. Karakterek, szöveg detektálása képen
	Nyomtatott szövegről készült képeken sorokra bontás és a karakterek befoglaló téglalapjainak megadása

# Szövegdetektálás képeken

A program nyomtatott szöveget tartalmazó képeken keres karakter- és sorjelölteket. A karaktereket zöld, a sorokat narancssárga kerettel jelöli. OpenCV-alapú képfeldolgozást használ. A szöveg tartalmát nem olvassa ki.

## Fájlok
- **`algorithm.py`** – A detektálási algoritmust tartalmazza. Adaptív küszöböléssel és összefüggőkomponens-kereséssel karakterjelölteket képez, majd morfológiai tágítással sorjelöltekbe csoportosítja őket. Sikertelen első keresés esetén másik kontrasztirányt és 90°-os elforgatást is kipróbál. Önállóan indítva a `sample_images` mappából dolgozik, legfeljebb 20 kiválasztott eredményt automatikusan elment, majd OpenCV-ablakban megjeleníti a képeket.

## Telepítés és indítás

A két Python-fájl legyen ugyanabban a mappában. A grafikus felülethez Tkinter is szükséges.

```bash
python -m pip install opencv-python numpy pillow
python gui_app.py
```

A grafikus kiértékelés külön indítható a projekt mappájából:

```bash
python evaluation.py
```

Az OpenCV-s nézegető külön is indítható:

```bash
python algorithm.py
```

## Használat

Támogatott formátumok: PNG, JPG, JPEG, BMP, TIFF és WebP.

A `sample_images` mappában a `no_text` betű nélküli képeket, az `easy` egyszínű hátterű szintetikus szövegmintákat, a `hard` pedig a többi, jellemzően nehezebb képet tartalmazza. A grafikus felületen a **Mappa megnyitása** gombbal külön is megnyithatók. A `config.py` fájlban a `SAMPLE_CATEGORY_ORDER` határozza meg a csoportok sorrendjét. A `SAMPLE_IMAGE_ORDER` felsorolásba írt fájlnevek a lista elejére kerülnek. A többi kép a saját csoportján belül fájlnév szerint következik.

| Művelet | Grafikus felület | OpenCV-s nézegető |
|---|---|---|
| Előző / következő kép | Bal / jobb nyíl vagy gombok | Bal / jobb nyíl, P / N; szóköz: következő |
| Forgatás | R vagy Forgatás gomb | R |
| Eredmény mentése | Ctrl+S vagy Mentés gomb | Indításkor automatikus kötegelt mentés |
| Kilépés | Esc vagy ablakbezárás | Q / Esc vagy ablakbezárás |

Az eredmények a program mellett létrehozott **`results`** mappába kerülnek PNG-formátumban, eredeti felbontásban. A már létező eredményfájlokat a program nem írja felül.

## Korlátok

A módszer geometriai szabályok alapján keres szövegjelölteket. Ferde sorok, összeérő karakterek, rövid feliratok és összetett hátterek esetén kihagyások vagy téves találatok előfordulhatnak. A kijelzett darabszámok a detektált jelöltek számát mutatják.
