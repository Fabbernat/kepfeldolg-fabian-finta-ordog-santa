# 1. A feladat specifikációja
**A projekt célja egy olyan Python-alapú szoftveres alkalmazás fejlesztése és tesztelése, amely képes nyomtatott szövegről készült képeken a sorok és a karakterjelöltek (vagy karaktercsoportok) pontos detektálására, lokalizálására, valamint opcionális OCR (Optical Character Recognition) alapú felismerésére.**

## A rendszerrel szemben támasztott főbb követelmények:

- **Környezet:** Python 3.10+ (ajánlott 3.12), PyCharm virtuális környezet, grafikus felhasználói felület (GUI) Tkinter / Tcl támogatással.
- **Bemenet:** Helyben olvasható PNG/JPG/TIFF képek (pl. egyszerű, szintetikusan generált vagy valós tesztképek).
- **Feldolgozási lépések és kimenet:** Az alkalmazás grafikus felületén keresztül a paraméterek (pl. minimális terület, sorközáthidalás) interaktívan állíthatók. A mentés gomb három fájlt generál:
    - *_result.json: paraméterek, sorok, karakterjelöltek és opcionális OCR-adatok.
    - *_boxes.png: az eredeti kép a sorokat jelző zöld és a karaktereket jelző piros téglalapokkal.
    - *_binary.png: a tisztított bináris maszk.

# 2. Megvalósítási terv (Algoritmus)
A feladat megoldására a projekt keretében az alábbi lépésekből álló algoritmikus pipeline épül fel:

1. Előfeldolgozás: EXIF-orientáció és átlátszó háttér kezelése, szürkeárnyalatos konverzió, valamint opcionális 3x3-as mediánszűrő alkalmazása a zaj csökkentésére.
2. Binarizálás: Otsu-módszer vagy adaptív küszöbölés (alapértelmezésben sötét szöveg világos háttéren).
3. Zajszűrés: Összefüggő komponensek elemzése és minimális terület szerinti szűrés.
4. Sorjelöltek képzése: Vízszintes vetület és a rövid függőleges hézagok morfológiai zárása.
5. Karakterjelöltek képzése: Soronként az x-irányban átfedő komponensek (pl. betűtest és a fölötte lévő pont vagy ékezet) egyesítése. A dobozok [x, y, szélesség, magasság] formátumban kerülnek meghatározásra.
6. Opcionális OCR: pytesseract alapú, soronkénti --psm 7 paraméteres szövegfelismerés integrálása (ha a Tesseract motor telepítve van).




# 3. Nyomtatott szöveg: sorok és karakterjelöltek

Python 3.10 vagy újabb (ajánlott: 3.12). A program egyetlen main.py fájlban van,
hogy könnyen bemásolható és elindítható legyen. Windows alatt a python.org Python
telepítésben a Tcl/Tk támogatás legyen bekapcsolva (alapértelmezésben be van).

## PyCharm, Windows

1. Hozz létre egy projektet saját virtuális környezettel.
2. Másold bele a csomag fájljait.
3. A PyCharm Terminal ablakában:

```powershell
python -m pip install -r requirements.txt
python main.py
```

A main.py jobb gomb → Run menüponttal is indul. Ha a csomagok nem találhatók,
ellenőrizd, hogy a terminál és a Run ugyanazt a projektinterpretert használja.
Linux alatt a Tkinterhez szükség lehet az operációs rendszer python3-tk csomagjára.

## Gyors bemutató

Nyisd meg a sample_printed.png fájlt, majd Feldolgozás. Zöld téglalap: sor,
piros téglalap: karakterjelölt. Válts Eredeti/Bináris/Dobozok nézet között.
A Mentés gomb egy kiválasztott mappába három fájlt ment:

- *_result.json: paraméterek, sorok, karakterjelöltek, opcionális OCR-adatok;
- *_boxes.png: eredeti kép a téglalapokkal, eredeti felbontásban;
- *_binary.png: tisztított bináris maszk, fehér előtérrel.

A sample_printed.png szándékosan egyszerű, szintetikusan generált demonstráció.
A tesztképekhez tartozó ellenőrzések nem helyettesítik a valós adatokon végzett
kiértékelést. A demo_smoke_test.py szintetikus ellenőrzése futtatható:

```powershell
python demo_smoke_test.py
```

Parancssorból, ablak nélkül:

```powershell
python main.py sample_printed.png --output results
python main.py sample_printed.png --output results_adaptive --method adaptive
```

## Algoritmus

1. EXIF-orientáció és átlátszó háttér kezelése, szürkeárnyalatos kép.
2. Opcionális 3×3 mediánszűrő. Ez vékony vonalakat is eltüntethet, ezért alapból ki van kapcsolva.
3. Otsu vagy adaptív küszöbölés; alapértelmezés: sötét szöveg világos háttéren.
4. Összefüggő komponensek, minimális terület szerinti zajszűrés.
5. Vízszintes vetület és a rövid függőleges hézagok morfológiai zárása → sorjelöltek.
6. Soronként az x irányban átfedő komponensek egyesítése → karakterjelöltek.
   Ez például a betűtestet és a fölötte lévő pontot/ékezetet egyesítheti.

Minden bbox [x, y, szélesség, magasság], az eredeti kép pixelkoordinátáiban.
A bal felső sarok (0,0), x jobbra, y lefelé nő. A GUI az előnézetet kicsinyíti,
a JSON koordinátáit nem. A sorok fentről lefelé, a karakterjelöltek balról jobbra rendezettek.

A min. terület pixelben mért komponensméret; túl nagy érték ékezeteket és
írásjeleket törölhet. A sorközáthidalás az ékezet és betűtest közötti hézag
összekötését segíti; túl nagy érték két szomszédos szövegsort is összeolvaszthat.
Az értékeket a kép felbontásához kell igazítani. Paramétermódosítás után újra
kattints a Feldolgozás gombra; az export az utolsó lefutott eredményt menti.

## Opcionális szövegfelismerés

A feladatban a sorokra bontás és a karakterdobozok kötelezők; a betűk tényleges
felismerése külön funkció. Az alapváltozat Tesseract nélkül működik.

```powershell
python -m pip install -r requirements-ocr.txt
```

Ezen felül külön telepíteni kell a Tesseract OCR programot és a kívánt nyelvi
adatokat. A pytesseract önmagában csak Python-interfész, nem tartalmazza a motort.
Hivatalos telepítési tájékoztató:
https://tesseract-ocr.github.io/tessdoc/Installation.html

A GUI-ban kapcsold be az OCR-t. Ha szükséges, add meg a helyi tesseract.exe teljes
útvonalát. A nyelv alapból eng; magyarhoz hun, vegyeshez hun+eng használható,
ha ezek a nyelvi csomagok telepítve vannak. A felismerés soronként, --psm 7-tel fut.
Az OCR hibája nem törli a geometriai eredményt; a figyelmeztetés a JSON-ba is bekerül.

Az OCR szövege a lines[].text, a szavak téglalapjai és confidence értékei a
lines[].ocr_words mezőben jelennek meg. A saját karakterjelöltek text értéke null:
nem illesztünk automatikusan OCR-betűket a geometriai dobozokra. A confidence
Tesseract-pontszám, nem kalibrált valószínűség, és nem helyettesíti a valódi mérőszámokat.

## Korlátok és javasolt következő lépések

Ez demonstrálható programkezdemény, elsősorban vízszintes, egyhasábos,
világos hátterű, nyomtatott szövegre. Nem végez perspektíva- vagy görbületkorrekciót,
asztal-/képszegmentálást vagy automatikus hasábfelismerést. Az összetapadt betűket
nem választja szét; ligatúrák, egymásra vetülő karakterek közös dobozt kaphatnak.
Ábrák és keretek szövegként jelenhetnek meg. A sorok teljes képszélességű vetületből
származnak, így az azonos magasságban lévő hasábok összekeveredhetnek.
Kézírásra nincs optimalizálva. Nagy képek és sok OCR-sor feldolgozása lassú lehet.

A megadott datasetoldalak képeit ez a csomag nem tölti le automatikusan;
válassz és tölts le helyben olvasható PNG/JPG/TIFF képeket. Elsőként egyenes
oldalakkal próbáld, utána jöhetnek a nehezebb felvételek.

A végső értékeléshez kézzel annotált sor- és karakterdobozokat használjatok:

- Sorok detektálási precision/recall/F1, egy-egy párosítással és például IoU ≥ 0,5 küszöbbel.
- Karakterdobozok precision/recall/F1 ugyanezen elv alapján.
- Feldolgozási idő képenként, megadott gépen és képfelbontások mellett.

A dobozszám önmagában nem pontossági mérőszám. OCR esetén külön CER/WER is
mérhető referenciaátirattal. A jelenlegi változat ezeket a referenciaalapú
mérőszámokat még nem számítja ki. A végső beadáshoz dokumentálni kell a saját
hozzájárulásokat, tesztelési körülményeket, sikereket, hibákat és a forrásokat.

## Források

- A felhasználó által megadott projektkiírás: „Nyomtatott szövegről készült képeken
  sorokra bontás és a karakterek befoglaló téglalapjainak megadása”.
- OpenCV morfológia: https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
- OpenCV küszöbölés: https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html
- OpenCV komponensek: https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html
- pytesseract: https://github.com/madmaze/pytesseract

A program AI segítségével készült kiindulási implementáció; a csapatnak meg kell
értenie és a saját tesztjeivel ellenőriznie kell a működését.
