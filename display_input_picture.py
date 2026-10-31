import cv2
import pytesseract
from pytesseract import Output


# Ha a Tesseract nincs a PATH-ban, add meg a valódi telepítési helyét:
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def contains_text(kep, threshold=70.0):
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

    for szoveg, confidence in zip(adatok["text"], adatok["conf"]):
        szoveg = szoveg.strip()
        pontszam = float(confidence)

        # Legalább két betűt/számjegyet tartalmazó jelölteket vizsgálunk.
        karakterek_szama = sum(karakter.isalnum() for karakter in szoveg)

        if karakterek_szama >= 2 and pontszam >= 0:
            pontszamok.append(pontszam)

    score = max(pontszamok, default=0.0)
    contains_text = bool(pontszamok) and score >= threshold

    return contains_text, round(score, 1)


# kep = cv2.imread("sample-images/0aa2df67-8ac8-4d2f-92b2-9736bed97168.jpg")
# kep = cv2.imread("sample-images/1b422f6b-1153-498a-958e-415ebb4d9fe9.jpg")
kep = cv2.imread("sample-images/1cfd6b8b-d6a7-4fb7-ab81-a72119a681f0.jpg")
# kep = cv2.imread("sample-images/cat.jpg")

if kep is None:
    print("Nem sikerült betölteni a képet.")
else:
    try:
        contains_text, score = contains_text(kep)

        print("Van-e rajta szöveg?", contains_text)
        print(f"Legmagasabb OCR-pontszám: {score}/100")

        if not contains_text:
            print("Nem találtunk elég erős szövegjelöltet.")

    except pytesseract.TesseractNotFoundError:
        print("A Tesseract nincs telepítve, vagy hibás az útvonala.")

    cv2.imshow("Betoltott kep", kep)
    cv2.waitKey(0)           # Vár egy billentyű lenyomására.
    cv2.destroyAllWindows() # Bezárja a kép ablakát.