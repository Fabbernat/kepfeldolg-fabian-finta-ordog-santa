import cv2


def contains_text(kep):
    if kep is None:
        raise ValueError("Nem kaptunk érvényes képet.")

    # Szürkeárnyalatossá alakítás.
    if kep.ndim == 3:
        szurke = cv2.cvtColor(kep, cv2.COLOR_BGR2GRAY)
    else:
        szurke = kep.copy()

    # Sötét alakzatok kiemelése világos háttérről.
    _, binaris = cv2.threshold(
        szurke, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Összefüggő alakzatok keresése.
    darab, _, adatok, _ = cv2.connectedComponentsWithStats(
        binaris, connectivity=8
    )

    kep_magassag, kep_szelesseg = szurke.shape
    jeloltek = []

    # A 0. komponens a háttér, ezért kihagyjuk.
    for i in range(1, darab):
        x, y, szelesseg, magassag, terulet = adatok[i]

        if (
            terulet >= 5
            and 5 <= magassag <= kep_magassag * 0.25
            and 1 <= szelesseg <= kep_szelesseg * 0.15
            and 0.1 <= szelesseg / magassag <= 1.5
        ):
            jeloltek.append((x, y, szelesseg, magassag))

    # Legalább három, hasonló magasságú alakzatot keresünk egy sorban.
    for x, y, szelesseg, magassag in jeloltek:
        szomszedok = 0
        kozep_y = y + magassag / 2

        for masik_x, masik_y, masik_sz, masik_m in jeloltek:
            if (
                x < masik_x <= x + 6 * magassag
                and abs(masik_y + masik_m / 2 - kozep_y)
                    <= magassag * 0.35
                and 0.5 <= masik_m / magassag <= 2
            ):
                szomszedok += 1

        if szomszedok >= 2:
            return True

    return False

# kep = cv2.imread("sample-images/0aa2df67-8ac8-4d2f-92b2-9736bed97168.jpg")
kep = cv2.imread("sample-images/cat.jpg")

if kep is None:
    print("Nem sikerült betölteni a képet. Ellenőrizd a fájl nevét és helyét!")
else:
    print("Van-e rajta szöveg?", contains_text(kep))
    cv2.imshow("Betoltott kep", kep)
    cv2.waitKey(0)           # Vár egy billentyű lenyomására.
    cv2.destroyAllWindows() # Bezárja a kép ablakát.