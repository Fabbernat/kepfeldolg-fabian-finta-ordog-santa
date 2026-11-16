import cv2

meret = 1.2

# 1. Kép beolvasása

file_name = "0aa2df67-8ac8-4d2f-92b2-9736bed97168.jpg"
kep = cv2.imread(fr"sample-images\{file_name}")

if kep is None:
    raise FileNotFoundError("Nem sikerült beolvasni a képet!")

# 2. Szürkeárnyalatosítás
szurke = cv2.cvtColor(kep, cv2.COLOR_BGR2GRAY)

# 3. Gauss-szűrés
szurt = cv2.GaussianBlur(szurke, (3, 3), 0)

# 4. Adaptív binarizálás
adaptiv = cv2.adaptiveThreshold(
    szurt,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    31,
    5
)

# 5. Invertálás
inverz = cv2.bitwise_not(adaptiv)

# 6. Összefüggő komponensek
db, cimkek, statisztika, kozeppontok = (
    cv2.connectedComponentsWithStats(inverz, connectivity=8)
)

# 7. Karakterjelöltek kigyűjtése
komponensek = []

for i in range(1, db):
    x = statisztika[i, cv2.CC_STAT_LEFT]
    y = statisztika[i, cv2.CC_STAT_TOP]
    w = statisztika[i, cv2.CC_STAT_WIDTH]
    h = statisztika[i, cv2.CC_STAT_HEIGHT]
    terulet = statisztika[i, cv2.CC_STAT_AREA]

    # Enyhe előszűrés
    if not (2 <= w <= 100 and 3 <= h <= 100):
        continue

    if terulet < 5:
        continue

    komponensek.append({
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "cx": x + w / 2,
        "cy": y + h / 2
    })

# 8. Komponensek rendezése balról jobbra
komponensek.sort(key=lambda k: k["x"])

# Csoportok nyilvántartása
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


# 9. Szomszédos komponensek összekapcsolása
for i, a in enumerate(komponensek):

    for j in range(i + 1, len(komponensek)):
        b = komponensek[j]

        # Vízszintes távolság
        tavolsag = b["x"] - (a["x"] + a["w"])

        # Ha már túl messze van, továbblépünk
        if tavolsag > 1.5 * a["h"]:
            break

        # Magasságok hasonlósága
        magassag_arany = min(a["h"], b["h"]) / max(a["h"], b["h"])

        # Függőleges középpontok eltérése
        y_elteres = abs(a["cy"] - b["cy"])

        # Azonos sorhoz tartozhatnak?
        if (
                -0.2 * min(a["h"], b["h"]) <= tavolsag
                and magassag_arany >= 0.6
                and y_elteres <= 0.3 * max(a["h"], b["h"])
        ):
            egyesit(i, j)

# 10. Csoportok kialakítása
csoportok = {}

for i, komponens in enumerate(komponensek):
    gyoker = keres(i)
    csoportok.setdefault(gyoker, []).append(komponens)

# 11. Szövegsorjelöltek kiválasztása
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

    # Szövegszerű, vízszintesen elnyúló régió
    if w / h < 1.8:
        continue

    sorok.append((x1, y1, x2, y2))

    # Karakterjelöltek: zöld
    for k in csoport:
        cv2.rectangle(
            eredmeny,
            (k["x"], k["y"]),
            (k["x"] + k["w"], k["y"] + k["h"]),
            (0, 255, 0),
            1
        )

    # Szövegsorjelölt: narancssárga
    cv2.rectangle(
        eredmeny,
        (x1, y1),
        (x2, y2),
        (0, 165, 255),
        2
    )

# 12. Megjelenítés
print("Komponensek szama:", len(komponensek))
print("Szovegsorjeloltek szama:", len(sorok))

cv2.imshow(
    "Eredeti kep",
    cv2.resize(kep, None, fx=meret, fy=meret)
)

cv2.imshow(
    "Detektalt szovegsorok",
    cv2.resize(eredmeny, None, fx=meret, fy=meret)
)

print("Kilepes space lenyomásával")

while True:
    if cv2.waitKey(0) & 0xFF == 32:
        break

cv2.destroyAllWindows()
