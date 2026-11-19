
import numpy as np
import csv
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans


# ============================================================
# ZADANIE 1. ALGORYTM RANSAC - DOPASOWANIE PLASZCZYZNY
# ============================================================

def fit_plane_from_points(points):
    """
    Wyznacza rownanie plaszczyzny na podstawie 3 punktow.

    Rownanie:
    ax + by + cz + d = 0

    Zwraca wektor normalny i wspolczynnik d.
    """

    p1, p2, p3 = points

    v1 = p2 - p1
    v2 = p3 - p1

    normal = np.cross(v1, v2)

    length = np.linalg.norm(normal)

    if length < 1e-10:
        return None

    normal = normal / length

    d = -np.dot(normal, p1)

    return normal, d


def ransac_plane(points, iterations=1000, threshold=0.02):
    """
    Dopasowuje plaszczyzne do chmury punktow za pomoca RANSAC.

    iterations - liczba iteracji
    threshold  - maksymalna odleglosc punktu od plaszczyzny

    Zwraca:
    normal - wektor normalny
    d      - wspolczynnik rownania plaszczyzny
    inliers - punkty pasujace do plaszczyzny
    """

    best_inliers = None
    best_count = 0
    best_plane = None

    n_points = len(points)

    if n_points < 3:
        raise ValueError("Za malo punktow do dopasowania plaszczyzny.")

    for _ in range(iterations):

        # Losowanie trzech punktow
        indices = np.random.choice(n_points, 3, replace=False)

        sample = points[indices]

        # Wyznaczenie modelu plaszczyzny
        plane = fit_plane_from_points(sample)

        if plane is None:
            continue

        normal, d = plane

        # Obliczenie odleglosci wszystkich punktow od plaszczyzny
        distances = np.abs(points @ normal + d)

        # Wyznaczenie punktow pasujacych do modelu
        inliers = points[distances < threshold]

        # Wybor modelu z najwieksza liczba punktow
        if len(inliers) > best_count:

            best_count = len(inliers)
            best_inliers = inliers

            best_plane = (normal, d)

    if best_inliers is None or best_count < 3:
        return None, None, np.array([])

    # Ponowne dopasowanie plaszczyzny do wszystkich inlierow
    # za pomoca SVD (metoda najmniejszych kwadratow).

    center = np.mean(best_inliers, axis=0)

    centered = best_inliers - center

    _, _, vh = np.linalg.svd(centered)

    normal = vh[-1]

    normal = normal / np.linalg.norm(normal)

    d = -np.dot(normal, center)

    return normal, d, best_inliers


# ============================================================
# ZADANIE 2. WCZYTYWANIE PLIKOW XYZ ZA POMOCA CSV
# ============================================================

def load_xyz(filename):
    """
    Wczytuje plik XYZ za pomoca biblioteki csv.
    Obsluguje separator spacji lub tabulatorow.
    """

    points = []

    with open(filename, 'r', newline='') as file:

        for row in csv.reader(file, delimiter=' '):

            row = [value.strip() for value in row if value.strip()]

            if len(row) < 3:
                continue

            try:
                x = float(row[0])
                y = float(row[1])
                z = float(row[2])

                points.append([x, y, z])

            except ValueError:
                # Pomijamy naglowek X Y Z
                continue

    return np.array(points, dtype=float)


# Wczytanie trzech chmur punktow
floor = load_xyz("../lab1/powierzchnia_pozioma.xyz")
wall = load_xyz("../lab1/powierzchnia_pionowa.xyz")
cylinder = load_xyz("../lab1/powierzchnia_cylindryczna.xyz")

# Polaczenie chmur w jeden zbior punktow
all_points = np.vstack((floor, wall, cylinder))

print("Liczba wszystkich punktow:", len(all_points))


# ============================================================
# ZADANIE 3. ALGORYTM K-SREDNICH (K=3)
# ============================================================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(all_points)

# Podzial punktow na trzy grupy
clusters = []

for i in range(3):

    cluster = all_points[labels == i]

    clusters.append(cluster)

    print(
        f"Grupa {i + 1}: {len(cluster)} punktow"
    )


# ============================================================
# ZADANIE 4. DOPASOWANIE PLASZCZYZN DO CHMUR
# ============================================================

def analyze_cluster(points, cluster_number):

    print("\n===================================")
    print("ANALIZA CHMURY", cluster_number)
    print("===================================")

    normal, d, inliers = ransac_plane(
        points,
        iterations=1000,
        threshold=0.02
    )

    if normal is None:

        print("Nie udalo sie dopasowac plaszczyzny.")
        return

    # Odleglosci wszystkich punktow od dopasowanej plaszczyzny
    distances = np.abs(points @ normal + d)

    mean_distance = np.mean(distances)

    max_distance = np.max(distances)

    inlier_ratio = len(inliers) / len(points)

    print("Wektor normalny:")
    print("nx =", normal[0])
    print("ny =", normal[1])
    print("nz =", normal[2])

    print("\nRownanie plaszczyzny:")
    print(
        f"{normal[0]:.4f}x + "
        f"{normal[1]:.4f}y + "
        f"{normal[2]:.4f}z + "
        f"{d:.4f} = 0"
    )

    print("\nLiczba punktow:", len(points))
    print("Liczba inlierow:", len(inliers))
    print("Udzial inlierow:", round(inlier_ratio, 4))

    print("Srednia odleglosc:", mean_distance)
    print("Maksymalna odleglosc:", max_distance)

    # Ocena, czy chmura przedstawia plaszczyzne
    is_plane = (
        mean_distance < 0.02
        and inlier_ratio > 0.90
    )

    if is_plane:

        print("\nWYNIK: CHMURA JEST PLASZCZYZNA")

        # Okreslenie orientacji plaszczyzny
        if abs(normal[2]) > np.cos(np.radians(10)):

            print("Orientacja: POZIOMA")

        elif abs(normal[2]) < np.sin(np.radians(10)):

            print("Orientacja: PIONOWA")

        else:

            print("Orientacja: UKOSNA")

    else:

        print("\nWYNIK: CHMURA NIE JEST PLASZCZYZNA")
        print("Mozliwe, ze przedstawia powierzchnie cylindryczna.")

    return normal, d, inliers


# Analiza wszystkich trzech grup
for i, cluster in enumerate(clusters):

    analyze_cluster(cluster, i + 1)


# ============================================================
# WIZUALIZACJA PODZIALU NA TRZY GRUPY
# ============================================================

fig = plt.figure(figsize=(10, 8))

ax = fig.add_subplot(111, projection='3d')

for i, cluster in enumerate(clusters):

    ax.scatter(
        cluster[:, 0],
        cluster[:, 1],
        cluster[:, 2],
        s=3,
        label=f"Grupa {i + 1}"
    )

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.set_title("Podzial chmury punktow za pomoca K-means")

ax.legend()

plt.show()
