
import numpy as np
import csv
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans


# ============================================================
# 1. WCZYTYWANIE PLIKOW XYZ
# ============================================================

def load_xyz(filename):
    points = []

    with open(filename, "r") as file:
        reader = csv.reader(file, delimiter=" ")

        for row in reader:
            row = [value for value in row if value.strip()]

            if len(row) < 3:
                continue

            try:
                x, y, z = map(float, row[:3])
                points.append([x, y, z])
            except ValueError:
                continue

    return np.array(points)


# ============================================================
# 2. WCZYTANIE TRZECH CHMUR PUNKTOW
# ============================================================

powierzchnia_pozioma = load_xyz("../lab1/powierzchnia_pozioma.xyz")
powierzchnia_pionowa = load_xyz("../lab1/powierzchnia_pionowa.xyz")
powierzchnia_cylindryczna = load_xyz("../lab1/powierzchnia_cylindryczna.xyz")

print("Wczytano pliki XYZ:")
print("Pozioma:", len(powierzchnia_pozioma), "punktow")
print("Pionowa:", len(powierzchnia_pionowa), "punktow")
print("Cylindryczna:", len(powierzchnia_cylindryczna), "punktow")


# ============================================================
# 3. PRZESUNIECIE CHMUR PUNKTOW
# ============================================================

# Przesuniecia wykonywane sa tylko w pamieci.
# Oryginalne pliki XYZ pozostaja bez zmian.

powierzchnia_pozioma_przesunieta = (
    powierzchnia_pozioma + np.array([0, 0, 0])
)

powierzchnia_pionowa_przesunieta = (
    powierzchnia_pionowa + np.array([15, 0, 0])
)

powierzchnia_cylindryczna_przesunieta = (
    powierzchnia_cylindryczna + np.array([0, 15, 0])
)


# ============================================================
# 4. POLACZENIE CHMUR PUNKTOW
# ============================================================

wszystkie_punkty = np.vstack((
    powierzchnia_pozioma_przesunieta,
    powierzchnia_pionowa_przesunieta,
    powierzchnia_cylindryczna_przesunieta
))


# Zapis do nowego pliku - oryginalne pliki nie sa nadpisywane.

np.savetxt(
    "lab2_suma_powierzchni.xyz",
    wszystkie_punkty,
    fmt="%.6f",
    delimiter=" "
)

print("\nZapisano polaczona chmure do lab2_suma_powierzchni.xyz")
print("Liczba wszystkich punktow:", len(wszystkie_punkty))


# ============================================================
# 5. DOPASOWANIE PLASZCZYZNY NA PODSTAWIE 3 PUNKTOW
# ============================================================

def fit_plane_from_points(points):
    p1, p2, p3 = points

    v1 = p2 - p1
    v2 = p3 - p1

    normal = np.cross(v1, v2)

    length = np.linalg.norm(normal)

    if length < 1e-10:
        return None

    normal = normal / length

    a, b, c = normal
    d = -np.dot(normal, p1)

    return np.array([a, b, c, d])


# ============================================================
# 6. ALGORYTM RANSAC
# ============================================================

def ransac_plane(points, iterations=1000, threshold=0.02):

    best_inliers = []
    best_plane = None

    if len(points) < 3:
        return None, []

    for _ in range(iterations):

        # Losowanie trzech roznych punktow
        indices = np.random.choice(len(points), 3, replace=False)

        sample = points[indices]

        plane = fit_plane_from_points(sample)

        if plane is None:
            continue

        a, b, c, d = plane

        distances = np.abs(
            a * points[:, 0] +
            b * points[:, 1] +
            c * points[:, 2] + d
        )

        inliers = np.where(distances < threshold)[0]

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_plane = plane

    if best_plane is None or len(best_inliers) < 3:
        return None, []

    # Dopasowanie koncowej plaszczyzny metoda SVD
    inlier_points = points[best_inliers]

    centroid = np.mean(inlier_points, axis=0)

    centered_points = inlier_points - centroid

    _, _, vh = np.linalg.svd(centered_points)

    normal = vh[-1]

    normal = normal / np.linalg.norm(normal)

    d = -np.dot(normal, centroid)

    best_plane = np.append(normal, d)

    return best_plane, best_inliers


# ============================================================
# 7. ANALIZA POJEDYNCZEJ CHMURY
# ============================================================

def analyze_cluster(points, cluster_number):

    print("\n======================================")
    print("ANALIZA CHMURY", cluster_number)
    print("======================================")

    plane, inliers = ransac_plane(
        points,
        iterations=1000,
        threshold=0.02
    )

    if plane is None:
        print("Nie udalo sie dopasowac plaszczyzny.")
        return

    a, b, c, d = plane

    normal = np.array([a, b, c])

    # Odleglosci punktow od dopasowanej plaszczyzny
    distances = np.abs(
        points @ normal + d
    )

    mean_distance = np.mean(distances)

    inlier_ratio = len(inliers) / len(points)

    print("Wektor normalny:", normal)

    print(
        "Rownanie plaszczyzny: "
        f"{a:.4f}x + {b:.4f}y + {c:.4f}z + {d:.4f} = 0"
    )

    print("Srednia odleglosc punktow od plaszczyzny:", mean_distance)

    print("Liczba punktow nalezacych do plaszczyzny:", len(inliers))

    print("Procent punktow nalezacych do plaszczyzny:",
          inlier_ratio * 100, "%")

    # Klasyfikacja powierzchni
    if mean_distance < 0.02 and inlier_ratio > 0.90:

        print("\nWYNIK: CHMURA JEST PLASZCZYZNA")

        # Klasyfikacja orientacji
        if abs(normal[2]) > np.cos(np.radians(10)):
            print("Rodzaj plaszczyzny: POZIOMA")

        elif abs(normal[2]) < np.sin(np.radians(10)):
            print("Rodzaj plaszczyzny: PIONOWA")

        else:
            print("Rodzaj plaszczyzny: UKOSNA")

    else:
        print("\nWYNIK: CHMURA NIE JEST PLASZCZYZNA")


# ============================================================
# 8. GRUPOWANIE K-MEANS
# ============================================================

print("\n======================================")
print("GRUPOWANIE K-MEANS")
print("======================================")

kmeans = KMeans(
    n_clusters=3,
    n_init=10
)

labels = kmeans.fit_predict(wszystkie_punkty)


# Utworzenie trzech osobnych chmur punktow
clusters = []

for i in range(3):

    cluster = wszystkie_punkty[labels == i]

    clusters.append(cluster)

    print(
        f"Grupa {i + 1}: {len(cluster)} punktow"
    )


# ============================================================
# 9. ANALIZA GRUP ZA POMOCA RANSAC
# ============================================================

for i, cluster in enumerate(clusters):

    analyze_cluster(cluster, i + 1)


# ============================================================
# 10. WIZUALIZACJA CHMUR PUNKTOW
# ============================================================

fig = plt.figure(figsize=(12, 9))

ax = fig.add_subplot(111, projection="3d")

for i, cluster in enumerate(clusters):

    ax.scatter(
        cluster[:, 0],
        cluster[:, 1],
        cluster[:, 2],
        s=2,
        label=f"Grupa {i + 1}"
    )

ax.set_title("Grupowanie chmur punktow - K-means")

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.legend()

plt.show()
