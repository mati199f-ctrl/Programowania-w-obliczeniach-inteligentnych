
import numpy as np
import pyransac3d as pyrsc
import os


# ============================================================
# 1. WCZYTANIE CHMURY PUNKTOW
# ============================================================

def load_point_cloud(filename):
    points = []

    with open(filename, "r") as file:
        for line in file:
            values = line.strip().replace(",", " ").split()

            if len(values) < 3:
                continue

            try:
                x, y, z = map(float, values[:3])
                points.append([x, y, z])
            except ValueError:
                continue

    return np.array(points, dtype=float)


# ============================================================
# 2. WCZYTANIE DANYCH
# ============================================================

filename = "conferenceRoom_1.txt"

points = load_point_cloud(filename)

print("Wczytano chmure punktow.")
print("Liczba punktow:", len(points))


# ============================================================
# 3. PARAMETRY ALGORYTMU
# ============================================================

K = 6

# Maksymalna odleglosc punktu od plaszczyzny.
# Wartosc nalezy dostosowac do jednostek i dokladnosci danych.
threshold = 0.02

# Maksymalna liczba prob RANSAC
max_iterations = 1000

# Folder na wyniki
output_folder = "wyniki_plaszczyzny"

os.makedirs(output_folder, exist_ok=True)


# ============================================================
# 4. ITERACYJNE DOPASOWANIE PLASZCZYZN
# ============================================================

remaining_points = points.copy()

detected_planes = []

for iteration in range(K):

    print("\n===================================")
    print("ITERACJA:", iteration + 1)
    print("===================================")

    if len(remaining_points) < 3:
        print("Za malo punktow do dalszego dopasowania.")
        break

    # Utworzenie obiektu RANSAC
    plane = pyrsc.Plane()

    # Dopasowanie plaszczyzny
    equation, inliers = plane.fit(
        remaining_points,
        thresh=threshold,
        maxIteration=max_iterations
    )

    inliers = np.asarray(inliers, dtype=int)

    # Sprawdzenie wyniku
    if len(inliers) < 3:
        print("Nie znaleziono odpowiedniej plaszczyzny.")
        break

    # Wyodrebnienie punktow nalezacych do plaszczyzny
    plane_points = remaining_points[inliers]

    # Zapis wykrytej plaszczyzny
    detected_planes.append(plane_points)

    output_filename = os.path.join(
        output_folder,
        f"plaszczyzna_{iteration + 1}.xyz"
    )

    np.savetxt(
        output_filename,
        plane_points,
        fmt="%.6f"
    )

    # Wyswietlenie rownania plaszczyzny
    a, b, c, d = equation

    print("Rownanie plaszczyzny:")
    print(
        f"{a:.6f}x + {b:.6f}y + "
        f"{c:.6f}z + {d:.6f} = 0"
    )

    print("Liczba punktow plaszczyzny:", len(plane_points))

    print("Zapisano:", output_filename)

    # Usuniecie punktow plaszczyznowych z chmury
    mask = np.ones(len(remaining_points), dtype=bool)
    mask[inliers] = False

    remaining_points = remaining_points[mask]

    print("Punkty pozostale po usunieciu:", len(remaining_points))


# ============================================================
# 5. ZAPIS PUNKTOW NIEPRZYPISANYCH DO PLASZCZYZN
# ============================================================

remaining_filename = os.path.join(
    output_folder,
    "pozostale_punkty.xyz"
)

np.savetxt(
    remaining_filename,
    remaining_points,
    fmt="%.6f"
)

print("\n===================================")
print("PODSUMOWANIE")
print("===================================")

print("Liczba wykrytych plaszczyzn:", len(detected_planes))

for i, plane_points in enumerate(detected_planes):
    print(
        f"Plaszczyzna {i + 1}: "
        f"{len(plane_points)} punktow"
    )

print("Punkty pozostale:", len(remaining_points))

print("\nWyniki zapisano w folderze:", output_folder)
