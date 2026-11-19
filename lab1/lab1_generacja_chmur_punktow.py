import numpy as np

def generate_horizontal_surface(width, length, n):
    """
    Generuje chmurę punktów na poziomej powierzchni.

    width  - szerokość (oś X)
    length - długość (oś Y)
    n      - liczba punktów
    """
    x = np.random.uniform(-width/2, width/2, n)
    y = np.random.uniform(-length/2, length/2, n)
    z = np.zeros(n)

    points = np.column_stack((x, y, z))
    return points


def generate_vertical_surface(width, height, n):
    """
    Generuje chmurę punktów na pionowej powierzchni.

    width  - szerokość (oś X)
    height - wysokość (oś Z)
    n      - liczba punktów
    """
    x = np.random.uniform(-width/2, width/2, n)
    y = np.zeros(n)
    z = np.random.uniform(0, height, n)

    points = np.column_stack((x, y, z))
    return points



def generate_cylindrical_surface(radius, height, n):
    """
    Generuje chmurę punktów na bocznej powierzchni cylindra.

    radius - promień cylindra
    height - wysokość cylindra
    n      - liczba punktów
    """
    theta = np.random.uniform(0, 2*np.pi, n)
    z = np.random.uniform(0, height, n)

    x = radius * np.cos(theta)
    y = radius * np.sin(theta)

    points = np.column_stack((x, y, z))
    return points


def save_to_xyz(points, filename):
    """
    Zapisuje chmurę punktów 3D do pliku XYZ.

    points   - tablica punktów Nx3
    filename - nazwa pliku wyjściowego
    """
    np.savetxt(
        filename,
        points,
        fmt='%.6f',
        delimiter=' ',
        header='X Y Z',
        comments=''
    )

    print(f"Zapisano chmurę punktów do pliku: {filename}")


floor = generate_horizontal_surface(
    width=10,
    length=10,
    n=2000
)

wall = generate_vertical_surface(
    width=10,
    height=5,
    n=2000
)

cylinder = generate_cylindrical_surface(
    radius=2,
    height=5,
    n=2000
)

# Zapis do plików XYZ
save_to_xyz(floor, "powierzchnia_pozioma.xyz")
save_to_xyz(wall, "powierzchnia_pionowa.xyz")
save_to_xyz(cylinder, "powierzchnia_cylindryczna.xyz")
