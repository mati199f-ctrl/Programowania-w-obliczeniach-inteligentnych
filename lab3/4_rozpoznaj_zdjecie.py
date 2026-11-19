from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image
from skimage import color
from skimage.feature import graycomatrix, graycoprops
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def wyciagnij_cechy_z_wycinka(wycinek_rgb: Image.Image, poziomy: int = 64) -> list[float]:
    """Przelicza pojedynczy wycinek 128x128 na 72-elementowy wektor cech GLCM."""
    arr = np.array(wycinek_rgb)
    img_gray = color.rgb2gray(arr)
    img_q = np.floor(img_gray * poziomy).clip(0, poziomy - 1).astype(np.uint8)

    glcm = graycomatrix(
        img_q,
        distances=[1, 3, 5],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=poziomy,
        symmetric=True,
        normed=True,
    )

    cechy_nazwy = ["dissimilarity", "correlation", "contrast", "energy", "homogeneity", "ASM"]
    wektor = []
    for cecha in cechy_nazwy:
        wektor.extend(graycoprops(glcm, cecha).flatten())
    return wektor


def trenuj_i_przypisz_kategorie(
    plik_csv: str,
    sciezka_nowego_zdjecia: str,
    rozmiar_probki: tuple[int, int] = (128, 128),
) -> None:
    # 1. Uczenie klasyfikatora na całym zbiorze danych z pliku CSV
    df = pd.read_csv(plik_csv)
    X_train = df.drop(columns=["kategoria"])
    y_train = df["kategoria"]

    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, random_state=42))
    model.fit(X_train, y_train)

    # 2. Pocięcie nowego zdjęcia na próbki i obliczenie ich cech
    szer_okna, wys_okna = rozmiar_probki
    wektory_nowe = []

    with Image.open(sciezka_nowego_zdjecia) as img:
        img = img.convert("RGB")
        szer_img, wys_img = img.size

        for y in range(0, wys_img - wys_okna + 1, wys_okna):
            for x in range(0, szer_img - szer_okna + 1, szer_okna):
                wycinek = img.crop((x, y, x + szer_okna, y + wys_okna))
                wektory_nowe.append(wyciagnij_cechy_z_wycinka(wycinek))

    # 3. Przypisanie kategorii każdemu wycinkowi i głosowanie większościowe
    X_nowe = pd.DataFrame(wektory_nowe, columns=X_train.columns)
    predykcje = model.predict(X_nowe)

    glosy = Counter(predykcje)
    wybrana_kategoria, liczba_glosow = glosy.most_common(1)[0]
    pewnosc = (liczba_glosow / len(predykcje)) * 100

    print(f"Analizowane zdjęcie: {sciezka_nowego_zdjecia}")
    print(f"Rozkład głosów dla {len(predykcje)} wycinków: {dict(glosy)}")
    print(f"--> Przypisana kategoria: '{wybrana_kategoria}' (zgodność wycinków: {pewnosc:.1f}%)")


if __name__ == "__main__":
    trenuj_i_przypisz_kategorie(
        plik_csv="cechy_tekstur.csv",
        sciezka_nowego_zdjecia="surowe_zdjecia/drewniana_komoda/c7e767e3-4e28-4356-ae5c-88303915c498.jpg",  # Podaj ścieżkę do swojego zdjęcia testowego
        rozmiar_probki=(32, 32),
    )