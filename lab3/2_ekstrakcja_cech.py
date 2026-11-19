from pathlib import Path
import numpy as np
import pandas as pd
from skimage import io, color
from skimage.feature import graycomatrix, graycoprops


def wczytaj_i_kwantyzuj(sciezka_obrazu: Path, poziomy: int = 64) -> np.ndarray:
    """Wczytuje obraz, konwertuje do skali szarości i redukuje liczbę poziomów jasności."""
    img = io.imread(sciezka_obrazu)

    # Obsługa kanału alfa (RGBA) oraz obrazów już będących w skali szarości
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = img[:, :, :3]
        img_gray = color.rgb2gray(img)  # wartości zmiennoprzecinkowe [0.0, 1.0]
    else:
        img_gray = img.astype(np.float64) / np.max(img) if np.max(img) > 0 else img.astype(np.float64)

    # Kwantyzacja do zakresu [0, poziomy - 1]
    img_quantized = np.floor(img_gray * poziomy).clip(0, poziomy - 1).astype(np.uint8)
    return img_quantized


def ekstrahuj_cechy_glcm(katalog_probek: str, plik_wyjsciowy_csv: str) -> None:
    sciezka_probek = Path(katalog_probek)

    cechy_nazwy = [
        "dissimilarity",
        "correlation",
        "contrast",
        "energy",
        "homogeneity",
        "ASM",
    ]
    odleglosci = [1, 3, 5]
    katy = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    katy_etykiety = ["0", "45", "90", "135"]
    poziomy_jasnosci = 64  # 64 poziomy zgodnie z treścią zadania (dla 5 bitów: 32)

    # Przygotowanie nagłówków kolumn (6 cech * 3 odległości * 4 kąty = 72 cechy)
    kolumny = []
    for cecha in cechy_nazwy:
        for d in odleglosci:
            for kat_str in katy_etykiety:
                kolumny.append(f"{cecha}_d{d}_a{kat_str}")
    kolumny.append("kategoria")

    wiersze_danych = []

    for katalog_kategorii in sorted(sciezka_probek.iterdir()):
        if not katalog_kategorii.is_dir():
            continue

        kategoria = katalog_kategorii.name
        for plik in sorted(katalog_kategorii.glob("*.png")):
            obraz_q = wczytaj_i_kwantyzuj(plik, poziomy=poziomy_jasnosci)

            # Wyznaczenie macierzy GLCM (symmetric=True realizuje symetrię kierunków)
            glcm = graycomatrix(
                obraz_q,
                distances=odleglosci,
                angles=katy,
                levels=poziomy_jasnosci,
                symmetric=True,
                normed=True,
            )

            wektor_cech = []
            for cecha in cechy_nazwy:
                # graycoprops zwraca tablicę (len(odleglosci), len(katy))
                wartosci = graycoprops(glcm, cecha).flatten()
                wektor_cech.extend(wartosci)

            wektor_cech.append(kategoria)
            wiersze_danych.append(wektor_cech)

    df = pd.DataFrame(wiersze_danych, columns=kolumny)
    df.to_csv(plik_wyjsciowy_csv, index=False)
    print(f"Zapisano {len(df)} wektorów cech (po {len(kolumny) - 1} cech) do '{plik_wyjsciowy_csv}'.")


if __name__ == "__main__":
    ekstrahuj_cechy_glcm(
        katalog_probek="probki_tekstur",
        plik_wyjsciowy_csv="cechy_tekstur.csv",
    )