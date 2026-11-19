from pathlib import Path
from PIL import Image


def wytnij_probki(
    katalog_wejsciowy: str,
    katalog_wyjsciowy: str,
    rozmiar_probki: tuple[int, int] = (128, 128),
) -> None:
    """
    Wczytuje obrazy z podkatalogów kategorii, wycina z nich fragmenty
    o zadanym rozmiarze i zapisuje do odpowiadających im folderów wyjściowych.
    """
    sciezka_we = Path(katalog_wejsciowy)
    sciezka_wy = Path(katalog_wyjsciowy)
    szer_okna, wys_okna = rozmiar_probki

    rozszerzenia = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    for katalog_kategorii in sciezka_we.iterdir():
        if not katalog_kategorii.is_dir():
            continue

        nazwa_kategorii = katalog_kategorii.name
        folder_docelowy = sciezka_wy / nazwa_kategorii
        folder_docelowy.mkdir(parents=True, exist_ok=True)

        licznik_probek = 0

        for plik_obrazu in katalog_kategorii.iterdir():
            if plik_obrazu.suffix.lower() not in rozszerzenia:
                continue

            with Image.open(plik_obrazu) as img:
                img = img.convert("RGB")
                szer_img, wys_img = img.size

                # Przesuwanie okna po obrazie bez nakładania (krok = rozmiar okna)
                for y in range(0, wys_img - wys_okna + 1, wys_okna):
                    for x in range(0, szer_img - szer_okna + 1, szer_okna):
                        wycinek = img.crop((x, y, x + szer_okna, y + wys_okna))
                        nazwa_pliku = f"{nazwa_kategorii}_{licznik_probek:04d}.png"
                        wycinek.save(folder_docelowy / nazwa_pliku)
                        licznik_probek += 1

        print(f"Kategoria '{nazwa_kategorii}': zapisano {licznik_probek} próbek.")


if __name__ == "__main__":
    wytnij_probki(
        katalog_wejsciowy="surowe_zdjecia",
        katalog_wyjsciowy="probki_tekstur",
        rozmiar_probki=(128, 128),
    )