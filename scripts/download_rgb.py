# download_rgb.py
# Role: Download the DIV2K validation photographs used to train the compensation model.

import urllib.request
import zipfile

from src.config import RGB_DIR

URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"


def main():
    if list(RGB_DIR.rglob("*.png")):
        print("Already present:", RGB_DIR)
        return
    RGB_DIR.mkdir(parents=True, exist_ok=True)
    archive = RGB_DIR/"DIV2K_valid_HR.zip"
    print("Downloading", URL)
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as file:
        file.extractall(RGB_DIR)
    archive.unlink()
    print("Images:", len(list(RGB_DIR.rglob("*.png"))))


if __name__ == "__main__":
    main()
