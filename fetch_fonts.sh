#!/bin/sh
# Downloads the open-source (OFL) caption fonts used by caption_styles.py into ./fonts
cd "$(dirname "$0")" && mkdir -p fonts && cd fonts
base=https://github.com/google/fonts/raw/main/ofl
curl -sfL -o Montserrat-VF.ttf "$base/montserrat/Montserrat%5Bwght%5D.ttf"
curl -sfL -o Anton-Regular.ttf "$base/anton/Anton-Regular.ttf"
curl -sfL -o BebasNeue-Regular.ttf "$base/bebasneue/BebasNeue-Regular.ttf"
curl -sfL -o ArchivoBlack-Regular.ttf "$base/archivoblack/ArchivoBlack-Regular.ttf"
ls -la
