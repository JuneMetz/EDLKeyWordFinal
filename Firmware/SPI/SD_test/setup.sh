#!/bin/bash
# setup.sh - builds the sdtest/ folder layout on macOS.
#
# Put this file in the same folder as sd.c, sd.h, main.c and Makefile,
# then run:   bash setup.sh
#
# It will:
#   1. check the tools are installed
#   2. download the Nordic MDK (nrfx/mdk) into ./mdk
#   3. download the CMSIS core headers into ./cmsis
#   4. download FatFs into ./fatfs and set ffconf.h for this project
#   5. check every file the Makefile needs is present

set -e
cd "$(dirname "$0")"

ok()   { printf "  \033[32mOK\033[0m   %s\n" "$1"; }
bad()  { printf "  \033[31mMISSING\033[0m %s\n" "$1"; }

echo "== 1. Checking tools =="
for t in git make arm-none-eabi-gcc nrfutil JLinkExe; do
    if command -v "$t" >/dev/null 2>&1; then ok "$t"; else bad "$t  (see setup steps)"; fi
done

TMP="$(mktemp -d)"

echo "== 2. Nordic MDK -> ./mdk =="
if [ ! -f mdk/nrf.h ]; then
    # Use a fixed v3 release (MDK in ./mdk); fall back to the latest version.
    git clone --depth 1 --branch v3.6.0 https://github.com/NordicSemiconductor/nrfx "$TMP/nrfx" \
      || git clone --depth 1 https://github.com/NordicSemiconductor/nrfx "$TMP/nrfx"
    mkdir -p mdk
    # Find the folder that holds nrf.h wherever it lives, and copy it.
    NRF_H="$(find "$TMP/nrfx" -name nrf.h -path '*mdk*' | head -n1)"
    [ -z "$NRF_H" ] && NRF_H="$(find "$TMP/nrfx" -name nrf.h | head -n1)"
    if [ -z "$NRF_H" ]; then
        echo "  Could not find nrf.h in the nrfx download."; exit 1
    fi
    cp -R "$(dirname "$NRF_H")/." mdk/
    # Pick up any needed file that lives in a different folder.
    for f in nrf52805.h nrf52805_bitfields.h system_nrf52805.c system_nrf52805.h \
             gcc_startup_nrf52805.S nrf52805_xxaa.ld nrf_common.ld; do
        if [ ! -f "mdk/$f" ]; then
            P="$(find "$TMP/nrfx" -name "$f" | head -n1)"
            [ -n "$P" ] && cp "$P" mdk/
        fi
    done
fi
ok "mdk"

echo "== 3. CMSIS core headers -> ./cmsis =="
if [ ! -f cmsis/core_cm4.h ]; then
    # Sparse checkout: only the one folder we need (the full repo is huge)
    git clone --depth 1 --filter=blob:none --sparse \
        https://github.com/ARM-software/CMSIS_5 "$TMP/cmsis5"
    (cd "$TMP/cmsis5" && git sparse-checkout set CMSIS/Core/Include)
    mkdir -p cmsis
    cp -R "$TMP/cmsis5/CMSIS/Core/Include/." cmsis/
fi
ok "cmsis"

echo "== 4. FatFs -> ./fatfs =="
if [ ! -f fatfs/ff.c ]; then
    mkdir -p fatfs
    if curl -fsSL -o "$TMP/ff.zip" http://elm-chan.org/fsw/ff/arc/ff15a.zip \
       || curl -fsSL -o "$TMP/ff.zip" http://elm-chan.org/fsw/ff/arc/ff15.zip; then
        unzip -q "$TMP/ff.zip" -d "$TMP/ff"
        SRC="$(dirname "$(find "$TMP/ff" -name ff.c | head -n1)")"
        cp "$SRC/ff.c" "$SRC/ff.h" "$SRC/ffconf.h" "$SRC/diskio.h" fatfs/
    else
        echo
        echo "  Could not download FatFs automatically."
        echo "  Go to http://elm-chan.org/fsw/ff/ , download the latest zip,"
        echo "  and copy ff.c ff.h ffconf.h diskio.h from its source/ folder"
        echo "  into $(pwd)/fatfs/  - then run this script again."
        exit 1
    fi
fi

# Set the ffconf.h options this project needs (macOS sed needs -i '')
CONF=fatfs/ffconf.h
set_opt() { sed -i '' -E "s/^#define[[:space:]]+$1[[:space:]]+[0-9]+/#define $1\t$2/" "$CONF"; }
set_opt FF_FS_READONLY 0
set_opt FF_USE_MKFS    0
set_opt FF_USE_LFN     0
set_opt FF_CODE_PAGE   437
set_opt FF_FS_EXFAT    0
set_opt FF_FS_TINY     1
set_opt FF_FS_NORTC    0
set_opt FF_MAX_SS      512
ok "fatfs (ffconf.h configured)"

rm -rf "$TMP"

echo "== 5. Checking all files the Makefile needs =="
MISSING=0
for f in Makefile main.c sd.c sd.h \
         fatfs/ff.c fatfs/ff.h fatfs/ffconf.h fatfs/diskio.h \
         mdk/nrf.h mdk/nrf52805.h mdk/system_nrf52805.c \
         mdk/gcc_startup_nrf52805.S mdk/nrf52805_xxaa.ld mdk/nrf_common.ld \
         cmsis/core_cm4.h; do
    if [ -f "$f" ]; then ok "$f"; else bad "$f"; MISSING=1; fi
done

# sd.c must NOT be compiled next to FatFs's template diskio.c
[ -f fatfs/diskio.c ] && { echo "  Removing fatfs/diskio.c (sd.c replaces it)"; rm fatfs/diskio.c; }

echo
if [ $MISSING -eq 0 ]; then
    echo "All set. Now run:  make"
else
    echo "Some files are missing (see above). Fix those, then run: make"
fi
