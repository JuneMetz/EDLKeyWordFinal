#!/bin/bash
# setup_adc.sh - prepares the ADC_test folder on macOS.
#
# Reuses the Nordic files (mdk/ and cmsis/) that setup.sh already
# downloaded into ~/Documents/SD_test, so nothing new is downloaded.
#
# Run from inside the ADC_test folder:   bash setup_adc.sh

cd "$(dirname "$0")"

ok()  { printf "  \033[32mOK\033[0m   %s\n" "$1"; }
bad() { printf "  \033[31mMISSING\033[0m %s\n" "$1"; }

SD_DIR="$HOME/Documents/SD_test"

echo "== 1. Copying mdk/ and cmsis/ from $SD_DIR =="
for d in mdk cmsis; do
    if [ -d "$d" ] && [ -n "$(ls -A "$d" 2>/dev/null)" ]; then
        ok "$d (already here)"
    elif [ -d "$SD_DIR/$d" ]; then
        cp -R "$SD_DIR/$d" .
        ok "$d (copied)"
    else
        bad "$d - run setup.sh in SD_test first"
    fi
done

echo "== 2. Checking files =="
MISSING=0
for f in Makefile main.c adc.c adc.h snapshot_to_csv.py \
         mdk/nrf.h mdk/nrf52805.h mdk/system_nrf52805.c \
         mdk/gcc_startup_nrf52805.S mdk/nrf52805_xxaa.ld mdk/nrf_common.ld \
         cmsis/core_cm4.h; do
    if [ -f "$f" ]; then ok "$f"; else bad "$f"; MISSING=1; fi
done

echo
if [ $MISSING -eq 0 ]; then
    echo "All set. Now run:  make"
else
    echo "Some files are missing (see above). Fix those, then run: make"
fi
