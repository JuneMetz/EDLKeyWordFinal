# Makefile - ADC test for the nRF52805 (bare metal)
#
# Folder layout:
#   ADC_test/
#     Makefile  main.c  adc.c  adc.h  setup_adc.sh  snapshot_to_csv.py
#     mdk/    (copied from SD_test by setup_adc.sh)
#     cmsis/  (copied from SD_test by setup_adc.sh)
#
# make            -> build/adc_test.hex
# make flash      -> erase + program + reset
# make gdbserver  -> start J-Link GDB server (leave running in window 1)
# make gdb        -> connect GDB (window 2) to read the g_xxx results
# make snapshot   -> (gdbserver running) save the latest 320 samples to
#                    snapshot.csv, ready to open in Excel / Numbers
# make clean

TARGET   := adc_test
BUILD    := build

# Board: "make" or "make BOARD=pcb" builds for your nRF52805 PCB.
#        "make BOARD=dk" builds for the nRF52 DK (nRF52832 chip).
# Always "make clean" when switching boards.
BOARD    ?= pcb
ifeq ($(BOARD),dk)
  CHIP_DEF := NRF52832_XXAA
  SYS_C    := mdk/system_nrf52.c
  STARTUP  := mdk/gcc_startup_nrf52.S
  LDSCRIPT := nrf52_xxaa.ld
  JLINKDEV := nRF52832_xxAA
else
  CHIP_DEF := NRF52805_XXAA
  SYS_C    := mdk/system_nrf52805.c
  STARTUP  := mdk/gcc_startup_nrf52805.S
  LDSCRIPT := nrf52805_xxaa.ld
  JLINKDEV := nRF52805_xxAA
endif

CC       := arm-none-eabi-gcc
OBJCOPY  := arm-none-eabi-objcopy
SIZE     := arm-none-eabi-size
GDB      := arm-none-eabi-gdb

SRC_C    := main.c adc.c $(SYS_C)
SRC_S    := $(STARTUP)

INC      := -I. -Imdk -Icmsis
CPU      := -mcpu=cortex-m4 -mthumb -mfloat-abi=soft

CFLAGS   := $(CPU) -std=c99 -Os -g3 -Wall \
            -ffunction-sections -fdata-sections -fno-strict-aliasing \
            -D$(CHIP_DEF) $(INC)

ASFLAGS  := $(CPU) -g3 -D__STACK_SIZE=4096 -D__HEAP_SIZE=0 -D$(CHIP_DEF) $(INC)

LDFLAGS  := $(CPU) -Lmdk -T$(LDSCRIPT) \
            -Wl,--gc-sections -Wl,-Map=$(BUILD)/$(TARGET).map \
            -Wl,--no-warn-rwx-segments \
            --specs=nano.specs --specs=nosys.specs

OBJS := $(addprefix $(BUILD)/,$(SRC_C:.c=.o) $(SRC_S:.S=.o))

all: $(BUILD)/$(TARGET).hex
	$(SIZE) $(BUILD)/$(TARGET).elf

$(BUILD)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.o: %.S
	@mkdir -p $(dir $@)
	$(CC) $(ASFLAGS) -c $< -o $@

$(BUILD)/$(TARGET).elf: $(OBJS)
	$(CC) $(LDFLAGS) $(OBJS) -o $@

$(BUILD)/$(TARGET).hex: $(BUILD)/$(TARGET).elf
	$(OBJCOPY) -O ihex $< $@

flash: $(BUILD)/$(TARGET).hex
	nrfutil device program --firmware $< --options chip_erase_mode=ERASE_ALL
	nrfutil device reset

gdbserver:
	JLinkGDBServer -device $(JLINKDEV) -if SWD -speed 4000

gdb: $(BUILD)/$(TARGET).elf
	$(GDB) $< -ex "target remote :2331" -ex "monitor reset" -ex "continue"

# Halts the chip briefly, copies g_snapshot to snapshot.bin, lets it run on,
# then converts it to snapshot.csv.
snapshot: $(BUILD)/$(TARGET).elf
	$(GDB) -batch $< -ex "target remote :2331" \
	    -ex "dump binary memory snapshot.bin (char*)&g_snapshot (char*)&g_snapshot + sizeof(g_snapshot)" \
	    -ex "print g_seconds" -ex "print g_mean_mV" -ex "print g_p2p_mV" \
	    -ex "monitor go" -ex "detach"
	python3 snapshot_to_csv.py snapshot.bin

recover:
	nrfutil device recover

clean:
	rm -rf $(BUILD) snapshot.bin

.PHONY: all flash gdbserver gdb snapshot clean recover
