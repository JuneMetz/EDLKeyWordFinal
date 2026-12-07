# Makefile - bare-metal build for the nRF52805 (no Nordic SDK, no Zephyr)
#
# Expected folder layout:
#   project/
#     Makefile  main.c  sd.c  sd.h
#     fatfs/    ff.c ff.h ffconf.h diskio.h          (from elm-chan.org)
#     mdk/      contents of nrfx/mdk from GitHub     (nrf.h, nrf52805.h,
#               system_nrf52805.c, gcc_startup_nrf52805.S, nrf52805_xxaa.ld, ...)
#     cmsis/    contents of CMSIS_5/CMSIS/Core/Include (core_cm4.h, ...)
#
# make            -> build/app.hex
# make flash      -> erase + program + reset, using nrfutil
# make gdbserver  -> start the J-Link GDB server (leave it running)
# make gdb        -> connect GDB to it, to read g_stage / g_error
# make clean

TARGET   := app
BUILD    := build

CC       := arm-none-eabi-gcc
OBJCOPY  := arm-none-eabi-objcopy
SIZE     := arm-none-eabi-size

SRC_C    := main.c sd.c fatfs/ff.c mdk/system_nrf52805.c
SRC_S    := mdk/gcc_startup_nrf52805.S

INC      := -I. -Ifatfs -Imdk -Icmsis

CPU      := -mcpu=cortex-m4 -mthumb -mfloat-abi=soft

CFLAGS   := $(CPU) -std=c99 -Os -g3 -Wall \
            -ffunction-sections -fdata-sections -fno-strict-aliasing \
            -DNRF52805_XXAA $(INC)

# Small stack, no heap: the nRF52805 only has 24 KB of RAM.
ASFLAGS  := $(CPU) -g3 -D__STACK_SIZE=4096 -D__HEAP_SIZE=0 -DNRF52805_XXAA $(INC)

LDFLAGS  := $(CPU) -Lmdk -Tnrf52805_xxaa.ld \
            -Wl,--gc-sections -Wl,-Map=$(BUILD)/$(TARGET).map \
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

# Debugging: run "make gdbserver" in one Terminal window,
# then "make gdb" in a second one.
gdbserver:
	JLinkGDBServer -device nRF52805_xxAA -if SWD -speed 4000

gdb: $(BUILD)/$(TARGET).elf
	arm-none-eabi-gdb $< -ex "target remote :2331" -ex "monitor reset" \
	    -ex "continue"

clean:
	rm -rf $(BUILD)

.PHONY: all flash clean gdbserver gdb
