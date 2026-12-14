# Makefile - the bird logger on the nRF52805 (Aarushi's SD_test Makefile, with our sources added)
#
# Uses the MDK, CMSIS and FatFs already in ../SPI/SD_test and the tested ADC driver in ../ADC/ADC_test.
#
# make            -> build/app.hex, prints flash and RAM use (map: build/app.map)
# make flash      -> erase + program + reset, using nrfutil
# make gdbserver  -> start the J-Link GDB server (leave it running)
# make gdb        -> connect GDB to it
# make clean

TARGET   := app
BUILD    := build
SD       := ../SPI/SD_test

# make TEST=1 -> test build in build_test/: audio from a looped clip (test_clip.h), not the mic
ifeq ($(TEST),1)
BUILD    := build_test
TESTDEF  := -DTEST_AUDIO
endif
# make LIVE=1 -> live build in build_live/: audio from the laptop over J-Link (live_mic.py), not the mic
ifeq ($(LIVE),1)
BUILD    := build_live
TESTDEF  := -DLIVE_AUDIO
endif

CC       := arm-none-eabi-gcc
OBJCOPY  := arm-none-eabi-objcopy
SIZE     := arm-none-eabi-size

SRC_C    := main.c \
            ../ADC/ADC_test/adc.c \
            $(SD)/sd.c $(SD)/fatfs/ff.c \
            ../Features/mfcc_june.c \
            ../ML/model.c ../ML/gates.c \
            $(SD)/mdk/system_nrf52805.c
SRC_S    := $(SD)/mdk/gcc_startup_nrf52805.S

INC      := -I. -I../ADC/ADC_test -I$(SD) -I$(SD)/fatfs -I$(SD)/mdk -I$(SD)/cmsis \
            -I../Features -I../ML

CPU      := -mcpu=cortex-m4 -mthumb -mfloat-abi=soft

CFLAGS   := $(CPU) -std=c99 -Os -g3 -Wall \
            -ffunction-sections -fdata-sections -fno-strict-aliasing \
            -DNRF52805_XXAA $(TESTDEF) $(INC)

# No heap: the nRF52805 only has 24 KB of RAM.
ASFLAGS  := $(CPU) -g3 -D__STACK_SIZE=4096 -D__HEAP_SIZE=0 -DNRF52805_XXAA $(INC)

LDFLAGS  := $(CPU) -L$(SD)/mdk -Tnrf52805_xxaa.ld \
            -Wl,--gc-sections -Wl,-Map=$(BUILD)/$(TARGET).map \
            --specs=nano.specs --specs=nosys.specs

vpath %.c $(sort $(dir $(SRC_C)))
vpath %.S $(dir $(SRC_S))
OBJS := $(addprefix $(BUILD)/,$(notdir $(SRC_C:.c=.o) $(SRC_S:.S=.o)))

all: $(BUILD)/$(TARGET).hex
	$(SIZE) $(BUILD)/$(TARGET).elf

$(BUILD)/%.o: %.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.o: %.S
	@mkdir -p $(BUILD)
	$(CC) $(ASFLAGS) -c $< -o $@

$(BUILD)/$(TARGET).elf: $(OBJS)
	$(CC) $(LDFLAGS) $(OBJS) -lm -o $@

$(BUILD)/$(TARGET).hex: $(BUILD)/$(TARGET).elf
	$(OBJCOPY) -O ihex $< $@

flash: $(BUILD)/$(TARGET).hex
	nrfutil device program --firmware $< --options chip_erase_mode=ERASE_ALL
	nrfutil device reset

gdbserver:
	JLinkGDBServer -device nRF52805_xxAA -if SWD -speed 4000

gdb: $(BUILD)/$(TARGET).elf
	arm-none-eabi-gdb $< -ex "target remote :2331" -ex "monitor reset" \
	    -ex "continue"

clean:
	rm -rf $(BUILD)

.PHONY: all flash clean gdbserver gdb
