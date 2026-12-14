"""Live view of the bird logger: reads the chip's scores over J-Link once a second while it runs.

python live_view.py                -> normal build (the real device: board mic, ADC, SD)
python live_view.py build_test     -> test build (make TEST=1, stored phoebe clip)
python live_view.py build 30       -> stop after 30 s
For the live build use live_mic.py instead (it also sends the audio).

Needs the board wired to the nRF52-DK (SWDCLK, SWDIO, VTG) and the SEGGER J-Link software.
Reading RAM does not stop the chip. Ctrl+C to quit.
"""
import ctypes
import re
import struct
import sys
import time
from pathlib import Path

JLINK_DLL = r"C:\Program Files\SEGGER\JLink_V1012\JLink_x64.dll"
BIRDS = ["Robin", "Baltimore Oriole", "Blue Jay", "Carolina Wren", "Eastern Phoebe", "Gray Catbird",
         "Red-tailed Hawk", "no bird"]
SYMBOLS = ["test_p", "test_t", "test_logged", "dropped", "overrun_count"]


def read_addresses(map_file):
    addr, pending = {}, None
    for line in map_file.read_text().splitlines():
        m = re.match(r"^\s+0x([0-9a-fA-F]+)\s+(\w+)\s*$", line)
        if m and m.group(2) in SYMBOLS:
            addr[m.group(2)] = int(m.group(1), 16)
        m = re.match(r"^\s*\.bss\.(\w+)\s*(?:0x([0-9a-fA-F]+))?", line)   # static variables (overrun_count in adc.c)
        if m:
            pending = m.group(1)
            line = "" if m.group(2) is None else line
        if pending in SYMBOLS and pending not in addr:
            a = re.search(r"0x([0-9a-fA-F]+)", line)
            if a:
                addr[pending] = int(a.group(1), 16)
                pending = None
    missing = [s for s in SYMBOLS if s not in addr]
    if missing:
        sys.exit(f"{map_file}: not found {missing} (build it first: make, or make TEST=1)")
    return addr


class JLink:
    def __init__(self):
        self.dll = ctypes.cdll.LoadLibrary(JLINK_DLL)
        self.dll.JLINKARM_Open.restype = ctypes.c_char_p
        err = self.dll.JLINKARM_Open()
        if err:
            sys.exit(f"J-Link open failed: {err.decode()}")
        buf = ctypes.create_string_buffer(256)
        self.dll.JLINKARM_ExecCommand(b"device = nRF52805_xxAA", buf, 256)
        self.dll.JLINKARM_TIF_Select(1)  # SWD
        self.dll.JLINKARM_SetSpeed(1000)
        if self.dll.JLINKARM_Connect() < 0:
            sys.exit("J-Link could not connect to the chip (wiring? DK power switch?)")

    def read32(self, addr, n):
        data = (ctypes.c_uint32 * n)()
        status = (ctypes.c_uint8 * n)()
        got = self.dll.JLINKARM_ReadMemU32(ctypes.c_uint32(addr), n, data, status)
        if got != n:
            raise IOError("read failed")
        return list(data)

    def close(self):
        self.dll.JLINKARM_Close()


def main():
    build = sys.argv[1] if len(sys.argv) > 1 else "build"
    addr = read_addresses(Path(__file__).parent / build / "app.map")
    jl = JLink()
    print(f"Connected. Chip runs on its own; this laptop only reads its RAM.  ({build})\n")
    head = f" {'second':>6} | {'chip top answer':<27} | {'score':>6} | log"
    print(head + "\n" + re.sub(r"[^|]", "-", head))
    last_t, last_logged = None, None
    stop = time.time() + float(sys.argv[2]) if len(sys.argv) > 2 else None  # optional run time in seconds
    try:
        while stop is None or time.time() < stop:
            t = jl.read32(addr["test_t"], 1)[0]
            if t != last_t and t > 0:
                p = [struct.unpack("<f", struct.pack("<I", w))[0] for w in jl.read32(addr["test_p"], 8)]
                logged = jl.read32(addr["test_logged"], 1)[0]
                dropped = jl.read32(addr["dropped"], 1)[0]
                lost = jl.read32(addr["overrun_count"], 1)[0]
                k = max(range(8), key=lambda c: p[c])
                bar = "#" * round(p[k] * 10)
                mark = "LOGGED" if last_logged is not None and logged > last_logged else ""
                note = "".join([f"  chip dropped {dropped}" if dropped else "",
                                f"  ADC blocks lost {lost}" if lost else ""])
                print(f" {t:6d} | {BIRDS[k]:<16} {bar:<10} | {p[k] * 100:4.0f} % | {mark:<6}{note}", flush=True)
                last_t, last_logged = t, logged
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"\nLines logged since power-on: {last_logged}")
        jl.close()


if __name__ == "__main__":
    main()
