"""Live bird logger with laptop audio: the laptop sends its audio to the chip over J-Link, the chip does all the
work (MFCC, model, gates), and the laptop prints the chip's answer every second.

Flash the live build first (make LIVE=1, then load build_live/app.hex), then:

python live_mic.py                 -> laptop microphone
python live_mic.py loopback        -> whatever the laptop is playing (YouTube bird video, no room noise)
python live_mic.py file.wav        -> a recording, as fast as the chip takes it (for testing)
python live_mic.py mic --khz 1000  -> slower SWD clock if the wires give read errors

Needs: SEGGER J-Link software, soundcard, scipy, soundfile (the project .venv has them). Ctrl+C to quit.
How it works: the chip has a mailbox of 4 blocks of 20 ms (live_box in main.c). Its ADC timer still sets the pace:
every 20 ms it takes one block. The laptop keeps the mailbox filled. The chip is reset at start so it begins clean.
"""
import ctypes
import queue
import re
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

JLINK_DLL = r"C:\Program Files\SEGGER\JLink_V1012\JLink_x64.dll"
BIRDS = ["Robin", "Baltimore Oriole", "Blue Jay", "Carolina Wren", "Eastern Phoebe", "Gray Catbird",
         "Red-tailed Hawk", "no bird"]
SYMBOLS = ["live_box", "test_p", "test_t", "test_logged", "dropped", "overrun_count"]
SR, BLOCK, SLOTS, MAGIC = 16000, 320, 4, 0x4C495645
MAX_WAIT = 25  # blocks (0.5 s) the laptop may hold back before it drops old audio to stay live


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
        sys.exit(f"{map_file}: not found {missing} (build with make LIVE=1)")
    return addr


class JLink:
    def __init__(self, khz):
        self.dll = ctypes.cdll.LoadLibrary(JLINK_DLL)
        self.dll.JLINKARM_Open.restype = ctypes.c_char_p
        err = self.dll.JLINKARM_Open()
        if err:
            sys.exit(f"J-Link open failed: {err.decode()}")
        buf = ctypes.create_string_buffer(256)
        self.dll.JLINKARM_ExecCommand(b"device = nRF52805_xxAA", buf, 256)
        self.dll.JLINKARM_TIF_Select(1)  # SWD
        self.dll.JLINKARM_SetSpeed(khz)
        if self.dll.JLINKARM_Connect() < 0:
            sys.exit("J-Link could not connect to the chip (wiring? DK power switch?)")

    retries = 0  # SWD transfers that failed once and worked on a retry (long jumper wires)

    def read32(self, addr, n):
        data, status = (ctypes.c_uint32 * n)(), (ctypes.c_uint8 * n)()
        for _ in range(5):
            if self.dll.JLINKARM_ReadMemU32(ctypes.c_uint32(addr), n, data, status) == n:
                return list(data)
            JLink.retries += 1
            self.dll.JLINKARM_ClrError()
        raise IOError(f"read failed at {addr:#x}")

    def write(self, addr, data):
        for _ in range(5):
            if self.dll.JLINKARM_WriteMem(ctypes.c_uint32(addr), len(data), data) >= 0:
                return
            JLink.retries += 1
            self.dll.JLINKARM_ClrError()
        raise IOError(f"write failed at {addr:#x}")

    def restart_chip(self, magic_addr):
        self.dll.JLINKARM_Reset()
        self.dll.JLINKARM_Halt()
        self.write(magic_addr, struct.pack("<I", 0))  # so an old "LIVE" left in RAM is not taken as the new start
        self.dll.JLINKARM_Go()
        t0 = time.time()
        while self.read32(magic_addr, 1)[0] != MAGIC:
            if time.time() - t0 > 5:
                sys.exit("The chip did not start the live build (flash build_live/app.hex first)")
            time.sleep(0.05)

    def close(self):
        self.dll.JLINKARM_Close()


def to_counts(x):
    """Float audio (-1..1) -> 12-bit ADC counts around 0, like the board's ADC gives main.c."""
    return (np.clip(x, -1, 1 - 1 / 32768) * 32768).astype(np.int16) >> 4


class SoundIn:
    """Records the mic or the loopback at 48 kHz in its own thread, filters and keeps every 3rd sample (16 kHz),
    and puts 20 ms blocks of 12-bit counts into a queue."""
    def __init__(self, mode):
        from scipy.signal import firwin
        import soundcard  # noqa: F401  import in the main thread first (it sets up COM here)
        self.mode, self.q, self.error, self.name = mode, queue.Queue(), "", ""
        self.h = firwin(63, 7000, fs=48000)       # low pass before keeping every 3rd sample
        self.zi = np.zeros(len(self.h) - 1)
        self.phase, self.rest = 0, np.zeros(0, np.int16)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        ctypes.windll.ole32.CoInitializeEx(None, 0)  # Windows audio needs COM in every thread
        try:
            import soundcard as sc
            from scipy.signal import lfilter
            if self.mode == "loopback":
                dev = sc.get_microphone(sc.default_speaker().name, include_loopback=True)
            else:
                dev = sc.default_microphone()
            self.name = dev.name.encode("ascii", "ignore").decode()
            with dev.recorder(samplerate=48000, channels=1, blocksize=960) as rec:
                while True:
                    a = rec.record(numframes=960).mean(axis=1)        # 20 ms at 48 kHz
                    y, self.zi = lfilter(self.h, 1.0, a, zi=self.zi)
                    y16 = y[self.phase::3]
                    self.phase = (self.phase - len(a)) % 3
                    self.rest = np.concatenate([self.rest, to_counts(y16)])
                    while len(self.rest) >= BLOCK:
                        self.q.put(self.rest[:BLOCK].copy())
                        self.rest = self.rest[BLOCK:]
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"


def file_blocks(path):
    """A recording as 20 ms blocks of 12-bit counts (.raw = 16-bit 16 kHz mono)."""
    if path.suffix.lower() == ".raw":
        x = np.fromfile(path, dtype=np.int16) >> 4
    else:
        import soundfile
        from scipy.signal import resample_poly
        from math import gcd
        a, sr = soundfile.read(path, dtype="float32", always_2d=True)
        a = a.mean(axis=1)
        if sr != SR:
            g = gcd(sr, SR)
            a = resample_poly(a, SR // g, sr // g)
        x = to_counts(a)
    return [x[i:i + BLOCK].astype(np.int16) for i in range(0, len(x) - BLOCK + 1, BLOCK)]


def main():
    args = sys.argv[1:]
    khz = 2000
    if "--khz" in args:
        i = args.index("--khz")
        khz = int(args[i + 1])
        del args[i:i + 2]
    csv = None
    if "--csv" in args:
        i = args.index("--csv")
        csv = open(args[i + 1], "w")
        del args[i:i + 2]
    stop = None
    if "--for" in args:                               # stop after this many seconds
        i = args.index("--for")
        stop = time.time() + float(args[i + 1])
        del args[i:i + 2]
    source = args[0] if args else "mic"

    addr = read_addresses(Path(__file__).parent / "build_live" / "app.map")
    box = addr["live_box"]
    blk_addr = box + 16
    jl = JLink(khz)
    jl.restart_chip(box)

    if source in ("mic", "loopback"):
        sound, blocks = SoundIn(source), None
        time.sleep(0.5)
        if sound.error:
            sys.exit(sound.error)
        print(f"Live audio from: {sound.name}")
    else:
        sound, blocks = None, file_blocks(Path(source))
        print(f"Playing {source} into the chip ({len(blocks) * BLOCK / SR:.0f} s)")
    print("The chip does MFCC, model and gates; this laptop only sends audio and reads the answer.\n")
    head = f" {'second':>6} | {'chip top answer':<27} | {'score':>6} | log"
    print(head + "\n" + re.sub(r"[^|]", "-", head))

    wr, waiting, next_file, end = 0, [], 0, None
    last_t, last_logged, late_drops = 0, None, 0
    try:
        while stop is None or time.time() < stop:
            if sound is not None:
                while not sound.q.empty():
                    waiting.append(sound.q.get())
                if len(waiting) > MAX_WAIT:              # chip clock and laptop clock drift apart: stay live
                    late_drops += len(waiting) - MAX_WAIT
                    waiting = waiting[-MAX_WAIT:]
            elif next_file < len(blocks) and len(waiting) < SLOTS:
                waiting.append(blocks[next_file])
                next_file += 1

            rd = jl.read32(box + 8, 1)[0]
            sent = 0
            while waiting and wr - rd < SLOTS:
                jl.write(blk_addr + (wr % SLOTS) * BLOCK * 2, waiting.pop(0).tobytes())
                wr += 1
                sent += 1
            if sent:
                jl.write(box + 4, struct.pack("<I", wr))

            t = jl.read32(addr["test_t"], 1)[0]
            if t != last_t:
                p = [struct.unpack("<f", struct.pack("<I", w))[0] for w in jl.read32(addr["test_p"], 8)]
                logged = jl.read32(addr["test_logged"], 1)[0]
                underrun = jl.read32(box + 12, 1)[0]
                dropped = jl.read32(addr["dropped"], 1)[0]
                lost = jl.read32(addr["overrun_count"], 1)[0]
                k = max(range(8), key=lambda c: p[c])
                mark = "LOGGED" if last_logged is not None and logged > last_logged else "      "
                note = "".join([f"  underruns {underrun}" if underrun else "",
                                f"  chip dropped {dropped}" if dropped else "",
                                f"  ADC blocks lost {lost}" if lost else "",
                                f"  laptop skipped {late_drops * 20} ms" if late_drops else ""])
                print(f" {t:6d} | {BIRDS[k]:<16} {'#' * round(p[k] * 10):<10} | {p[k] * 100:4.0f} % | {mark}{note}",
                      flush=True)
                if csv:
                    csv.write(f"{t}," + ",".join(f"{v:.6f}" for v in p) + f",{underrun},{dropped},{lost}\n")
                last_t, last_logged = t, logged
            if blocks is not None and next_file >= len(blocks) and not waiting:
                end = end or time.time()
                if time.time() - end > 1.5:                # file done: the chip had time to score its last second
                    break
            if not sent:
                time.sleep(0.004)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"\nLines logged since start: {last_logged}   (SWD retries: {JLink.retries})")
        if csv:
            csv.close()
        jl.close()


if __name__ == "__main__":
    main()
