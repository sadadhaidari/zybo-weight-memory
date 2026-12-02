"""Volatile JTAG access through the Zybo's Windows FTDI driver (channel A)."""
import ctypes as c
import time
from pathlib import Path

class Cable:
    def __init__(self, serial):
        self.lib = c.WinDLL("ftd2xx.dll")
        self.handle = c.c_void_p()
        rc = self.lib.FT_OpenEx(serial.encode(), 1, c.byref(self.handle))
        if rc:
            raise OSError(f"FT_OpenEx({serial}) returned {rc}")
        self.call("FT_SetTimeouts", 3000, 3000)
        self.call("FT_SetLatencyTimer", 2)
        self.call("FT_SetBitMode", 0, 0)
        self.call("FT_SetBitMode", 0, 2)
        time.sleep(.05)
        self.call("FT_Purge", 3)
        self.write(bytes.fromhex("8a 97 8d 86 09 00 80 88 8b"))
        self.reset()

    def call(self, name, *args):
        rc = getattr(self.lib, name)(self.handle, *args)
        if rc:
            raise OSError(f"{name} returned {rc}")

    def close(self):
        self.call("FT_Close")

    def write(self, data):
        count = c.c_ulong()
        self.call("FT_Write", bytes(data), len(data), c.byref(count))
        if count.value != len(data):
            raise IOError("Short FTDI write")

    def read(self, n):
        buf = c.create_string_buffer(n)
        count = c.c_ulong()
        self.call("FT_Read", buf, n, c.byref(count))
        if count.value != n:
            raise IOError("Short FTDI read")
        return buf.raw

    def reset(self):
        self.write(bytes.fromhex("4b 05 1f"))  # five ones, then idle

    def scan(self, ir, value, width):
        # Enter shift from idle, exit on the final bit, and return to idle.
        out = bytearray((0x4b, 3 if ir else 2, 3 if ir else 1))
        whole, rem = divmod(width-1, 8)
        if whole:
            out += bytes([0x39]) + (whole-1).to_bytes(2,"little")
            out += (value & ((1<<(8*whole))-1)).to_bytes(whole,"little")
        if rem:
            out += bytes([0x3b,rem-1,(value>>(8*whole))&255])
        out += bytes([0x6b,0,1|(((value>>(width-1))&1)<<7),0x4b,1,1,0x87])
        self.write(out)
        reply = self.read(whole + bool(rem) + 1)
        result = int.from_bytes(reply[:whole],"little")
        if rem:
            result |= (reply[whole]>>(8-rem)) << (8*whole)
        return result | ((reply[-1]>>7) << (width-1))

    def identify(self):
        self.reset()
        ids = self.scan(False,0,64)
        return [ids & 0xffffffff, ids>>32]

if __name__ == "__main__":
    import sys
    j = Cable(sys.argv[1])
    try:
        print([hex(i) for i in j.identify()])
    finally:
        j.close()
