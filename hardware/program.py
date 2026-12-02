"""Load a Zynq-7020 FPGA bitstream into configuration SRAM only."""
from cable import Cable
from pathlib import Path
import sys, time

def instruction(j, op):
    return j.scan(True,(15<<6)|op,10) & 63

def user_word(j, word):
    return j.scan(False,word,33) & 0xffffffff

def load(j, path):
    ids=j.identify()
    print("JTAG chain", [hex(i) for i in ids])
    if (ids[0] & 0x0fffffff, ids[1]) != (0x03727093,0x4ba00477):
        raise ValueError("Expected XC7Z020 and ARM DAP")
    bit = Path(path).read_bytes()
    if b"7z020" not in bit[:200]:
        raise ValueError("Expected a 7z020 bitstream")
    start = bit.index(bytes.fromhex("aa995566"))
    instruction(j,0x0b)
    for k in range(100):
        if instruction(j,63) & 16:
            break
        time.sleep(.01)
    else:
        raise IOError("INIT did not assert")
    j.write(bytes.fromhex("8f 97 3a"))
    instruction(j,5)
    j.write(bytes.fromhex("4b 02 01"))
    stream = b"\xff"*16+bit[start:]
    for offset in range(0,len(stream),32768):
        block=stream[offset:offset+32768]
        j.write(bytes([0x11])+(len(block)-1).to_bytes(2,"little")+block)
    j.write(bytes.fromhex("4b 00 01 4b 01 01"))
    instruction(j,12)
    j.write(bytes.fromhex("8f ff 00"))
    j.reset()
    status=instruction(j,63)
    print("Configuration IR status",hex(status))
    if status & 0x30 != 0x30:
        raise IOError("DONE or INIT low")

if __name__ == "__main__":
    j=Cable(sys.argv[1])
    try:
        load(j,sys.argv[2])
    finally:
        j.close()

