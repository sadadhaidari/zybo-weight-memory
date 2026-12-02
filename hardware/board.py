"""JTAG protocol for the FPGA block store. A scan returns the previous command's response."""
import struct
from cable import Cable
from program import instruction

def cmd(op,index=0,value=0):
    return op<<44 | index<<32 | value

class Board:
    def __init__(self, serial):
        self.j=Cable(serial)
        try:
            ids=self.j.identify()
            if (ids[0]&0x0fffffff,ids[1])!=(0x03727093,0x4ba00477):
                raise ValueError(f"Unexpected JTAG chain {ids}")
            instruction(self.j,2)
            if self.commands([cmd(11)])[0]!=0x6005bf16: raise ValueError("Unexpected USER1 signature")
        except Exception:
            self.j.close()
            raise

    def __enter__(self): return self
    def __exit__(self,*args): self.j.close()

    def commands(self,commands):
        # Six whole bytes of USER1, then the ARM bypass bit on exit.
        output=[]
        for start in range(0,len(commands),64):
            chunk=commands[start:start+64]+[0]
            tx=bytearray()
            for word in chunk:
                tx+=bytes.fromhex("4b 02 01 39 05 00")+word.to_bytes(6,"little")
                tx+=bytes.fromhex("6b 00 01 4b 01 01")
                idle_bytes=12 if word>>44 in (2,3) else 3
                tx+=bytes([0x8f,idle_bytes-1,0])
            self.j.write(tx+b"\x87")
            reply=self.j.read(len(chunk)*7)
            output.extend(int.from_bytes(reply[i:i+4],"little") for i in range(7,len(reply),7))
        return output

    def put(self,raw,base):
        words=struct.unpack("<16I",raw)
        self.commands([cmd(1,i,v) for i,v in enumerate(words)]+[cmd(2,value=base)])

    def get(self,slot):
        values=self.commands([cmd(3,slot)]+[cmd(4,i) for i in range(16)]+[cmd(10)])
        return struct.pack("<16I",*values[1:17]),values[-1]

    def embedding(self,raw,base):
        if len(raw)!=4096: raise ValueError("Expected 2048 BF16 words")
        self.commands([cmd(7)])
        for i in range(64): self.put(raw[64*i:64*i+64],base)
        status=self.commands([cmd(6)])[0]
        if status>>11!=64: raise ValueError(f"Unexpected embedding bank status {status:x}")
        rows=[self.get(i)[0] for i in range(64)]
        return b"".join(rows),dict(frames=64,raw_bytes=4096,payload_word_bytes=(status&2047)*4,descriptor_bytes=256)
