from pathlib import Path
import json,re
from collections import Counter
from PIL import Image,ImageFont,ImageDraw
p=Path(__file__).resolve().parent/'build'
f=lambda size:ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',size)
im=Image.open(p/'mask-overview.png').convert('RGB')
bounds=(-5.19,-5.24,1580.13,465.28);w,h=im.size
def box(a):
 x,y,r,t=a
 return tuple(round(i) for i in ((x-bounds[0])*w/(bounds[2]-bounds[0]),(bounds[3]-t)*h/(bounds[3]-bounds[1]),(r-bounds[0])*w/(bounds[2]-bounds[0]),(bounds[3]-y)*h/(bounds[3]-bounds[1])))
d=ImageDraw.Draw(im)
for name,label,col in [('PLACED_bf16_encoder','Encoder','#245AB1'),('PLACED_bf16_decoder','Decoder','#754598'),('sram22_1024x32m8w8','4 KiB SRAM','#8C4C0B'),('PLACED_top','Controller and index','#394C61')]:
 x,y,r,b=box(json.loads((p/'placement.json').read_text())['regions'][name])
 d.rectangle((x,y,r,b),outline=col,width=8)
 ft=f(42);tw=d.textlength(label,font=ft);cx=(x+r)//2;cy=(y+b)//2
 d.rectangle((cx-tw/2-20,cy-34,cx+tw/2+20,cy+34),fill='white',outline=col,width=4)
 d.text((cx,cy),label,fill=col,font=ft,anchor='mm')
im.save(p/'regions.png')
lut=re.compile(r'^CLBL[LM]_[LR]_X(\d+)Y(\d+)\.SLICE[LM]_X\d+\.[ABCD]LUT\.INIT')
ram=re.compile(r'^BRAM_[LR]_X(\d+)Y(\d+)\.RAMB18_Y[01]\.IN_USE')
tiles=Counter(); banks=set()
for line in (p.parents[1]/'openxc7/build/top.fasm').open():
 m=lut.match(line)
 if m:tiles[tuple(map(int,m.groups()))]+=1
 m=ram.match(line)
 if m:banks.add(tuple(map(int,m.groups())))
assert banks=={(36,90)}
x0,x1,y0,y1=17,50,69,149
im=Image.new('RGB',(840,700),'#F0F4FA');d=ImageDraw.Draw(im)
def coords(x,y):return 24+23*(x-x0),26+8*(y1-y)
for x,y in tiles:
 if x0<=x<=x1 and y0<=y<=y1:
    a,b=coords(x,y);d.rectangle((a-7,b-2,a+7,b+2),fill='#5883B5')
x,y=coords(36,90);d.ellipse((x-20,y-20,x+20,y+20),fill='white',outline='#A65A0E',width=5);d.rectangle((x-8,y-8,x+8,y+8),fill='#A65A0E')
im.save(p/'fpga-region.png')
