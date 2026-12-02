from pathlib import Path
import sys,json,collections,math
here=Path(__file__).resolve().parent/"build"
import klayout.db as db,klayout.lay as lay
L=db.Layout();L.read(str(here/'cells.gds')); L.read(str(here/'bank.gds.gz'))
modules=json.loads((here/'mapped.json').read_text())['modules']
core=L.create_cell('BF16_PLACEMENT_STUDY');bank=L.cell('sram22_1024x32m8w8')
assert bank and L.dbu==0.001
density={}
spec={}
for cell in L.each_cell():
    if cell.name.startswith('sky130_fd_sc_hd__'):
        bb=cell.bbox_per_layer(L.layer(81,4))
        spec[cell.name]=(cell.cell_index(),bb.width(),bb.height())

def logic(mod,width):
    group=L.create_cell('PLACED_'+mod);x=y=0;h=2720;count=0
    for name,inst in sorted(modules[mod]['cells'].items()):
        typ=inst['type']
        if not typ.startswith('sky130_fd_sc_hd__'): continue
        idx,w,ch=spec[typ];assert ch==h
        if x+w>width: x=0;y+=h
        odd=y//h%2; trans=db.Trans(db.Trans.M0 if odd else db.Trans.R0,x,y+h if odd else y)
        group.insert(db.CellInstArray(idx,trans))
        x+=w;count+=1
    density[mod]=count
    return group
enc=logic('bf16_encoder',345000);dec=logic('bf16_decoder',345000);ctl=logic('top',435000)
boxes={}
def put(cell,x,y):
    core.insert(db.CellInstArray(cell.cell_index(),db.Trans(x,y)))
    b=cell.bbox().moved(x,y)
    boxes[cell.name]=[v/1000 for v in (b.left,b.bottom,b.right,b.top)]
gap=15500
put(dec,0,0);put(enc,0,dec.bbox().height()+gap);put(bank,345000+gap,0);put(ctl,345000+2*gap+bank.bbox().width(),0)
opt=db.SaveLayoutOptions();opt.set_format_from_filename('core.oas');opt.select_cell(core.cell_index());L.write(str(here/'core.oas'),opt)
(here/'placement.json').write_text(json.dumps({'regions':boxes,'logic_counts':density},indent=2))
print(boxes,density,flush=True)
v=lay.LayoutView(); v.load_layout(str(here/'core.oas'),0)
cv=v.cellview(0); core2=cv.layout().cell(core.name);v.select_cell(core2.cell_index(),0)
v.max_hier_levels=45
for key,val in [('background-color','#fafbfc'),('grid-visible','false'),('text-visible','false'),('cell-box-visible','false')]: v.set_config(key,val)
colors={65:0x79aab9,66:0x975731,67:0x68899f,68:0x58758d,69:0x546f85,70:0x53819a,71:0x697e9a,72:0x5c7181}
for lp in v.each_layer():
    visible=lp.source_layer in colors and lp.source_datatype==20
    lp.visible=visible
    if visible:
        col=colors[lp.source_layer];lp.fill_color=col;lp.frame_color=col;lp.dither_pattern=0
b=core2.dbbox().enlarged(5,5);w=2600;h=round(w*b.height()/b.width());v.save_image_with_options(str(here/'mask-overview.png'),w,h,0,1,0,b,False)
print(b,w,h,flush=True)
