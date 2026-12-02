from pathlib import Path
import sys
here=Path(__file__).resolve().parent/"build"
import klayout.db as db
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Polygon
from matplotlib.lines import Line2D
ink='#203447'; blue='#245AB1';purple='#78449C'
plt.rcParams.update({'font.family':'Arial','font.size':13.5,'text.color':ink})
def panel():
    fig,ax=plt.subplots(figsize=(4.6,3.3),dpi=235);fig.subplots_adjust(left=.02,bottom=.02,right=.98,top=.98);ax.set_aspect('equal');ax.axis('off');return fig,ax
def wire(points, color=ink, lw=2.2): 
    ax.plot(*zip(*points),color=color,lw=lw,solid_capstyle='round')
def switch(x,y,pm,label):
    wire([(x,y+.34),(x,y+.15),(x-.08,y+.15)])
    wire([(x,y-.34),(x,y-.15),(x-.08,y-.15)])
    wire([(x-.08,y-.2),(x-.08,y+.2)],lw=2.8)
    wire([(x-.15,y-.19),(x-.15,y+.19)],lw=1.7)
    wire([(x-.43,y),(x-.25 if pm else x-.15,y)],blue)
    if pm: ax.add_patch(Circle((x-.2,y),.05,ec=blue,fc='white',lw=1.5,zorder=5))
    ax.text(x-.48,y,label,ha='right',va='center',weight='bold',color=blue)
fig,ax=panel()
for x,a in [(1,'A'),(2.45,'B')]:
    switch(x,2.4,True,a);wire([(x,2.74),(x,2.85),(1.725,2.85)]);wire([(x,2.06),(x,1.94),(1.725,1.94)])
wire([(1.725,2.85),(1.725,3.02)]);ax.text(1.725,3.07,'VDD',ha='center',weight='bold')
wire([(1.725,1.94),(2.75,1.94)]);ax.scatter([1.725],[1.94],s=21,color=ink)
ax.text(2.82,1.94,'Y',va='center',weight='bold',color=purple)
for y,a in [(1.46,'A'),(.68,'B')]:switch(1.725,y,False,a)
wire([(1.725,1.94),(1.725,1.8)]);wire([(1.725,1.12),(1.725,1.02)])
wire([(1.725,.34),(1.725,.24)]);wire([(1.50,.24),(1.95,.24)]);wire([(1.58,.17),(1.87,.17)]);wire([(1.65,.10),(1.80,.10)])
ax.text(2.03,.21,'GND',va='center',fontsize=11)
ax.set_xlim(.0,3.75);ax.set_ylim(0,3.4);fig.savefig(here/'transistors.png',facecolor='white');plt.close(fig)
L=db.Layout();L.read(str(here/'cells.gds'));cell=L.cell('sky130_fd_sc_hd__nand2_1')
layers=[(65,20,'#75AE97','Diffusion'),(66,20,'#D97A44','Polysilicon'),(67,20,'#5182BC','Local metal'),(68,20,'#B4C8E5','Metal 1'),(66,44,'#26394D','Contacts'),(67,44,'#26394D','Contacts')]
fig,ax=panel()
for l,d,color,label in layers:
 for sh in cell.shapes(L.layer(l,d)).each():
    if sh.is_text():continue
    poly=sh.polygon
    pts=[(p.x/1000,p.y/1000) for p in poly.each_point_hull()]
    if len(pts)>2:ax.add_patch(Polygon(pts,closed=True,fc=color,ec=color,lw=.6,alpha=.76 if l in (67,68) and d==20 else 1))
ax.set_xlim(-.1,3.15);ax.set_ylim(-.33,3.10)
for i,(l,d,col,label) in enumerate(layers[:5]):
 y=2.4-i*.45
 ax.plot([1.70,1.95],[y,y],lw=8,solid_capstyle='butt',color=col)
 ax.text(2.05,y,label,fontsize=12.5,va='center')
fig.savefig(here/'nand-masks.png',facecolor='white');plt.close(fig)
