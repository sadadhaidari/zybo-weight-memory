from pathlib import Path
import json,os,subprocess
source=Path(__file__).resolve().parent
work=source/'build'
work.mkdir(exist_ok=True)
subprocess.run(['yosys','-Q','-q','-p',
    'read_verilog -sv bf16_codec.sv top.v; hierarchy -top top; proc; opt; memory_dff; memory_collect; opt_clean; write_json sky130/build/rtl.json'],
    cwd=source.parent,check=True)
d=json.loads((work/'rtl.json').read_text())
mods=d['modules']
top=mods['top']
# Keep the measured payload array as a macro boundary when mapping the
# surrounding logic. The reference SRAM is dimension matched, not integrated.
mem=top['cells']['payload']
assert mem['type']=='$mem_v2' and [int(mem['parameters'][x],2) for x in ('WIDTH','SIZE')]==[32,1024]
def stub(name,ports):
    bits=2
    mod={'attributes':{'blackbox':'1'},'ports':{},'cells':{},'netnames':{}}
    for n,dr,w in ports:
        ids=list(range(bits,bits+w));bits+=w
        mod['ports'][n]={'direction':dr,'bits':ids}
        mod['netnames'][n]={'hide_name':0,'bits':ids,'attributes':{}}
    mods[name]=mod
stub('PAYLOAD_BANK',[(n,mem['port_directions'][n],len(bits)) for n,bits in mem['connections'].items()])
mem['type']='PAYLOAD_BANK';mem['parameters']={}
ports=top['cells']['tap']['connections']
stub('BSCANE2',[(n,'input' if n=='TDO' else 'output',1) for n in ports]);top['cells']['tap']['parameters']={}
stub('BUFG',[('I','input',1),('O','output',1)])
(work/'core.json').write_text(json.dumps(d))
subprocess.run(['yosys','-Q','-l','map.log','-p',
    'read_json core.json; synth -top top -noabc; dfflibmap -liberty cells.lib; abc -liberty cells.lib; clean; write_json mapped.json'],
    cwd=work,check=True)
