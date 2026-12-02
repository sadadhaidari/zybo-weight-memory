"""Record the real Windows Qwen/Zybo console and its measured timings to MP4."""
import argparse
import ctypes
from ctypes import wintypes as W
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic,sleep

from paths import HERE, RUNS, SOFTWARE


def console(here, serial, runner):
    k=ctypes.windll.kernel32;u=ctypes.windll.user32
    k.GetStdHandle.restype=W.HANDLE;k.GetConsoleWindow.restype=W.HWND
    handle=k.GetStdHandle(-11); mode=W.DWORD()
    k.GetConsoleMode(handle,ctypes.byref(mode));k.SetConsoleMode(handle,mode.value|4)
    class Coord(ctypes.Structure):
        _fields_=[('x',ctypes.c_short),('y',ctypes.c_short)]
    class Font(ctypes.Structure):
        _fields_=[('cbSize',W.ULONG),('index',W.DWORD),('size',Coord),('family',W.UINT),('weight',W.UINT),('face',W.WCHAR*32)]
    font=Font();font.cbSize=ctypes.sizeof(font);font.size=Coord(0,23);font.weight=400;font.family=54;font.face='Consolas'
    k.SetCurrentConsoleFontEx(handle,False,ctypes.byref(font))
    class Small(ctypes.Structure):
        _fields_=[('left',ctypes.c_short),('top',ctypes.c_short),('right',ctypes.c_short),('bottom',ctypes.c_short)]
    k.SetConsoleScreenBufferSize(handle,Coord(110,200));k.SetConsoleWindowInfo(handle,True,ctypes.byref(Small(0,0,109,30)))
    k.SetConsoleScreenBufferSize(handle,Coord(110,31))
    k.SetConsoleTitleW('Zybo hardware test - Qwen3.5-2B')
    hwnd=k.GetConsoleWindow();u.ShowWindow(hwnd,5);u.SetWindowPos(hwnd,0,60,64,0,0,0x0001|0x0010)
    (here/'capture-hwnd.txt').write_text(str(hwnd))
    for i in range(300):
        if (here/'capture-go.flag').exists(): break
        sleep(.1)

        
    subprocess.run([sys.executable,'-u',str(HERE/'queue_demo.py'),'--serial',serial,'--runner',str(runner),'--out',str(here)],check=True)
    while not (here/'capture-stop.flag').exists(): sleep(.1)

def record(here, serial, runner):
    from PIL import ImageGrab, ImageOps, Image
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("Install ffmpeg and put it on PATH to record an MP4.")
    here.mkdir(parents=True,exist_ok=True)
    frames=here/'frames';frames.mkdir(exist_ok=True)
    if (here/'live-queue.json').exists(): raise SystemExit('Existing measured run present')
    for f in ('capture-hwnd.txt','capture-go.flag','capture-done.flag','capture-error.txt','capture-stop.flag'):
        (here/f).unlink(missing_ok=True)
    ctypes.windll.user32.SetProcessDPIAware()
    proc=subprocess.Popen(['conhost.exe',sys.executable,str(Path(__file__).resolve()),'--console','--out',str(here),
                           '--serial',serial,'--runner',str(runner)],cwd=here,creationflags=subprocess.CREATE_NEW_CONSOLE)
    try:
        start=monotonic()
        while not (here/'capture-hwnd.txt').exists():
            if monotonic()-start>12: raise RuntimeError('Dedicated native console did not start.')
            sleep(.1)
        hwnd=int((here/'capture-hwnd.txt').read_text())
        assert ctypes.windll.user32.IsWindow(hwnd)
        start=monotonic();began=False;ended=None;last='';shots=[];pixels=None
        while monotonic()-start < 110:
            t=monotonic()-start
            if not began and t>=.5:
                (here/'capture-go.flag').write_text('recording');began=True
            raw=ImageGrab.grab(window=hwnd).convert('RGB')
            if raw.width<500 or raw.height<340: raise ValueError(f'Expected visible console window; capture got {raw.size}')
            # Keep the captured window only. Fit directly inside a 16:9 video without stretching.
            out=Image.new('RGB',(1600,900),'#0c0c0c')
            im=ImageOps.contain(raw,(1560,860),Image.Resampling.LANCZOS)
            out.paste(im,((1600-im.width)//2,16))
            now=hashlib.md5(out.tobytes()).hexdigest()
            if now!=last:
                path=frames/f'frame-{len(shots):04}.png';out.save(path)
                shots.append((t,path.name));last=now
            if (here/'capture-error.txt').exists(): raise RuntimeError((here/'capture-error.txt').read_text())
            if (here/'capture-done.flag').exists():
                if ended is None: ended=t
                if t-ended>=4:
                    out.save(here/'queue-poster.png');break
            sleep(.09)
        else: raise RuntimeError('Run did not finish within capture interval')
        total=monotonic()-start
    finally:
        (here/'capture-stop.flag').touch()
    proc.wait(timeout=10)
    parts=[]
    for i,(ts,filename) in enumerate(shots):
        following=shots[i+1][0] if i+1<len(shots) else total
        parts.extend([f"file '{filename}'",f'duration {max(.007,following-ts):.6f}'])
    parts.append(f"file '{shots[-1][1]}'")
    (frames/'timing.txt').write_text('\n'.join(parts)+'\n')
    subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(frames/'timing.txt'),
                    '-vf','fps=12','-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(here/'queue-demo.mp4')],check=True)
    (here/'capture-info.json').write_text(json.dumps(dict(captured_at=datetime.now().astimezone().isoformat(),method='Pillow ImageGrab of actual dedicated conhost window HWND; measured real-time intervals, no simulated transcript or generated frames.',aspect='1600x900',seconds=total,distinct_frames=len(shots),native_window_dimensions=raw.size),indent=2))
    print('Recorded',len(shots),'changes in',round(total,2),'seconds. Native console was',raw.size)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=RUNS/"recording")
    p.add_argument("--runner",type=Path,default=SOFTWARE)
    p.add_argument("--serial",default=os.environ.get("BOARD_CHANNEL"))
    p.add_argument("--console",action="store_true",help=argparse.SUPPRESS)
    args=p.parse_args()
    if not args.serial or os.name!="nt":
        p.error("This recording needs Windows and --serial or BOARD_CHANNEL.")
    (console if args.console else record)(args.out.resolve(),args.serial,args.runner.resolve())
