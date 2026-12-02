from pathlib import Path
import pymupdf, re
base=Path(__file__).resolve().parents[1] / 'build' / 'schematics'
for path in base.glob("*.svg"):
    if path.stem.endswith("-upright"):
        continue
    raw=path.read_text(encoding="utf-8")
    match=re.search(r'viewBox="0 0 (\d+) (\d+)"',raw)
    if not match or 'transform="rotate(-90)' not in raw:
        continue
    h,w=map(int,match.groups())
    raw=raw.replace(match.group(0),f'viewBox="0 0 {w} {h}" width="{w}" height="{h}"',1)
    raw=re.sub(r'transform="rotate\(-90\) translate\(-[\d.]+\)"','',raw,count=1)
    svg=path.with_name(path.stem+'-upright.svg')
    svg.write_text(raw,encoding="utf-8")
    doc=pymupdf.open(stream=raw.encode(),filetype='svg')
    pix=doc[0].get_pixmap(matrix=pymupdf.Matrix(4,4),alpha=False)
    pix.save(path.with_suffix('.png'))
