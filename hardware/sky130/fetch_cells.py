"""Download the three library files used in the placement study."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

cells = 'https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/2ad285f9e2d80d1ead74e5ac90c0c4c018e2924f/flow/platforms/sky130hd/'
sram = 'https://raw.githubusercontent.com/ucb-substrate/sram22_sky130_macros/de0a9a7cdabf941c807a5ab35864f80d97fccfea/sram22_1024x32m8w8/'
files = [
    ('cells.lib', cells+'lib/sky130_fd_sc_hd__tt_025C_1v80.lib', 'ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9'),
    ('cells.gds', cells+'gds/sky130_fd_sc_hd.gds', '15240e34c50e42419336c0f3f498aaeac1e1e403c62134c0eee088225b69dc13'),
    ('bank.gds.gz', sram+'sram22_1024x32m8w8.gds.gz', '1e41987da58d586823b457b45d1859df5098c288ff2b1d4dded3f777a70c8ab4'),
]

if __name__ == '__main__':
    directory = Path(__file__).resolve().parent/'build'
    directory.mkdir(exist_ok=True)
    for name, url, digest in files:
        target = directory/name
        if target.is_file() and sha256(target.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f'{name} differs from the library used in the study')
        target.write_bytes(data)
