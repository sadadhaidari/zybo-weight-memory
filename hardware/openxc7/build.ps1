param([Parameter(Mandatory=$true)][string]$Oss, [Parameter(Mandatory=$true)][string]$OpenXC7)
$ErrorActionPreference = 'Stop'
$Oss = (Resolve-Path $Oss).Path
$OpenXC7 = (Resolve-Path $OpenXC7).Path
$env:OPENXC7_PYTHON = (Get-Command python.exe).Source
$env:PATH = "$Oss/bin;$Oss/lib;$env:PATH"
$out = Join-Path $PSScriptRoot 'build'
New-Item -ItemType Directory -Force $out | Out-Null
foreach ($name in 'top.v','bf16_codec.sv','zybo.xdc') {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot "../$name") -Destination $out
}
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'zybo.sdc') -Destination $out
Push-Location $out
try {
    $part = 'xc7z020clg400-1'
    $db = "$OpenXC7/share/nextpnr/external/prjxray-db/zynq7"
    & yosys -ql synth.log -p 'read_verilog -sv bf16_codec.sv top.v; synth_xilinx -family xc7 -top top; write_json top.json'
    if($LASTEXITCODE){throw 'Synthesis failed'}
    & "$OpenXC7/bin/nextpnr-xilinx.exe" --device $part --freq 15.625 --sdc zybo.sdc -o xdc=zybo.xdc -o fasm=top.fasm --json top.json --report route.json --log route.log
    if($LASTEXITCODE){throw 'Routing failed'}
    & "$OpenXC7/bin/fasm2frames.cmd" --part $part --db-root $db top.fasm > top.frames
    if($LASTEXITCODE){throw 'Frame assembly failed'}
    & "$OpenXC7/bin/xc7frames2bit.exe" --part_file "$db/$part/part.yaml" --part_name $part --frm_file top.frames --output_file top.bit
    if($LASTEXITCODE){throw 'Bitstream assembly failed'}
} finally { Pop-Location }


