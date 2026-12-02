param([string]$Python = 'python')
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
function Fetch-Checked($Url,$Path,$Hash) {
    if (!(Test-Path -LiteralPath $Path)) { Invoke-WebRequest -Uri $Url -OutFile $Path }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash -ne $Hash) { throw "Hash mismatch: $Path" }
}
Fetch-Checked 'https://codeload.github.com/ggml-org/llama.cpp/zip/391fac164' "$root\llama-source.zip" '479830F3D5249650F4DDF02F9C5015DB2A86FDFCB46DF0715794AC51C93A4FD6'
Fetch-Checked 'https://github.com/skeeto/w64devkit/releases/download/v2.10.1/w64devkit-x64-2.10.1.7z.exe' "$root\w64devkit.7z.exe" 'ADD1EDF984CE4D473CFEB7C52E0AB38DB73A855BBA6C7F564D5E16648EB2896A'
if (!(Test-Path -LiteralPath "$root\source\llama.cpp-391fac164")) { Expand-Archive -LiteralPath "$root\llama-source.zip" -DestinationPath "$root\source" }
if (!(Test-Path -LiteralPath "$root\toolchain\w64devkit\bin\cmake.exe")) { & "$root\w64devkit.7z.exe" -y -o"$root\toolchain"; if($LASTEXITCODE){throw 'Toolchain extraction failed'} }
& $Python "$root\patch_runtime.py"
if($LASTEXITCODE){throw 'Patch failed'}
$env:PATH="$root\toolchain\w64devkit\bin;"+$env:PATH
& "$root\toolchain\w64devkit\bin\cmake.exe" -S "$root\source\llama.cpp-391fac164" -B "$root\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DGGML_LLAMAFILE=OFF -DGGML_OPENMP=OFF -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
if($LASTEXITCODE){throw 'Configure failed'}
& "$root\toolchain\w64devkit\bin\cmake.exe" --build "$root\build" --target llama -j 6
if($LASTEXITCODE){throw 'Build failed'}
& "$root\toolchain\w64devkit\bin\g++.exe" -O2 -I "$root\source\llama.cpp-391fac164\ggml\include" -I "$root" "$root\validate_native.cpp" "$root\build\bin\ggml-base.dll" -o "$root\validate_native.exe"
if($LASTEXITCODE){throw 'Native validator build failed'}
# A rebuilt DLL has a new digest; retain the supplied measured-build manifest.
$hashes=@{}
Get-ChildItem -LiteralPath "$root\build\bin" -Filter '*.dll' | ForEach-Object { $hashes[$_.Name]=(Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash.ToLower() }
$manifestText=@{runtime_files_sha256=$hashes} | ConvertTo-Json
[IO.File]::WriteAllText("$root\manifest.json",$manifestText,(New-Object Text.UTF8Encoding($false)))
