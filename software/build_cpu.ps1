param([string]$CompilerBin = '', [string]$Python = 'python', [int]$Jobs = 6)
$ErrorActionPreference = 'Stop'
if ($CompilerBin) { $env:PATH = "$CompilerBin;$env:PATH" }
$source = Join-Path $PSScriptRoot 'source/llama.cpp-391fac164'
$build = Join-Path $PSScriptRoot 'build'
& $Python (Join-Path $PSScriptRoot 'prepare_runtime.py')
if ($LASTEXITCODE) { throw 'Could not prepare the patched llama.cpp source.' }
& cmake -S $source -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DGGML_LLAMAFILE=OFF -DGGML_OPENMP=OFF -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
if ($LASTEXITCODE) { throw 'Configure failed.' }
& cmake --build $build --target llama -j $Jobs
if ($LASTEXITCODE) { throw 'CPU build failed.' }
$digests = [ordered]@{}
foreach ($name in 'ggml-base.dll','ggml-cpu.dll','ggml.dll','libllama.dll') {
    $digests[$name] = (Get-FileHash -LiteralPath "$build/bin/$name" -Algorithm SHA256).Hash.ToLowerInvariant()
}
$json = @{runtime_files_sha256=$digests} | ConvertTo-Json
[IO.File]::WriteAllText("$build/manifest.json", $json)
$env:PATH = "$build/bin;$env:PATH"
foreach ($name in 'test_native','validate_native') {
    & g++ -O2 -I "$source/ggml/include" -I $PSScriptRoot "$PSScriptRoot/$name.cpp" "$build/bin/ggml-base.dll" -o "$build/bin/$name.exe"
    if ($LASTEXITCODE) { throw "Failed to build $name." }
}
& "$build/bin/test_native.exe"
if ($LASTEXITCODE) { throw 'The native codec regression failed.' }
