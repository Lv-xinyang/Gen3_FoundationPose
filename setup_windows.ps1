[CmdletBinding()]
param([switch]$DirectDownload)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'upstream\windows_env.ps1')
Enable-FoundationPoseCompiler
function Invoke-FoundationPoseUv {
    $previousNoProxy = $env:NO_PROXY
    try {
        if ($DirectDownload) { $env:NO_PROXY = '*' }
        & uv @args
        if ($LASTEXITCODE -ne 0) { throw "Dependency command failed with exit code $LASTEXITCODE." }
    } finally {
        if ($DirectDownload) { $env:NO_PROXY = $previousNoProxy }
    }
}
if (-not (Test-Path -LiteralPath $fpPython)) {
    Invoke-FoundationPoseUv venv --managed-python --python 3.11.12 $fpVenv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the native Windows Python environment.' }
}
$cudaArgs = @()
if ($DirectDownload) { $cudaArgs += '--direct-download' }
& $fpPython (Join-Path $PSScriptRoot 'upstream\prepare_windows_cuda.py') @cudaArgs
if ($LASTEXITCODE -ne 0) { throw 'Could not prepare the project CUDA compiler.' }
$torchSha = 'f3af23387ac106b5b01dbef0eb021883e0c00ff4073477b7ce1cbade5ef5038d'
$torchSource = "https://download.pytorch.org/whl/cu126/torch-2.7.1%2Bcu126-cp311-cp311-win_amd64.whl#sha256=$torchSha"
$torchLocal = Join-Path $fpRuntime 'downloads\torch-2.7.1+cu126-cp311-cp311-win_amd64.whl'
if (Test-Path -LiteralPath $torchLocal) {
    if ((Get-FileHash -LiteralPath $torchLocal -Algorithm SHA256).Hash.ToLowerInvariant() -ne $torchSha) { throw 'Cached PyTorch wheel failed SHA256 verification.' }
    $torchSource = $torchLocal
}
Invoke-FoundationPoseUv pip install --python $fpPython $torchSource torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed.' }
Invoke-FoundationPoseUv pip install --python $fpPython -r (Join-Path $PSScriptRoot 'upstream\requirements-windows.txt')
if ($LASTEXITCODE -ne 0) { throw 'Windows dependency installation failed.' }
Invoke-FoundationPoseUv pip install --python $fpPython --no-build-isolation 'https://github.com/NVlabs/nvdiffrast/archive/729261dc64c4241ea36efda84fbf532cc8b425b8.tar.gz'
if ($LASTEXITCODE -ne 0) { throw 'nvdiffrast installation failed.' }
& $fpPython -u (Join-Path $PSScriptRoot 'upstream\check_gpu.py') --device cuda --smoke-test
if ($LASTEXITCODE -ne 0) { throw 'Native Windows GPU verification failed. See the error above.' }
Write-Host 'Native Windows environment ready. Run .\run_windows.ps1 demo, then .\run_windows.ps1 camera.'
