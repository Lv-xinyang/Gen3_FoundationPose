$ErrorActionPreference = 'Stop'
$envDir = Join-Path $PSScriptRoot 'upstream\.venv-camera'
$env:UV_HTTP_TIMEOUT = '300'
if (-not (Test-Path -LiteralPath "$envDir\Scripts\python.exe")) {
    & uv venv --python python $envDir
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the Windows camera environment.' }
}
& uv pip install --python "$envDir\Scripts\python.exe" numpy==2.2.6 opencv-python==4.11.0.86 pyrealsense2==2.59.1.11053
if ($LASTEXITCODE -ne 0) { throw 'Camera dependency installation failed.' }
