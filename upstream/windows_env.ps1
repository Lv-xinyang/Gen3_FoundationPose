# Dot-source from the native launchers. Changes only this process environment.
$ErrorActionPreference = 'Stop'
$fpRuntime = Join-Path $PSScriptRoot '.runtime-windows'
$fpVenv = Join-Path $PSScriptRoot '.venv-windows'
$fpPython = Join-Path $fpVenv 'Scripts\python.exe'
$env:UV_CACHE_DIR = Join-Path $fpRuntime 'uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $fpRuntime 'python'
$env:UV_HTTP_TIMEOUT = '300'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONFAULTHANDLER = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:NUMBA_CACHE_DIR = Join-Path $fpRuntime 'numba-cache'
$env:TORCH_EXTENSIONS_DIR = Join-Path $fpRuntime 'torch-extensions'
$env:MAX_JOBS = '2'
$env:FOUNDATIONPOSE_DEVICE = 'cuda'
$env:FOUNDATIONPOSE_BATCH_SIZE = '8'
$env:FOUNDATIONPOSE_RENDER_BATCH_SIZE = '32'

function Get-FoundationPoseUniquePaths([string]$Paths) {
    $seen = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    ($Paths.Split(';') | Where-Object { $_ -and $seen.Add($_) }) -join ';'
}

function Enable-FoundationPoseCompiler {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) { throw 'Visual Studio C++ Build Tools are required.' }
    $vsPath = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) { throw 'Install the Desktop development with C++ workload in Visual Studio.' }
    # VS uses reg.exe to discover the Windows SDK; nvdiffrast uses bare "where".
    # Both need System32 in the child process PATH, even if cl.exe is on PATH.
    $env:PATH = Get-FoundationPoseUniquePaths "$env:PATH;$([Environment]::SystemDirectory)"
    $x64Ready = $env:VSINSTALLDIR -and $env:VSINSTALLDIR.TrimEnd('\') -eq $vsPath.TrimEnd('\') -and
        $env:VSCMD_ARG_HOST_ARCH -eq 'x64' -and $env:VSCMD_ARG_TGT_ARCH -eq 'x64' -and
        $env:INCLUDE -and $env:LIB -and $env:WindowsSdkDir -and
        (Get-Command rc.exe -CommandType Application -ErrorAction SilentlyContinue) -and
        (Get-Command cl.exe -CommandType Application -ErrorAction SilentlyContinue)
    if (-not $x64Ready) {
        $env:VSCMD_SKIP_SENDTELEMETRY = '1'
        Import-Module (Join-Path $vsPath 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
        Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
    }
    $env:DISTUTILS_USE_SDK = '1'
    # PyTorch decodes compiler output with the Windows OEM codec. English
    # diagnostics avoid decode failures on Chinese Windows / detached shells.
    $env:VSLANG = '1033'
    $env:CUDA_HOME = Join-Path $fpRuntime 'cuda-12.6'
    $env:CUDA_PATH = $env:CUDA_HOME
    $env:PATH = Get-FoundationPoseUniquePaths "$env:CUDA_HOME\bin;$fpVenv\Scripts;$env:PATH"
    # Re-entering VS from a partially initialized terminal prepends these lists again.
    foreach ($name in 'INCLUDE', 'LIB', 'LIBPATH', 'EXTERNAL_INCLUDE') {
        $value = [Environment]::GetEnvironmentVariable($name, 'Process')
        if ($value) {
            [Environment]::SetEnvironmentVariable($name, (Get-FoundationPoseUniquePaths $value), 'Process')
        }
    }
    # Match nvdiffrast's own compiler lookup before the user selects an object.
    & $env:ComSpec /c 'where cl.exe >nul 2>nul'
    if ($LASTEXITCODE -ne 0) {
        throw "Visual Studio was found at $vsPath, but cmd.exe could not locate cl.exe in the demo environment (PATH length $($env:PATH.Length)). Check the x64 C++ tools and the terminal's PATH."
    }
}
