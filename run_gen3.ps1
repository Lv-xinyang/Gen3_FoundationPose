[CmdletBinding()]
param(
    [Parameter(Position=0)]
    [ValidateSet('help','setup','setup-camera','setup-depth','setup-follow','read-state','rgbd','pose','follow-demo','test')]
    [string]$Mode = 'help',
    [string[]]$RunArgs = @()
)
$ErrorActionPreference = 'Stop'
if ($Mode -eq 'help') {
    Write-Host @'
Gen3 + FoundationPose demo (Windows)
  read-state                       Read device status and camera calibration
  rgbd                             Optional RGB-D input preview
  pose -RunArgs @('--publish-pose') Terminal B: tracking and pose publication
  follow-demo -RunArgs @('--follow-mode','pose','--execute')
                                   Terminal A: teach T, enable G, pause P, quit Q
  follow-demo -RunArgs @('--follow-mode','pose','--simulate')
                                   Offline virtual robot, no connection
  follow-demo -RunArgs @('--check') Offline SDK message check
  test                             Offline Gen3 regression suite
  setup / setup-camera / setup-depth / setup-follow
                                   Install isolated Gen3 dependencies
See docs/handoff/RUNBOOK.md and docs/handoff/NETWORK.md.
No command without --execute enables robot motion. Run read-state before pose.
'@
    return
}
. (Join-Path $PSScriptRoot 'upstream\windows_env.ps1')
$gen3Python = Join-Path $PSScriptRoot 'gen3\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $gen3Python)) {
    if ($Mode -in @('setup-camera','setup-depth','setup-follow','read-state','rgbd','pose','follow-demo')) { throw 'Run .\run_gen3.ps1 setup first.' }
    $gen3Python = $fpPython
}
if (-not (Test-Path -LiteralPath $gen3Python)) { throw 'No project Python environment found.' }
$gen3Launcher = [System.Diagnostics.Process]::GetCurrentProcess()
$gen3Affinity = $gen3Launcher.ProcessorAffinity
$gen3SettingsPath = Join-Path $fpRuntime 'launch-settings.json'
try {
    if (Test-Path -LiteralPath $gen3SettingsPath) {
        $gen3Settings = Get-Content -Raw -LiteralPath $gen3SettingsPath | ConvertFrom-Json
        if ($gen3Settings.cpuAffinityMask) {
            $gen3Cpu = Get-CimInstance Win32_Processor
            if (@($gen3Cpu).Count -ne 1 -or $gen3Cpu.Name.Trim() -ne $gen3Settings.cpuModel -or $gen3Cpu.NumberOfLogicalProcessors -ne $gen3Settings.logicalProcessors) {
                throw 'Local CPU stability settings do not match this machine.'
            }
            $gen3Mask = [Convert]::ToInt64($gen3Settings.cpuAffinityMask,16) -band $gen3Affinity.ToInt64()
            if ($gen3Mask -eq 0) { throw 'No allowed CPU in local stability settings.' }
            $gen3Launcher.ProcessorAffinity = [IntPtr]$gen3Mask
        }
    }
    switch ($Mode) {
        'setup' {
            $gen3Env=Join-Path $PSScriptRoot 'gen3\.venv'
            $gen3Python=Join-Path $gen3Env 'Scripts\python.exe'
            if (-not (Test-Path -LiteralPath $gen3Python)) {
                & uv venv --python $fpPython $gen3Env
                if ($LASTEXITCODE -ne 0) { throw 'Failed to create isolated Gen3 environment.' }
            }
            & uv pip install --python $gen3Python -r (Join-Path $PSScriptRoot 'gen3\requirements.txt')
            if ($LASTEXITCODE -ne 0) { throw 'Failed to install the official Kortex SDK.' }
            & $gen3Python -c "from importlib.metadata import version; from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient; from kortex_api.autogen.client_stubs.VisionConfigClientRpc import VisionConfigClient; from kortex_api.autogen.messages import BaseCyclic_pb2; print('SDK import OK:', version('kortex-api')); print('protobuf:', version('protobuf'))"
        }
        'setup-camera' {
            & uv pip install --python $gen3Python -r (Join-Path $PSScriptRoot 'gen3\requirements-camera.txt')
            if ($LASTEXITCODE -ne 0) { throw 'Failed to install Gen3 camera dependencies.' }
            & $gen3Python -c "import cv2, numpy; print('OpenCV:', cv2.__version__, 'NumPy:', numpy.__version__); print('FFmpeg available:', cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG))"
        }
        'setup-depth' {
            & uv pip install --only-binary ':all:' --python $gen3Python -r (Join-Path $PSScriptRoot 'gen3\requirements-depth.txt')
            if ($LASTEXITCODE -ne 0) { throw 'Failed to install Gen3 depth dependencies.' }
            & $gen3Python -u (Join-Path $PSScriptRoot 'gen3\depth.py') --check
        }
        'read-state' { & $gen3Python -u (Join-Path $PSScriptRoot 'gen3\read_state.py') @RunArgs }
        'setup-follow' {
            & uv pip install --only-binary ':all:' --python $gen3Python -r (Join-Path $PSScriptRoot 'gen3\requirements-follow.txt')
            if ($LASTEXITCODE -ne 0) { throw 'Failed to install follow preview dependencies.' }
            & $gen3Python -c "import scipy; from scipy.spatial.transform import Rotation; print('SciPy follow math ready:', scipy.__version__)"
        }
        'follow-demo' { & $gen3Python -u (Join-Path $PSScriptRoot 'gen3\follow_demo.py') @RunArgs }
        'rgbd' { & $gen3Python -u (Join-Path $PSScriptRoot 'gen3\rgbd.py') @RunArgs }
        'pose' { & (Join-Path $PSScriptRoot 'gen3\launch_pose.ps1') -RunArgs $RunArgs }
        'test' { & $gen3Python -m unittest discover -s (Join-Path $PSScriptRoot 'gen3\tests') -v @RunArgs }
    }
    $gen3ExitCode=$LASTEXITCODE
} finally { $gen3Launcher.ProcessorAffinity=$gen3Affinity }
if ($gen3ExitCode -ne 0) { throw "Gen3 diagnostic exited with code $gen3ExitCode. See the report above." }
