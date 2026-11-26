[CmdletBinding()]
param(
    [Parameter(Position=0)]
    [ValidateSet('check','demo','camera','camera-check','startup-check')]
    [string]$Mode = 'check',
    [string[]]$RunArgs = @()
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'upstream\windows_env.ps1')
if (-not (Test-Path -LiteralPath $fpPython)) { throw 'Run .\setup_windows.ps1 first.' }
if ($Mode -ne 'camera-check') { Enable-FoundationPoseCompiler }
$fpLauncher = [System.Diagnostics.Process]::GetCurrentProcess()
$fpOriginalAffinity = $fpLauncher.ProcessorAffinity
$fpSettingsPath = Join-Path $fpRuntime 'launch-settings.json'
Push-Location (Join-Path $PSScriptRoot 'upstream')
try {
    # A local, reversible workaround for this machine's native import crashes.
    # Set affinity before Python starts; children inherit it. Restore the shell
    # even on failure. No profile is applied on machines without this local file.
    if (Test-Path -LiteralPath $fpSettingsPath) {
        $fpSettings = Get-Content -Raw -LiteralPath $fpSettingsPath | ConvertFrom-Json
        if ($fpSettings.cpuAffinityMask) {
            $fpCpu = Get-CimInstance Win32_Processor
            if (@($fpCpu).Count -ne 1 -or $fpCpu.Name.Trim() -ne $fpSettings.cpuModel -or $fpCpu.NumberOfLogicalProcessors -ne $fpSettings.logicalProcessors) {
                throw "Local CPU profile does not match this machine. Review $fpSettingsPath."
            }
            $fpMask = [Convert]::ToInt64($fpSettings.cpuAffinityMask, 16)
            $fpMask = $fpMask -band $fpOriginalAffinity.ToInt64()
            if ($fpMask -eq 0) { throw 'Local CPU profile has no allowed processors.' }
            $fpLauncher.ProcessorAffinity = [IntPtr]$fpMask
            Write-Host ('Local stability profile: CPU affinity 0x{0:X}; GPU inference stays enabled.' -f $fpMask)
        }
    }
    switch ($Mode) {
        'startup-check' { & $fpPython -u check_startup.py @RunArgs }
        'check' { & $fpPython -u check_gpu.py --device cuda --smoke-test @RunArgs }
        'demo' { & $fpPython -u run_portable.py --device cuda --batch-size 8 --render-batch-size 32 @RunArgs }
        'camera' {
            Write-Host 'Native Windows: D455 -> CUDA inference -> OpenCV window. Q exits.'
            & $fpPython -u run_portable.py --device cuda --batch-size 8 --render-batch-size 32 --source realsense --mesh (Join-Path $PSScriptRoot 'SR300_step_target_M4.stl') --mesh-scale 0.001 --mesh-color 255 255 255 --max-frames 0 --display --preview @RunArgs
        }
        'camera-check' { & $fpPython -u check_realsense.py @RunArgs }
    }
    $fpExitCode = $LASTEXITCODE
} finally {
    $fpLauncher.ProcessorAffinity = $fpOriginalAffinity
    Pop-Location
}
if ($fpExitCode -ne 0) { throw "FoundationPose exited with code $fpExitCode. See the error above." }
