[CmdletBinding()]
param([string[]]$RunArgs = @())
$ErrorActionPreference = 'Stop'
$gen3PoseRoot = Split-Path -Parent $PSScriptRoot
$gen3PosePython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$gen3PoseFolder = Join-Path $gen3PoseRoot ('upstream\debug\gen3-pose-' + [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds())
New-Item -ItemType Directory -Path $gen3PoseFolder -ErrorAction Stop | Out-Null
$gen3SourceFolder = Join-Path $gen3PoseFolder 'input'
$gen3ReadyPath = Join-Path $gen3SourceFolder 'ready.json'
$gen3Source = $null
$gen3Ready = $null
$gen3SourceIdentityVerified = $false
$gen3PoseExit = 1
try {
    $gen3SourceArgs = '-u "{0}" --serve --port 0 --no-preview --seconds 0 --output "{1}"' -f (Join-Path $PSScriptRoot 'rgbd.py'), $gen3SourceFolder
    $gen3Source = Start-Process -FilePath $gen3PosePython -ArgumentList $gen3SourceArgs -WindowStyle Hidden -PassThru -WorkingDirectory $gen3PoseRoot -RedirectStandardOutput (Join-Path $gen3PoseFolder 'input.stdout.log') -RedirectStandardError (Join-Path $gen3PoseFolder 'input.stderr.log')
    $gen3Deadline = [DateTime]::UtcNow.AddSeconds(60)
    Write-Host "Starting Gen3 RGB-D input. Logs: $gen3PoseFolder"
    while (-not (Test-Path -LiteralPath $gen3ReadyPath)) {
        if ($gen3Source.HasExited) {
            Get-Content -LiteralPath (Join-Path $gen3PoseFolder 'input.stdout.log') -Tail 12
            Get-Content -LiteralPath (Join-Path $gen3PoseFolder 'input.stderr.log') -Tail 12
            throw 'Gen3 RGB-D input exited before becoming ready.'
        }
        if ([DateTime]::UtcNow -gt $gen3Deadline) { throw 'Timed out starting Gen3 RGB-D input.' }
        Start-Sleep -Milliseconds 200
    }
    $gen3Ready = Get-Content -LiteralPath $gen3ReadyPath -Raw | ConvertFrom-Json
    $gen3ReadyUri = [Uri]$gen3Ready.url
    # Windows venv python.exe can launch the actual interpreter as its child.
    $gen3SourceOwnsServer = $gen3Ready.pid -eq $gen3Source.Id
    if (-not $gen3SourceOwnsServer) {
        $gen3ServerProcess = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + [int]$gen3Ready.pid)
        $gen3SourceOwnsServer = $gen3ServerProcess -and $gen3ServerProcess.ParentProcessId -eq $gen3Source.Id
    }
    if (-not $gen3SourceOwnsServer -or $gen3ReadyUri.Host -ne '127.0.0.1' -or $gen3ReadyUri.Scheme -ne 'http') { throw 'Unexpected camera server identity.' }
    $gen3SourceIdentityVerified = $true
    Write-Host 'Initialization: keep robot and object still. SPACE freezes the preview; click the object outline and press Enter.'
    Write-Host 'Input pairing uses host receive times; dynamic exposure synchronization is not yet validated.'
    $gen3PoseArgs = @('--source','stream','--stream-url',$gen3Ready.url,
        '--mesh',(Join-Path $gen3PoseRoot 'SR300_step_target_M4.stl'),'--mesh-scale','0.001',
        '--mesh-color','255','255','255','--display','--preview','--max-frames','0',
        '--output',(Join-Path $gen3PoseFolder 'pose')) + $RunArgs
    & (Join-Path $gen3PoseRoot 'run_windows.ps1') demo -RunArgs $gen3PoseArgs
    $gen3PoseExit = $LASTEXITCODE
} finally {
    if ($gen3Source -and -not $gen3Source.HasExited) {
        if ($gen3SourceIdentityVerified) {
            try {
                Invoke-WebRequest -Uri ($gen3Ready.url + '/shutdown') -Method Post -Headers @{'X-Gen3-Session'=$gen3Ready.session} -UseBasicParsing -TimeoutSec 3 | Out-Null
            } catch { Write-Host 'Closing the camera input process.' }
        }
        if (-not $gen3Source.WaitForExit(15000)) {
            if ($gen3SourceIdentityVerified -and $gen3Ready.pid -ne $gen3Source.Id) {
                $gen3ServerProcess = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + [int]$gen3Ready.pid)
                if ($gen3ServerProcess -and $gen3ServerProcess.ParentProcessId -eq $gen3Source.Id) { Stop-Process -Id $gen3Ready.pid -Force }
            }
            Stop-Process -Id $gen3Source.Id -Force -ErrorAction SilentlyContinue
        }
    }
    $global:LASTEXITCODE = $gen3PoseExit
}
