param(
    [ValidateSet('check', 'demo', 'camera', 'camera-check', 'test')]
    [string]$Mode = 'check',
    [string]$Distribution = 'Ubuntu-22.04',
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RunArgs
)
$ErrorActionPreference = 'Stop'
Write-Host "FoundationPose: starting mode '$Mode'..."
if ($Mode -eq 'camera-check') {
    $python = Join-Path $PSScriptRoot 'upstream\.venv-camera\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) { throw 'Run .\setup_windows_camera.ps1 first.' }
    & $python (Join-Path $PSScriptRoot 'upstream\check_realsense.py') @RunArgs
    exit $LASTEXITCODE
}
$linuxRoot = & wsl.exe -d $Distribution --exec wslpath -a $PSScriptRoot.Replace('\','/')
if ($LASTEXITCODE -ne 0) { throw 'Cannot access the WSL distribution.' }
$entry = $linuxRoot.Trim() + '/upstream/run_wsl.sh'
$camera = $null
try {
    if ($Mode -eq 'camera') {
        $python = Join-Path $PSScriptRoot 'upstream\.venv-camera\Scripts\python.exe'
        if (-not (Test-Path -LiteralPath $python)) { throw 'Run .\setup_windows_camera.ps1 first.' }
        $server = Join-Path $PSScriptRoot 'upstream\serve_realsense.py'
        $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
        $listener.Start()
        $port = $listener.LocalEndpoint.Port
        $listener.Stop()
        $logs = Join-Path $PSScriptRoot 'upstream\debug'
        New-Item -ItemType Directory -Path $logs -Force | Out-Null
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
        $serverArgs = @('-u',('"'+$server+'"'),'--port',$port)
        for ($i = 0; $i -lt $RunArgs.Count; $i++) {
            if ($RunArgs[$i] -match '^--(serial|min-depth|max-depth)(=.*)?$') {
                $serverArgs += $RunArgs[$i]
                if ($RunArgs[$i] -notmatch '=') {
                    $i++
                    if ($i -ge $RunArgs.Count) { throw 'Missing camera option value.' }
                    $serverArgs += $RunArgs[$i]
                }
            }
        }
        $camera = Start-Process -FilePath $python -ArgumentList $serverArgs -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput (Join-Path $logs "camera-server-$stamp.log") `
            -RedirectStandardError (Join-Path $logs "camera-server-$stamp.err.log")
        Write-Host 'Waiting for the D455 camera (up to 25 seconds)...'
        $deadline = [DateTime]::UtcNow.AddSeconds(25)
        $ready = $false
        while ([DateTime]::UtcNow -lt $deadline -and -not $camera.HasExited) {
            try {
                $request = [System.Net.WebRequest]::Create("http://127.0.0.1:$port/health")
                $request.Proxy = $null
                $request.Timeout = 1000
                $response = $request.GetResponse()
                $response.Close()
                $ready = $true
                break
            } catch { Start-Sleep -Milliseconds 200 }
        }
        if (-not $ready) { throw "Camera did not become ready. See $logs\camera-server-$stamp.log and .err.log" }
        Write-Host 'D455 is ready. Starting WSL GPU inference...'
        $RunArgs = @('--source','stream','--stream-url',("http://127.0.0.1:" + $port)) + $RunArgs
    }
    & wsl.exe -d $Distribution --exec bash $entry $Mode @RunArgs
    $result = $LASTEXITCODE
} finally {
    if ($null -ne $camera -and -not $camera.HasExited) {
        # Windows venv Python launches a child interpreter; release both so
        # the camera is available for the next run.
        & taskkill.exe /PID $camera.Id /T /F | Out-Null
    }
}
if ($result -ne 0) {
    Write-Host "FoundationPose stopped with exit code $result. Check the last startup stage and error above." -ForegroundColor Red
}
exit $result
