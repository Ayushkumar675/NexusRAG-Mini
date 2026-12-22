$ErrorActionPreference = "Continue"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PidFile = Join-Path $Root ".run\api.pid"

if (Test-Path $PidFile) {
    $rawPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
    if ($rawPid -match '^\d+$') {
        $proc = Get-Process -Id ([int]$rawPid) -ErrorAction SilentlyContinue
        if ($proc) {
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            Write-Output "Stopped demo API (PID $($proc.Id))"
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

$Compose = Join-Path $Root "docker-compose.yml"
if (Test-Path $Compose) {
    docker compose -p nexusdemo -f $Compose stop
}
