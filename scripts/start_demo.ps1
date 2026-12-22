$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

# Load .env into process environment
$envFile = Join-Path $Root ".env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#")) { return }
        $idx = $line.IndexOf("=")
        if ($idx -gt 0) {
            $k = $line.Substring(0, $idx).Trim()
            $v = $line.Substring($idx + 1).Split("#", 2)[0].Trim()
            [Environment]::SetEnvironmentVariable($k, $v, "Process")
        }
    }
}

$ApiHost = if ($env:API_HOST) { $env:API_HOST } else { "127.0.0.1" }
$ApiPort = if ($env:API_PORT) { $env:API_PORT } else { "18000" }
$QdrantMode = if ($env:QDRANT_MODE) { $env:QDRANT_MODE } else { "server" }
$QdrantPort = if ($env:DEMO_QDRANT_HTTP_PORT) { $env:DEMO_QDRANT_HTTP_PORT } else { "16333" }

$alreadyRunning = (docker ps --filter "name=^nexusdemo-qdrant$" --filter "status=running" --format "{{.Names}}" 2>$null) -contains "nexusdemo-qdrant"
if (-not $alreadyRunning) {
    powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "preflight.ps1")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    $listening = Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty LocalPort
    if ($listening -contains [int]$ApiPort) {
        Write-Error "FAIL port $ApiPort already in use"
        exit 1
    }
}

if ($QdrantMode -eq "server") {
    docker compose -p nexusdemo -f (Join-Path $Root "docker-compose.yml") up -d
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $ok = $false
    for ($i = 0; $i -lt 30; $i++) {
        try {
            $r = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$QdrantPort/healthz" -TimeoutSec 2
            if ($r.StatusCode -eq 200) { $ok = $true; break }
        } catch { Start-Sleep -Milliseconds 500 }
    }
    if (-not $ok) {
        Write-Error "Qdrant did not become healthy on port $QdrantPort"
        exit 1
    }
    Write-Output "Qdrant healthy on http://127.0.0.1:$QdrantPort"
}

$RunDir = Join-Path $Root ".run"
New-Item -ItemType Directory -Force $RunDir | Out-Null
$PidFile = Join-Path $RunDir "api.pid"
$OutLog = Join-Path $RunDir "api.out.log"
$ErrLog = Join-Path $RunDir "api.err.log"

$env:PYTHONPATH = Join-Path $Root "src"
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$proc = Start-Process -FilePath $Py `
    -ArgumentList @("-m", "uvicorn", "demo.api:app", "--host", $ApiHost, "--port", $ApiPort) `
    -WorkingDirectory $Root `
    -RedirectStandardOutput $OutLog `
    -RedirectStandardError $ErrLog `
    -PassThru -WindowStyle Hidden

$proc.Id | Out-File -Encoding ascii $PidFile

# Wait for API /api/health
$apiOk = $false
for ($i = 0; $i -lt 40; $i++) {
    try {
        $r = Invoke-WebRequest -UseBasicParsing -Uri "http://${ApiHost}:${ApiPort}/api/health" -TimeoutSec 2
        if ($r.StatusCode -eq 200) { $apiOk = $true; break }
    } catch { Start-Sleep -Milliseconds 500 }
}
if (-not $apiOk) {
    Write-Warning "API started (PID $($proc.Id)) but /api/health did not respond within 20s. Check $ErrLog"
    exit 1
}
Write-Output "NexusRAG Demo API running (PID $($proc.Id)) at http://${ApiHost}:${ApiPort}"
