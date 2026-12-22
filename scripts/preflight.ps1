param(
    [string[]]$ProtectedPaths = @("D:\nex_graph_rag", "D:\NexusRAG")
)

$ErrorActionPreference = "Stop"
$NewDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$fail = 0

try {
    docker info *> $null
    if ($LASTEXITCODE -eq 0) { Write-Output "OK  docker reachable" }
    else { Write-Output "WARN docker not reachable (embedded Qdrant mode only)" }
} catch {
    Write-Output "WARN docker not reachable (embedded Qdrant mode only)"
}

foreach ($p in $ProtectedPaths) {
    if (-not $p) { continue }
    if (Test-Path $p) {
        $rp = (Resolve-Path $p).Path.TrimEnd('\') + '\'
        if (($NewDir + '\').StartsWith($rp, [System.StringComparison]::OrdinalIgnoreCase)) {
            Write-Output "FAIL NEW_DIR is inside protected path $p"
            $fail = 1
        }
    }
}

$parentDir = Split-Path $NewDir -Parent
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$gitTop = git -C $parentDir rev-parse --show-toplevel 2>$null
$gitExit = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($gitExit -eq 0 -and $gitTop) {
    $gitTopNorm = (Resolve-Path $gitTop).Path
    if ($gitTopNorm -ne $NewDir) {
        Write-Output "FAIL NEW_DIR is inside parent git repo $gitTopNorm"
        $fail = 1
    }
}

$ports = @(
    $(if ($env:DEMO_QDRANT_HTTP_PORT) { [int]$env:DEMO_QDRANT_HTTP_PORT } else { 16333 }),
    $(if ($env:DEMO_QDRANT_GRPC_PORT) { [int]$env:DEMO_QDRANT_GRPC_PORT } else { 16334 }),
    $(if ($env:API_PORT) { [int]$env:API_PORT } else { 18000 })
)

$listening = Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty LocalPort
foreach ($port in $ports) {
    if ($listening -contains $port) {
        Write-Output "FAIL port $port already in use"
        $fail = 1
    } else {
        Write-Output "OK  port $port free"
    }
}

exit $fail
