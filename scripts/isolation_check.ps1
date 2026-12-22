param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("snapshot", "verify")]
    [string]$Action
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$IsoDir = Join-Path $Root ".isolation"
$Snap = Join-Path $IsoDir "protected_snapshot.txt"
New-Item -ItemType Directory -Force $IsoDir | Out-Null

function Get-ProtectedSnapshot {
    $lines = @()
    $lines += "--containers (id|name|status|startedAt)--"
    $containers = docker ps -a --format '{{.ID}}|{{.Names}}' | Where-Object { $_ -and ($_ -notmatch '\|nexusdemo') } | Sort-Object
    foreach ($c in $containers) {
        $parts = $c -split '\|', 2
        $info = docker inspect -f '{{.State.Status}}|{{.State.StartedAt}}' $parts[0]
        $lines += "$($parts[0])|$($parts[1])|$info"
    }
    $lines += "--networks--"
    $nets = docker network ls --format '{{.Name}}' | Where-Object { $_ -and ($_ -notmatch '^nexusdemo') } | Sort-Object
    foreach ($n in $nets) { $lines += $n }
    $lines += "--volumes--"
    $vols = docker volume ls --format '{{.Name}}' | Where-Object { $_ -and ($_ -notmatch '^nexusdemo') } | Sort-Object
    foreach ($v in $vols) { $lines += $v }
    return $lines
}

if ($Action -eq "snapshot") {
    $data = Get-ProtectedSnapshot
    $data | Out-File -Encoding utf8 $Snap
    Write-Output "Saved protected snapshot -> $Snap"
    $data | ForEach-Object { Write-Output $_ }
} elseif ($Action -eq "verify") {
    if (-not (Test-Path $Snap)) {
        Write-Error "Snapshot file not found at $Snap. Run snapshot first."
        exit 2
    }
    $expected = Get-Content -Encoding utf8 $Snap
    $actual = Get-ProtectedSnapshot
    $diff = Compare-Object -ReferenceObject $expected -DifferenceObject $actual
    if ($diff) {
        Write-Output "ISOLATION VIOLATION: stop work and tell the user."
        $diff | Format-Table -AutoSize
        exit 1
    } else {
        Write-Output "ISOLATION OK: no protected container, network or volume changed."
    }
}
