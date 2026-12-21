param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$IngestArgs
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$env:PYTHONPATH = Join-Path $Root "src"
$Py = Join-Path $Root ".venv\Scripts\python.exe"
& $Py -m demo.ingest @IngestArgs
exit $LASTEXITCODE
