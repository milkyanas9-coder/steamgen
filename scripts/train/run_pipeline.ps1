$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$log = Join-Path $root 'artifacts\logs\pipeline.log'
"start $(Get-Date)" | Out-File $log

& "$root\.venv\Scripts\python.exe" "$root\scripts\train\extract_embeddings.py" --manifest "$root\data\processed\manifest.parquet" --out "$root\artifacts\embeddings\clip_vitb32" --batch-size 256 --workers 8 *>> $log 2>&1
"embed exit $LASTEXITCODE" | Out-File $log -Append
if ($LASTEXITCODE -ne 0) {
    "pipeline failed at embeddings: $LASTEXITCODE" | Out-File "$root\artifacts\logs\pipeline_status.txt"
    exit $LASTEXITCODE
}

& "$root\.venv\Scripts\python.exe" "$root\scripts\train\train_probe.py" --emb "$root\artifacts\embeddings\clip_vitb32" --out "$root\artifacts\models" *>> $log 2>&1
"train exit $LASTEXITCODE" | Out-File $log -Append
"pipeline exit: $LASTEXITCODE" | Out-File "$root\artifacts\logs\pipeline_status.txt"
exit $LASTEXITCODE
