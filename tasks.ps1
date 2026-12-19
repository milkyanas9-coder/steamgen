# steamgen developer tasks
#
#   .\tasks.ps1 test
#   .\tasks.ps1 test-fast
#   .\tasks.ps1 compile
#   .\tasks.ps1 targets
#   .\tasks.ps1 steam-join
#   .\tasks.ps1 point -Board <png> -Prompt "Select the item that uses electricity to work"
#   .\tasks.ps1 demo
#   .\tasks.ps1 train

param(
    [Parameter(Position = 0)]
    [string]$Task = "help",
    [string]$Board,
    [string]$Prompt,
    [string]$DebugOut,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSCommandPath
$Py = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $Py)) {
    Write-Error "venv Python not found at $Py. Create .venv first."
}

Push-Location $Root
try {
    switch ($Task) {
        "test" {
            & $Py -m pytest -q @Rest
        }
        "test-fast" {
            & $Py -m pytest -q tests\test_prompts.py tests\test_manifest.py tests\test_dispatch.py @Rest
        }
        "compile" {
            & $Py -m compileall -q src scripts tests
            Write-Host "compile ok"
        }
        "targets" {
            & $Py -m steamgen targets @Rest
        }
        "steam-join" {
            & $Py scripts\live\steam_join.py @Rest
        }
        "point" {
            if (-not $Board -or -not $Prompt) {
                Write-Error "usage: tasks.ps1 point -Board <png> -Prompt <prompt> [-DebugOut <out.png>]"
            }
            $pyArgs = @("-m", "steamgen", "point", "--board", $Board, "--prompt", $Prompt)
            if ($DebugOut) { $pyArgs += @("--debug", $DebugOut) }
            & $Py @pyArgs
        }
        "demo" {
            & $Py -m steamgen demo
        }
        "train" {
            & (Join-Path $Root "scripts\train\run_pipeline.ps1")
        }
        "clean" {
            Get-ChildItem $Root -Recurse -Directory -Filter __pycache__ -ErrorAction SilentlyContinue |
                Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
            Remove-Item (Join-Path $Root ".pytest_cache") -Recurse -Force -ErrorAction SilentlyContinue
            Write-Host "cleaned caches"
        }
        default {
            Write-Host "Tasks: test, test-fast, compile, targets, steam-join, point, demo, train, clean"
        }
    }
}
finally {
    Pop-Location
}
