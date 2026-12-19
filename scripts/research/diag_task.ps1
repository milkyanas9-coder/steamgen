$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$log = Join-Path $root 'artifacts\logs\diag.log'
New-Item -ItemType Directory -Force -Path (Join-Path $root 'artifacts\logs') | Out-Null
"diag $(Get-Date)" | Out-File $log
"python exists: $(Test-Path '.venv\Scripts\python.exe')" | Out-File $log -Append
& '.venv\Scripts\python.exe' -c "import sys, torch; print('python', sys.version); print('cuda', torch.cuda.is_available())" *>> $log 2>&1
& '.venv\Scripts\python.exe' -c "import cv2, numpy, open_clip, ultralytics; print('opencv', cv2.__version__); print('numpy', numpy.__version__); print('ultralytics', ultralytics.__version__)" *>> $log 2>&1
Get-Content $log
