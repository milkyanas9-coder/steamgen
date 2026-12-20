@echo off
setlocal
set "HERE=%~dp0"
for %%I in ("%HERE%..") do set "ROOT=%%~fI"
set "PY=%ROOT%\.venv\Scripts\python.exe"
set "ENTRY=%ROOT%\scripts\live\riot_login.py"

if exist "%PY%" goto run_venv
where py >nul 2>nul
if not errorlevel 1 goto run_py
where python >nul 2>nul
if not errorlevel 1 goto run_python

echo Python was not found. Keep this folder inside the steamgen repo with its .venv present.
set "CODE=1"
goto done

:run_venv
"%PY%" "%ENTRY%" %*
set "CODE=%ERRORLEVEL%"
goto done

:run_py
py -3 "%ENTRY%" %*
set "CODE=%ERRORLEVEL%"
goto done

:run_python
python "%ENTRY%" %*
set "CODE=%ERRORLEVEL%"

:done
exit /b %CODE%
