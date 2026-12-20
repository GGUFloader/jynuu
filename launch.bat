@echo off
rem Jynuu: one double-click from a checkout to the running app.
rem
rem   launch.bat                the Jynuu desktop window
rem   launch.bat browser        the UI in the default browser instead
rem   launch.bat mock           canned answers, no model or llama-server needed
rem   launch.bat cpu            CPU and RAM only: no GPU, no VRAM
rem   launch.bat port 8742      browser port (the desktop window picks its own)
rem   launch.bat noopen         with browser, start without opening a page
rem
rem `cpu` is a mode, not just a download choice: it fetches a CPU-only
rem llama-server into .\bin-cpu (the GPU build in .\bin is left alone) and
rem starts the app with JYNUU_CPU_ONLY=1, so no layer, KV cache or host
rem operation reaches a device. Combine it freely: launch.bat cpu browser.
rem
rem The first run fills the gaps: the wasm target, trunk and a stock
rem llama-server. The model is not the launcher's business: the app starts
rem without one and the model menu downloads it (or picks an existing folder).
rem The launcher only builds and starts the app. The app itself is still
rem scripts\dev.ps1; this file adds the checks a double-click needs.

setlocal EnableExtensions
cd /d "%~dp0"
title Jynuu

if not defined JYNUU_PORT set "JYNUU_PORT=8731"
set "MOCK="
set "BROWSER="
set "CPU="
set "NOOPEN="

:parse
if "%~1"=="" goto parsed
set "ARG=%~1"
if "%ARG:~0,2%"=="--" set "ARG=%ARG:~2%"
if /i "%ARG%"=="mock" set "MOCK=1"
if /i "%ARG%"=="browser" set "BROWSER=1"
if /i "%ARG%"=="web" set "BROWSER=1"
if /i "%ARG%"=="desktop" set "BROWSER="
if /i "%ARG%"=="cpu" set "CPU=1"
if /i "%ARG%"=="noopen" set "NOOPEN=1"
if /i "%ARG%"=="port" (
    if not "%~2"=="" set "JYNUU_PORT=%~2"
    shift
)
shift
goto parse
:parsed

rem An already-running app needs no build. The desktop window has no fixed
rem port to probe, so match its process instead of its page.
if defined BROWSER goto browser_running
call :desktop_running
if not errorlevel 1 (
    echo Jynuu is already open. Close its window before starting another copy.
    exit /b 0
)
goto prerequisites

:browser_running
call :app_running
if not errorlevel 1 (
    echo Jynuu is already running on port %JYNUU_PORT%.
    if not defined NOOPEN start "" "http://127.0.0.1:%JYNUU_PORT%"
    exit /b 0
)

:prerequisites

where cargo >nul 2>nul
if errorlevel 1 (
    echo Rust is not installed. Get it from https://rustup.rs and run this file again.
    pause
    exit /b 1
)

where rustup >nul 2>nul
if errorlevel 1 (
    echo rustup was not found. Install Rust from https://rustup.rs and run this file again.
    pause
    exit /b 1
)

rustup target list --installed 2>nul | findstr /i /c:"wasm32-unknown-unknown" >nul
if errorlevel 1 (
    echo Adding the wasm32 build target...
    rustup target add wasm32-unknown-unknown
    if errorlevel 1 goto failed
)

where trunk >nul 2>nul
if errorlevel 1 (
    echo trunk is not installed. Installing it now; this takes a few minutes.
    cargo install trunk --locked
    if errorlevel 1 goto failed
)

if defined MOCK goto runtime_ready
rem In cpu mode scripts\cpu-only.ps1 owns the runtime: it fetches a CPU-only
rem build into .\bin-cpu and points JYNUU_LLAMA_SERVER at it.
if defined CPU goto runtime_ready
call :ensure_runtime
if errorlevel 1 goto failed
:runtime_ready

set "MOCK_ARGS="
if defined MOCK set "MOCK_ARGS=-Mock"

rem The CPU-only path is a different script, not a flag on dev.ps1: it also has
rem to choose the runtime and set the mode before the backend starts.
if defined CPU (
    set "LAUNCHER=scripts\cpu-only.ps1"
) else (
    set "LAUNCHER=scripts\dev.ps1"
)

if defined BROWSER goto run_browser

:run_desktop
echo.
if defined CPU (
    echo Starting the Jynuu desktop window on CPU and RAM only.
) else (
    echo Starting the Jynuu desktop window...
)
echo The first build can take a few minutes. Leave this window open; closing the app window stops it.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%LAUNCHER%" -Desktop %MOCK_ARGS%
if errorlevel 1 (
    echo.
    echo Jynuu could not start.
    pause
    exit /b 1
)
exit /b 0

:run_browser
echo.
if defined CPU (
    echo Starting Jynuu on http://127.0.0.1:%JYNUU_PORT% using CPU and RAM only.
) else (
    echo Starting Jynuu on http://127.0.0.1:%JYNUU_PORT%
)
echo The first build can take a few minutes. Leave this window open; Ctrl+C stops the app.
echo.
if not defined NOOPEN start "" /b powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "scripts\open-ui.ps1" -Port %JYNUU_PORT%
powershell -NoProfile -ExecutionPolicy Bypass -File "%LAUNCHER%" -Port %JYNUU_PORT% %MOCK_ARGS%
goto stopped

:stopped
echo.
echo Jynuu stopped.
pause
exit /b 0

rem --- helpers -------------------------------------------------------------

:desktop_running
powershell -NoProfile -ExecutionPolicy Bypass -Command "if (Get-Process jynuu-desktop -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
exit /b %errorlevel%

:app_running
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $h = Invoke-RestMethod -Uri 'http://127.0.0.1:%JYNUU_PORT%/api/health' -TimeoutSec 2 -ErrorAction Stop; if ($h.ok) { exit 0 } } catch {} exit 1"
exit /b %errorlevel%

:ensure_runtime
if defined JYNUU_LLAMA_SERVER if exist "%JYNUU_LLAMA_SERVER%" exit /b 0
if exist "bin\llama-server.exe" exit /b 0
where llama-server >nul 2>nul
if not errorlevel 1 exit /b 0
echo.
echo llama-server was not found. Fetching a stock build into .\bin ...
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\fetch-llama-server.ps1"
if errorlevel 1 (
    echo.
    echo Could not fetch llama-server. Check the network and try again,
    echo or run this launcher with: launch.bat mock
    exit /b 1
)
exit /b 0

:failed
echo.
echo Jynuu could not start.
pause
exit /b 1
