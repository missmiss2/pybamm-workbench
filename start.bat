@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYBAMM_DISABLE_TELEMETRY=true"
set "PYTHONUTF8=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "LOCK=requirements-win-py312.lock"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto failure
)
if not exist "%LOCK%" goto failure
fc /b "%LOCK%" ".venv\installed.lock" >nul 2>&1
if errorlevel 1 goto install
"%PY%" -c "import streamlit, pybamm, bpx, pypdf, requests, altair, pandas, numpy" >nul 2>&1
if not errorlevel 1 goto launch
:install
"%PY%" -m pip install --only-binary=:all: --require-hashes -r "%LOCK%"
if errorlevel 1 goto failure
"%PY%" -m pip check
if errorlevel 1 goto failure
copy /y "%LOCK%" ".venv\installed.lock" >nul
if errorlevel 1 goto failure
:launch
set "HEADLESS=false"
if defined PYBAMM_WORKBENCH_HEADLESS set "HEADLESS=true"
"%PY%" workbench_start.py --server.address 127.0.0.1 --server.headless=%HEADLESS%
if errorlevel 1 goto failure
popd
exit /b 0
:failure
echo Could not start PyBaMM Workbench. Check 64-bit Python 3.12 and the error above.
pause
popd
exit /b 1
