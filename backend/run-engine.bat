@echo off
rem The engine, started again whenever it exits to load an update (exit code 3, from
rem Restart engine in the interface). Any other exit, or Ctrl+C, stops it.
rem Always run from this file's own folder (backend\), whatever the caller's
rem current directory was: "python -m uvicorn app.main:app" needs app/ importable
rem from the current directory, and start-local.bat invokes this by full path
rem now rather than cd'ing here first (that cd was inside the same quoted string
rem as "&& run-engine.bat", and nested quotes there made cmd read the command
rem name as the four characters run-engine.bat followed by a stray quote, so
rem Windows reported "'run-engine.bat' is not recognized").
cd /d "%~dp0"
set SYNTRA_SUPERVISED=1
if "%SYNTRA_PORT%"=="" set SYNTRA_PORT=8011
:run
python -m uvicorn app.main:app --port %SYNTRA_PORT%
if %errorlevel%==3 (
  echo.
  echo Restarting the engine with the updated code...
  goto run
)
