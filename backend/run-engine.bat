@echo off
rem The engine, started again whenever it exits to load an update (exit code 3, from
rem Restart engine in the interface). Any other exit, or Ctrl+C, stops it.
set SYNTRA_SUPERVISED=1
if "%SYNTRA_PORT%"=="" set SYNTRA_PORT=8011
:run
python -m uvicorn app.main:app --port %SYNTRA_PORT%
if %errorlevel%==3 (
  echo.
  echo Restarting the engine with the updated code...
  goto run
)
