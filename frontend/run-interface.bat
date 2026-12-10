@echo off
rem The interface's dev server. Always runs from this file's own folder
rem (frontend\), whatever the caller's current directory was -- see
rem backend\run-engine.bat for why start-local.bat calls this by its full
rem path rather than chaining "cd into frontend && npm run dev" in one
rem quoted string.
cd /d "%~dp0"
set VITE_API_PORT=%SYNTRA_PORT%
npm run dev
