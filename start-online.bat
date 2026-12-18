@echo off
rem Starts Syntra and opens it through a free Cloudflare link (no account,
rem no domain needed): cloudflared prints a public https://....trycloudflare.com
rem URL that reaches this computer directly, for as long as this window and
rem the engine/interface windows stay open and this computer is on. Closing
rem any of them stops that URL from working; re-running this file gets a new
rem one (a quick tunnel's address changes every time).
cd /d "%~dp0"
set SYNTRA_PORT=8011
rem Stop any Syntra still running from before, same as start-local.bat, so the
rem ports are free and the engine/interface we start here are this run's own.
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8010,8011,5291 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }; Get-CimInstance Win32_Process | Where-Object { ($_.Name -like 'python*' -and $_.CommandLine -like '*uvicorn*app.main:app*') -or ($_.Name -like 'node*' -and $_.CommandLine -like '*Syntra-AI*vite*') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
for %%P in (8010 8011 5291) do for /f "tokens=5" %%I in ('netstat -ano ^| findstr /r /c:":%%P .*LISTENING"') do taskkill /F /T /PID %%I >nul 2>&1
timeout /t 2 /nobreak >nul
rem Full path + call, not "cd into the folder, then the bare filename" --
rem see the comment above the same two lines in start-local.bat for why.
start "Syntra engine" cmd /k call "%~dp0backend\run-engine.bat"
start "Syntra interface" cmd /k call "%~dp0frontend\run-interface.bat"
where cloudflared >nul 2>nul
if errorlevel 1 (
  echo cloudflared is not installed. Run:  winget install --id Cloudflare.cloudflared
  echo then open a new window and run this file again.
  pause
  exit /b 1
)
timeout /t 8 /nobreak >nul
start "Syntra link" cmd /k "cloudflared tunnel --url http://localhost:5291"
