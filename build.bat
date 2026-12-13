@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "DIST=%~dp0build\dist\chimera-linux-x64"
if not exist "%DIST%\chimera_train" set "DIST=%~dp0dist\chimera-linux-x64"
if not exist "%DIST%\chimera_train" (
  echo ERROR: chimera-linux-x64 not found.
  pause & exit /b 1
)
set "TAR=%~dp0build\chimera-linux-x64.tar.gz"

echo [1/5] backing up
if exist "%TAR%" copy /y "%TAR%" "%TAR%.bak" >nul

echo [2/5] updating start.sh
set "SH=%DIST%\start.sh"
if not exist "%SH%" (
  echo ERROR: start.sh missing - run the old build.bat once to create it.
  pause & exit /b 1
)
powershell -NoProfile -Command "$p='%SH%'; $t=[IO.File]::ReadAllText($p); [IO.File]::WriteAllText($p, $t.Replace(([char]13).ToString(),''))"
for /f "delims=" %%R in ('powershell -NoProfile -Command "if([IO.File]::ReadAllText('%SH%').Contains([char]13)){'CRLF-STILL-PRESENT'}else{'LF-OK'}"') do set "LF=%%R"
echo       line endings: %LF%
if not "%LF%"=="LF-OK" (
  echo ERROR: could not strip CRLF.
  pause & exit /b 1
)

echo [3/5] fixing exec bits
set "BASH="
for /f "delims=" %%B in ('where bash 2^>nul') do set "BASH=%%B"
if not defined BASH if exist "C:\Program Files\Git\bin\bash.exe" set "BASH=C:\Program Files\Git\bin\bash.exe"
set "B2=%DIST:\=/%"
if defined BASH (
  "%BASH%" -c "cd '%B2%' && chmod 755 chimera_train chimera_tests chimera_generate chimera_bpe chimera_cpu_bench start.sh run-train.sh && ls -l"
) else (
  echo       bash not found - chmod on the server after extraction
)

echo [4/5] creating tarball
cd /d "%~dp0build"
if defined BASH (
  "%BASH%" -c "cd '%~dp0build' 2>/dev/null; cd '$(dirname .)' 2>/dev/null; true"
  "%BASH%" -c "cd '%B2%/../..' && tar -czf chimera-linux-x64.tar.gz -C dist --exclude=chimera-linux-x64/run.ckpt --exclude=chimera-linux-x64/run.tok --exclude=chimera-linux-x64/stories.txt chimera-linux-x64"
) else (
  tar -czf "%TAR%" --exclude=chimera-linux-x64/run.ckpt --exclude=chimera-linux-x64/run.tok --exclude=chimera-linux-x64/stories.txt -C "%DIST%\.." chimera-linux-x64
)
if errorlevel 1 (
  echo ERROR: tar failed.
  pause & exit /b 1
)

echo [5/5] verifying
tar -tvf "%TAR%"
for /f "delims=" %%S in ('powershell -NoProfile -Command "(Get-Item '%TAR%').Length"') do set "SZ=%%S"
for /f "delims=" %%H in ('powershell -NoProfile -Command "(Get-FileHash -Algorithm SHA256 '%TAR%').Hash"') do set "SHA=%%H"
echo.
echo  bundle : %TAR%
echo  bytes  : %SZ%
echo  sha256 : %SHA%
echo.
echo On the server:
echo   tar -xzf chimera-linux-x64.tar.gz
echo   cd chimera-linux-x64 ^&^& chmod 755 chimera_* start.sh run-train.sh
echo   ./start.sh
pause