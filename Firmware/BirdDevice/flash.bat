@echo off
rem Program the board over the nRF52-DK's J-Link (board wired as in README.md).
rem   flash normal   the real device: board mic, ADC, SD   (build\app.hex, from make)
rem   flash test     stored phoebe clip                   (build_test\app.hex, from make TEST=1)
rem   flash live     laptop audio with live_mic.py         (build_live\app.hex, from make LIVE=1)
setlocal
set JLINK=C:\Program Files\SEGGER\JLink_V1012\JLink.exe
if /i "%~1"=="normal" set B=build
if /i "%~1"=="test" set B=build_test
if /i "%~1"=="live" set B=build_live
if not defined B (
    echo Usage: flash normal ^| test ^| live
    exit /b 1
)
set HEX=%~dp0%B%\app.hex
if not exist "%HEX%" (
    echo %HEX% not found: build it first ^(make, make TEST=1 or make LIVE=1 in WSL^)
    exit /b 1
)
set CMD=%TEMP%\birddevice_flash.jlink
> "%CMD%" echo connect
>> "%CMD%" echo erase
>> "%CMD%" echo loadfile "%HEX%"
>> "%CMD%" echo r
>> "%CMD%" echo g
>> "%CMD%" echo exit
"%JLINK%" -device nRF52805_xxAA -if SWD -speed 1000 -autoconnect 1 -NoGui 1 -CommandFile "%CMD%" > "%TEMP%\birddevice_flash.log"
findstr /c:"Erasing done" "%TEMP%\birddevice_flash.log" >nul && findstr /c:"O.K." "%TEMP%\birddevice_flash.log" >nul
if errorlevel 1 (
    echo Flash FAILED. J-Link output:
    type "%TEMP%\birddevice_flash.log"
    exit /b 1
)
echo Flashed %B%\app.hex. The chip is running it.
