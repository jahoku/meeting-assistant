@echo off
chcp 65001 >nul 2>&1
echo ============================================
echo   Meeting Assistant - Setup
echo ============================================
echo.

REM 현재 스크립트 위치 기준 경로
set "APP_DIR=%~dp0"
set "APP_FILE=%APP_DIR%meeting_assistant.py"

echo Installing packages...
echo.
pip install -r "%APP_DIR%requirements.txt"
echo.

REM key.txt 없으면 예제에서 복사
if not exist "%APP_DIR%key.txt" (
    if exist "%APP_DIR%key.txt.example" (
        copy "%APP_DIR%key.txt.example" "%APP_DIR%key.txt" >nul
        echo key.txt 생성됨 - API 키를 입력해 주세요!
        echo.
    )
)

echo ============================================
echo   Creating desktop shortcut...
echo ============================================
powershell -ExecutionPolicy Bypass -Command "$ws=New-Object -ComObject WScript.Shell; $sc=$ws.CreateShortcut(\"$env:USERPROFILE\Desktop\Meeting Assistant.lnk\"); $pydir=Split-Path (Get-Command python).Source; $sc.TargetPath=Join-Path $pydir 'pythonw.exe'; $sc.Arguments='\"$env:APP_DIR\meeting_assistant.py\"'; $sc.WorkingDirectory='$env:APP_DIR'; $sc.Description='Meeting Translator'; $sc.Save(); Write-Host 'Desktop shortcut created!'"
echo.
echo ============================================
echo   Done!
echo ============================================
echo.
pause
