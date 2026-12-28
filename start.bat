@echo off
chcp 65001 >nul
title Face Entry Camera
cd /d %~dp0
echo Face Entry Camera chalu hocche...
echo Prothombar hole library download hote ektu somoy lagbe.
py -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Python pawa jayni. Age https://www.python.org theke Python install korun
  echo install-er somoy "Add python.exe to PATH" tick dite vulben na.
  pause
  exit /b
)
echo.
echo Browser-e khulbe: http://localhost:5000  (admin / admin123)
echo Bondho korte ei window bondho korun.
py app.py
pause
