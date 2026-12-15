@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Muzik Turu Siniflandirma
set "CHECK=import torch, gradio, librosa, sklearn, pandas, matplotlib, soundfile"

rem 1) Bu klasorde daha once kurulmus ortam varsa onu kullan
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe" & goto calistir

rem 2) Kutuphaneleri zaten kurulu bir Python var mi?
set "PY="
for %%P in ("python" "py -3.13" "py -3.12" "py -3.11" "py -3") do (
  if not defined PY (
    %%~P -c "%CHECK%" >nul 2>nul && set "PY=%%~P"
  )
)
if defined PY (
  echo Mevcut Python kullaniliyor: %PY%
  goto calistir
)

rem 3) Yoksa bu klasore sanal ortam kur (internet gerekir, ilk seferde 5-10 dk)
set "BASE="
for %%P in ("py -3.13" "py -3.12" "py -3.11" "python" "py -3") do (
  if not defined BASE (
    %%~P -c "import sys; assert sys.maxsize > 2**32 and (3,10) <= sys.version_info[:2]" >nul 2>nul && set "BASE=%%~P"
  )
)
if not defined BASE (
  echo.
  echo  Uygun Python bulunamadi ^(64 bit, 3.10 veya ustu^).
  echo  https://www.python.org/downloads/ adresinden Python kurun
  echo  ^(kurulumda "Add python.exe to PATH" kutusunu isaretleyin^), sonra tekrar calistirin.
  echo.
  pause
  exit /b 1
)
echo.
echo  Ilk calistirma: kutuphaneler kuruluyor (internet gerekir, 5-10 dk surebilir)...
echo.
%BASE% -m venv .venv || goto hata
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto hata
set "PY=.venv\Scripts\python.exe"

:calistir
echo.
echo  Arayuz aciliyor... Tarayici kendiliginden acilmazsa: http://127.0.0.1:7860
echo  Kapatmak icin bu pencereyi kapatin.
echo.
%PY% app.py %*
pause
exit /b

:hata
echo.
echo  Kurulum basarisiz oldu. Internet baglantisini kontrol edip tekrar deneyin.
if exist ".venv" rmdir /s /q ".venv"
pause
exit /b 1
