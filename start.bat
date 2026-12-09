@echo off
chcp 65001 >nul
title VC Tlumacz
cd /d "%~dp0pomocnik"
rem Dozwolone jezyki (wiecej = wieksze ryzyko pomylek przy krotkich zdaniach). Pusto = wszystkie.
set JEZYKI=de,en,pl
".venv\Scripts\python.exe" tlumacz.py --jezyki %JEZYKI% %*
pause
