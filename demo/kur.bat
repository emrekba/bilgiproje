@echo off
cd /d "%~dp0.."
py -3.13 --version || (echo Python 3.13 bulunamadi. & pause & exit /b 1)
py -3.13 -m venv demo\ortam || (pause & exit /b 1)
demo\ortam\Scripts\python -m pip install -r demo\requirements.txt || (echo KURULUM BASARISIZ & pause & exit /b 1)
demo\ortam\Scripts\python demo\demo.py
pause
