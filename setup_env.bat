@echo off
chcp 65001 > nul

echo 🚀 한국 수어 번역 프로젝트 환경 설정 시작...

REM Python 버전 확인
for /f "tokens=2" %%i in ('python --version 2^>^&1') do set python_version=%%i
echo 📍 Python 버전: %python_version%

REM 버전 비교 (3.8 이상 확인)
for /f "tokens=1,2 delims=." %%a in ("%python_version%") do (
    set major=%%a
    set minor=%%b
)

if %major% LSS 3 (
    echo ❌ Python 3.8 이상이 필요합니다. 현재 버전: %python_version%
    pause
    exit /b 1
)
if %major% EQU 3 if %minor% LSS 8 (
    echo ❌ Python 3.8 이상이 필요합니다. 현재 버전: %python_version%
    pause
    exit /b 1
)

REM 가상환경 생성
echo 🔧 가상환경 생성 중...
python -m venv sign_translation_env

REM 가상환경 활성화
echo ✅ 가상환경 활성화...
call sign_translation_env\Scripts\activate.bat

REM pip 업그레이드
echo 📦 pip 업그레이드...
python -m pip install --upgrade pip

REM 의존성 설치
echo 📚 의존성 패키지 설치 중...
pip install -r requirements.txt

echo.
echo 🎉 환경 설정 완료!
echo.
echo 사용법:
echo 1. 가상환경 활성화: sign_translation_env\Scripts\activate.bat
echo 2. 서버 실행: python main.py
echo 3. 브라우저 접속: http://localhost:8000
echo 4. 가상환경 비활성화: deactivate

pause