#!/bin/bash

# 한국 수어 번역 프로젝트 환경 설정 스크립트

echo "🚀 한국 수어 번역 프로젝트 환경 설정 시작..."

# Python 버전 확인
python_version=$(python3 --version 2>&1 | grep -o '[0-9]\+\.[0-9]\+')
echo "📍 Python 버전: $python_version"

# 버전 비교 (3.8 이상 확인)
major=$(echo $python_version | cut -d. -f1)
minor=$(echo $python_version | cut -d. -f2)

if [ "$major" -lt 3 ] || ([ "$major" -eq 3 ] && [ "$minor" -lt 8 ]); then
    echo "❌ Python 3.8 이상이 필요합니다. 현재 버전: $python_version"
    exit 1
fi

# 가상환경 생성
echo "🔧 가상환경 생성 중..."
python3 -m venv sign_translation_env

# 가상환경 활성화
echo "✅ 가상환경 활성화..."
source sign_translation_env/bin/activate

# pip 업그레이드
echo "📦 pip 업그레이드..."
pip install --upgrade pip

# 의존성 설치
echo "📚 의존성 패키지 설치 중..."
pip install -r requirements.txt

echo "🎉 환경 설정 완료!"
echo ""
echo "사용법:"
echo "1. 가상환경 활성화: source sign_translation_env/bin/activate"
echo "2. 서버 실행: python main.py"
echo "3. 브라우저 접속: http://localhost:8000"
echo "4. 가상환경 비활성화: deactivate"