#!/bin/bash

# 간단한 환경 설정 스크립트 (버전 체크 없이)

echo "🚀 한국 수어 번역 프로젝트 빠른 설정..."

# 가상환경 생성
echo "🔧 가상환경 생성 중..."
python3 -m venv sign_translation_env

# 가상환경 활성화
echo "✅ 가상환경 활성화..."
source sign_translation_env/bin/activate

# pip 업그레이드 및 의존성 설치
echo "📦 패키지 설치 중..."
pip install --upgrade pip
pip install -r requirements.txt

echo "🎉 설정 완료!"
echo "실행: source sign_translation_env/bin/activate && python main.py"