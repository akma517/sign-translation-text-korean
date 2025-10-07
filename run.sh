#!/bin/bash

# 프로젝트 실행 스크립트

echo "🎯 한국 수어 번역 서버 시작..."

# 가상환경 활성화 확인
if [[ "$VIRTUAL_ENV" == "" ]]; then
    echo "⚠️  가상환경이 활성화되지 않았습니다."
    echo "다음 명령어로 활성화하세요: source sign_translation_env/bin/activate"
    exit 1
fi

# 필요한 패키지 확인
python -c "import fastapi, cv2, mediapipe, torch" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ 필요한 패키지가 설치되지 않았습니다."
    echo "setup_env.sh를 먼저 실행하세요."
    exit 1
fi

echo "✅ 환경 확인 완료"
echo "🌐 서버 시작 중... (http://localhost:8000)"
echo "🎥 웹캠 권한을 허용해주세요."
echo "⏹️  종료하려면 Ctrl+C를 누르세요."
echo ""

python main.py