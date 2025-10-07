#!/bin/bash

# GitLab 업로드 스크립트
set -e

GITLAB_URL="https://gitlab.com/hushush2/sign-translation-text-korean.git"

echo "🚀 GitLab에 프로젝트 업로드 시작..."

# Git 초기화 (이미 있으면 무시)
if [ ! -d ".git" ]; then
    echo "📁 Git 저장소 초기화..."
    git init
fi

# GitLab 원격 저장소 추가
echo "🔗 GitLab 원격 저장소 설정..."
git remote remove origin 2>/dev/null || true
git remote add origin $GITLAB_URL

# 모든 파일 추가
echo "📦 파일 추가 중..."
git add .

# 커밋
echo "💾 커밋 생성..."
git commit -m "한국 수어 번역 시스템 최초 푸시

- AI허브 기반 실시간 수어 번역 시스템
- Vue3 + Tailwind CSS 모바일 최적화 UI
- MediaPipe + Transformer 모델
- Docker 컨테이너 지원
- PWA 기능 포함"

# 메인 브랜치로 설정
git branch -M main

# GitLab에 푸시
echo "🚀 GitLab에 푸시 중..."
git push -u origin main

echo "✅ GitLab 업로드 완료!"
echo "🌐 저장소 주소: $GITLAB_URL"