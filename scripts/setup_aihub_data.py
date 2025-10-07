#!/usr/bin/env python3
"""
AI허브 한국수어 번역 데이터셋 설정 스크립트
"""

import os
import json
import sys
from pathlib import Path

def setup_aihub_environment():
    """AI허브 데이터 환경 설정"""
    
    print("🚀 AI허브 한국수어 번역 데이터셋 환경 설정 시작...")
    
    # 데이터 디렉토리 생성
    data_dirs = [
        "data/aihub_korean_sign",
        "data/aihub_korean_sign/videos",
        "data/aihub_korean_sign/annotations",
        "data/aihub_korean_sign/processed",
        "models/pretrained",
        "logs"
    ]
    
    for dir_path in data_dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"📁 디렉토리 생성: {dir_path}")
    
    # AI허브 데이터셋 정보 파일 생성
    dataset_info = {
        "name": "한국수어 번역 데이터",
        "source": "AI허브 (https://aihub.or.kr)",
        "description": "한국수어 영상과 한국어 텍스트 번역 쌍 데이터",
        "total_samples": 1000000,
        "vocabulary_size": 3000,
        "categories": [
            "일상대화", "교육", "의료", "법률", "행정", "문화", "스포츠", 
            "과학기술", "경제", "정치", "사회", "종교", "기타"
        ]
    }
    
    with open("data/aihub_dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)
    
    print("✅ 데이터셋 정보 파일 생성 완료")
    
    # 샘플 데이터 생성
    create_sample_data()
    
    print("\n🎉 AI허브 환경 설정 완료!")

def create_sample_data():
    """테스트용 샘플 데이터 생성"""
    
    sample_vocab = {
        "안녕하세요": {"id": 0, "category": "인사예의", "frequency": "high", "difficulty": "easy"},
        "감사합니다": {"id": 1, "category": "인사예의", "frequency": "high", "difficulty": "easy"},
        "죄송합니다": {"id": 2, "category": "인사예의", "frequency": "medium", "difficulty": "medium"},
        "네": {"id": 3, "category": "응답", "frequency": "high", "difficulty": "easy"},
        "아니오": {"id": 4, "category": "응답", "frequency": "high", "difficulty": "easy"}
    }
    
    with open("data/sample_aihub_vocab.json", "w", encoding="utf-8") as f:
        json.dump(sample_vocab, f, ensure_ascii=False, indent=2)
    
    print("✅ 샘플 데이터 생성 완료")

if __name__ == "__main__":
    setup_aihub_environment()