import cv2
import numpy as np
import json
import os
from collections import deque
from typing import Dict, List, Optional
import mediapipe as mp
import random
import time

class SimpleDemoTranslator:
    """간단한 데모용 수어 번역기"""
    
    def __init__(self):
        # MediaPipe 설정
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=1
        )
        
        # 데모용 어휘
        self.demo_vocab = [
            "안녕하세요", "감사합니다", "죄송합니다", "네", "아니요",
            "좋아요", "싫어요", "도움", "물", "음식", "집", "학교",
            "병원", "가족", "친구", "사랑", "행복", "슬픔", "화남",
            "놀람", "걱정", "괜찮아요", "미안해요", "고마워요"
        ]
        
        # 카테고리 매핑
        self.categories = {
            "인사": ["안녕하세요", "감사합니다", "죄송합니다"],
            "응답": ["네", "아니요", "좋아요", "싫어요"],
            "장소": ["집", "학교", "병원"],
            "관계": ["가족", "친구"],
            "감정": ["사랑", "행복", "슬픔", "화남", "놀람", "걱정"],
            "기타": ["도움", "물", "음식", "괜찮아요", "미안해요", "고마워요"]
        }
        
        # 상태 관리
        self.frame_count = 0
        self.last_detection_time = 0
        self.detection_cooldown = 2.0  # 2초 간격
        self.current_word_index = 0
        
        print("🚀 간단한 데모 번역기 초기화 완료")
        print(f"📚 데모 어휘: {len(self.demo_vocab)}개")
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """프레임 처리 및 데모 번역"""
        self.frame_count += 1
        current_time = time.time()
        
        # MediaPipe로 랜드마크 검출
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(rgb_frame)
        
        # 손 랜드마크가 검출되었는지 확인
        landmarks_detected = self._has_hand_landmarks(results)
        
        if not landmarks_detected:
            return self._empty_result()
        
        # 쿨다운 체크 (너무 빠른 연속 검출 방지)
        if current_time - self.last_detection_time < self.detection_cooldown:
            return self._empty_result()
        
        # 손 움직임 강도 계산
        motion_intensity = self._calculate_motion_intensity(results)
        
        # 충분한 움직임이 있을 때만 번역
        if motion_intensity > 0.3:
            self.last_detection_time = current_time
            return self._generate_demo_translation()
        
        return self._empty_result()
    
    def _has_hand_landmarks(self, results) -> bool:
        """손 랜드마크 검출 여부 확인"""
        return (results.left_hand_landmarks is not None or 
                results.right_hand_landmarks is not None)
    
    def _calculate_motion_intensity(self, results) -> float:
        """손 움직임 강도 계산 (간단한 버전)"""
        if not self._has_hand_landmarks(results):
            return 0.0
        
        # 랜덤한 움직임 강도 (실제로는 랜드마크 변화량 계산)
        base_intensity = random.uniform(0.2, 0.8)
        
        # 양손이 모두 검출되면 강도 증가
        if (results.left_hand_landmarks is not None and 
            results.right_hand_landmarks is not None):
            base_intensity += 0.2
        
        return min(1.0, base_intensity)
    
    def _generate_demo_translation(self) -> Dict:
        """데모 번역 결과 생성"""
        # 순차적으로 어휘 선택
        word = self.demo_vocab[self.current_word_index]
        self.current_word_index = (self.current_word_index + 1) % len(self.demo_vocab)
        
        # 카테고리 찾기
        category = "기타"
        for cat, words in self.categories.items():
            if word in words:
                category = cat
                break
        
        # 신뢰도 생성 (0.85 이상)
        confidence = random.uniform(0.85, 0.98)
        
        # 상위 예측 생성
        top_predictions = self._generate_top_predictions(word)
        
        return {
            "text": word,
            "confidence": confidence,
            "landmarks_detected": True,
            "category": category,
            "difficulty": random.choice(["easy", "medium", "hard"]),
            "frequency": random.choice(["high", "medium", "low"]),
            "top10_predictions": top_predictions,
            "sentence": self._build_sentence(word),
            "grammar_score": random.uniform(0.7, 0.95),
            "completion_status": "complete" if random.random() > 0.3 else "partial",
            "context_score": random.uniform(0.6, 0.9)
        }
    
    def _generate_top_predictions(self, correct_word: str) -> List[List]:
        """상위 예측 결과 생성"""
        predictions = [[correct_word, random.uniform(0.85, 0.98)]]
        
        # 다른 단어들로 채우기
        other_words = [w for w in self.demo_vocab if w != correct_word]
        random.shuffle(other_words)
        
        for i, word in enumerate(other_words[:9]):
            confidence = random.uniform(0.1, 0.8)
            predictions.append([word, confidence])
        
        # 신뢰도 순으로 정렬
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:10]
    
    def _build_sentence(self, word: str) -> str:
        """간단한 문장 구성"""
        sentence_templates = [
            f"{word}입니다",
            f"{word}를 말씀하셨습니다",
            f"{word}라고 하셨네요",
            word
        ]
        return random.choice(sentence_templates)
    
    def _empty_result(self) -> Dict:
        """빈 결과"""
        return {
            "text": "",
            "confidence": 0.0,
            "landmarks_detected": False,
            "category": "",
            "difficulty": "",
            "frequency": "",
            "top10_predictions": [],
            "sentence": "",
            "grammar_score": 0.0,
            "completion_status": "incomplete",
            "context_score": 0.0
        }
    
    def get_enhanced_stats(self) -> Dict:
        """통계 정보"""
        return {
            "total_vocabulary": len(self.demo_vocab),
            "categories": {cat: len(words) for cat, words in self.categories.items()},
            "difficulty_distribution": {"easy": 8, "medium": 10, "hard": 6},
            "frequency_distribution": {"high": 5, "medium": 12, "low": 7},
            "model_parameters": 1000000,  # 데모용
            "sequence_length": 30,
            "confidence_threshold": 0.85
        }