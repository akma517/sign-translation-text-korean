import cv2
import numpy as np
import time
from collections import deque
from typing import Dict, Optional, List
import mediapipe as mp
import pickle
import os

class FastSignTranslator:
    """빠른 수어 번역기 - 즉시 동작"""
    
    def __init__(self):
        # MediaPipe 설정
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # 50개 어휘
        self.vocabulary = [
            "안녕하세요", "감사합니다", "죄송합니다", "실례합니다", "잘가요",
            "네", "아니오", "좋아요", "싫어요", "괜찮아요", "맞아요", "틀려요", "모르겠어요",
            "아버지", "어머니", "형", "누나", "언니", "오빠", "동생", "가족",
            "물", "밥", "빵", "우유", "커피", "차", "과일", "야채", "고기", "생선",
            "집", "학교", "병원", "회사", "은행", "시장", "공원", "도서관",
            "사랑", "행복", "슬픔", "화남", "놀람", "걱정",
            "도와주세요", "기다려주세요", "천천히", "빨리", "조심해요"
        ]
        
        # 간단한 패턴 매칭 규칙
        self.patterns = self._create_simple_patterns()
        
        # 상태 관리
        self.hand_history = deque(maxlen=5)
        self.prediction_history = deque(maxlen=7)
        self.last_prediction_time = 0
        self.cooldown = 1.0
        self.confidence_threshold = 0.75
        
        # 통계
        self.frame_count = 0
        self.successful_predictions = 0
        
        print("✅ 빠른 수어 번역기 초기화 완료")
        print(f"📚 어휘 크기: {len(self.vocabulary)}")
    
    def _create_simple_patterns(self) -> Dict:
        """간단한 패턴 생성"""
        return {
            # 손가락 개수 기반 패턴
            0: ["감사합니다", "죄송합니다"],  # 주먹
            1: ["네", "하나", "천천히"],      # 검지 1개
            2: ["둘", "빨리"],               # 검지+중지
            3: ["셋", "물"],                # 3개
            4: ["넷", "차"],                # 4개
            5: ["안녕하세요", "좋아요", "잘가요"],  # 손바닥
            
            # 특별 패턴
            "thumbs_up": ["좋아요", "맞아요"],
            "thumbs_down": ["싫어요", "틀려요"],
            "wave": ["안녕하세요", "잘가요"],
            "point": ["네", "저기"],
        }
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """빠른 프레임 처리"""
        self.frame_count += 1
        current_time = time.time()
        
        # 쿨다운 체크
        if current_time - self.last_prediction_time < self.cooldown:
            return self._empty_result()
        
        # MediaPipe 처리
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        if not results.multi_hand_landmarks:
            return self._empty_result()
        
        # 손 분석
        hand_info = self._analyze_hand_fast(results.multi_hand_landmarks[0])
        self.hand_history.append(hand_info)
        
        # 패턴 매칭
        prediction = self._fast_pattern_match(hand_info)
        
        if prediction and prediction["confidence"] > self.confidence_threshold:
            if self._is_stable_prediction(prediction):
                self.last_prediction_time = current_time
                self.successful_predictions += 1
                return self._format_result(prediction)
        
        return self._empty_result()
    
    def _analyze_hand_fast(self, hand_landmarks) -> Dict:
        """빠른 손 분석"""
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append([lm.x, lm.y])
        
        landmarks = np.array(landmarks)
        
        # 손가락 끝점
        fingertips = landmarks[[4, 8, 12, 16, 20]]
        finger_mids = landmarks[[3, 6, 10, 14, 18]]
        wrist = landmarks[0]
        
        # 펼쳐진 손가락 개수
        extended_count = 0
        finger_states = []
        
        # 엄지 (x축 기준)
        if abs(fingertips[0][0] - finger_mids[0][0]) > 0.04:
            extended_count += 1
            finger_states.append("thumb_up")
        
        # 나머지 손가락들 (y축 기준)
        for i in range(1, 5):
            if fingertips[i][1] < finger_mids[i][1] - 0.03:
                extended_count += 1
                finger_states.append(f"finger_{i}")
        
        # 특별한 제스처 감지
        gesture = "none"
        if extended_count == 1 and "thumb_up" in finger_states:
            if fingertips[0][1] < wrist[1] - 0.05:
                gesture = "thumbs_up"
            elif fingertips[0][1] > wrist[1] + 0.05:
                gesture = "thumbs_down"
        elif extended_count >= 4:
            # 움직임 감지 (간단한 버전)
            if len(self.hand_history) > 2:
                prev_center = np.mean(self.hand_history[-2]["landmarks"], axis=0)
                curr_center = np.mean(landmarks, axis=0)
                movement = np.linalg.norm(curr_center - prev_center)
                if movement > 0.03:
                    gesture = "wave"
        
        return {
            "extended_count": extended_count,
            "gesture": gesture,
            "landmarks": landmarks,
            "center": np.mean(landmarks, axis=0)
        }
    
    def _fast_pattern_match(self, hand_info: Dict) -> Optional[Dict]:
        """빠른 패턴 매칭"""
        finger_count = hand_info["extended_count"]
        gesture = hand_info["gesture"]
        
        candidates = []
        
        # 제스처 기반 매칭
        if gesture in self.patterns:
            for word in self.patterns[gesture]:
                candidates.append((word, 0.9))
        
        # 손가락 개수 기반 매칭
        if finger_count in self.patterns:
            for word in self.patterns[finger_count]:
                candidates.append((word, 0.8))
        
        if candidates:
            # 가장 높은 신뢰도 선택
            best_word, confidence = max(candidates, key=lambda x: x[1])
            
            # 상위 예측 생성
            top_predictions = candidates[:5]
            
            return {
                "word": best_word,
                "confidence": confidence,
                "top_predictions": top_predictions
            }
        
        return None
    
    def _is_stable_prediction(self, prediction: Dict) -> bool:
        """안정성 검사"""
        self.prediction_history.append(prediction["word"])
        
        if len(self.prediction_history) < 4:
            return False
        
        recent = list(self.prediction_history)[-4:]
        most_common = max(set(recent), key=recent.count)
        
        stability_ratio = recent.count(most_common) / len(recent)
        return stability_ratio >= 0.5 and most_common == prediction["word"]
    
    def _format_result(self, prediction: Dict) -> Dict:
        """결과 포맷팅"""
        word = prediction["word"]
        confidence = prediction["confidence"]
        
        return {
            "text": word,
            "confidence": confidence,
            "landmarks_detected": True,
            "category": self._get_category(word),
            "difficulty": self._get_difficulty(word),
            "frequency": "high" if confidence > 0.85 else "medium",
            "top10_predictions": prediction.get("top_predictions", []),
            "sentence": word,
            "grammar_score": confidence,
            "completion_status": "complete",
            "context_score": confidence * 0.9,
            "model_info": {
                "type": "FastPattern",
                "confidence": confidence,
                "device": "cpu"
            }
        }
    
    def _get_category(self, word: str) -> str:
        """카테고리 분류"""
        categories = {
            "인사": ["안녕하세요", "감사합니다", "죄송합니다", "실례합니다", "잘가요"],
            "응답": ["네", "아니오", "좋아요", "싫어요", "괜찮아요", "맞아요", "틀려요", "모르겠어요"],
            "가족": ["아버지", "어머니", "형", "누나", "언니", "오빠", "동생", "가족"],
            "음식": ["물", "밥", "빵", "우유", "커피", "차", "과일", "야채", "고기", "생선"],
            "장소": ["집", "학교", "병원", "회사", "은행", "시장", "공원", "도서관"],
            "감정": ["사랑", "행복", "슬픔", "화남", "놀람", "걱정"],
            "동작": ["도와주세요", "기다려주세요", "천천히", "빨리", "조심해요"]
        }
        
        for category, words in categories.items():
            if word in words:
                return category
        return "기타"
    
    def _get_difficulty(self, word: str) -> str:
        """난이도 분류"""
        easy = ["네", "아니오", "물", "밥", "집", "좋아요", "싫어요"]
        hard = ["실례합니다", "도와주세요", "기다려주세요"]
        
        if word in easy:
            return "easy"
        elif word in hard:
            return "hard"
        else:
            return "medium"
    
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
            "context_score": 0.0,
            "model_info": {
                "type": "FastPattern",
                "confidence": 0.0,
                "device": "cpu"
            }
        }
    
    def get_enhanced_stats(self) -> Dict:
        """통계 정보"""
        accuracy = (self.successful_predictions / max(1, self.frame_count)) * 100
        
        categories = {}
        for word in self.vocabulary:
            cat = self._get_category(word)
            categories[cat] = categories.get(cat, 0) + 1
        
        return {
            "total_vocabulary": len(self.vocabulary),
            "categories": categories,
            "model_type": "FastPattern",
            "frame_count": self.frame_count,
            "successful_predictions": self.successful_predictions,
            "accuracy": round(accuracy, 2),
            "confidence_threshold": self.confidence_threshold
        }