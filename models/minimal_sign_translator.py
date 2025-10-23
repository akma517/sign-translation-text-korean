import cv2
import numpy as np
import time
from collections import deque
from typing import Dict, Optional
import mediapipe as mp

class MinimalSignTranslator:
    """최소 기능 수어 번역기 - 디버깅 포함"""
    
    def __init__(self):
        # MediaPipe 설정 (최소 설정)
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # 기본 수어 패턴 (3개만)
        self.basic_signs = {
            "안녕하세요": {"fingers": 5, "movement": "wave"},
            "감사합니다": {"fingers": 0, "movement": "bow"},
            "네": {"fingers": 0, "movement": "nod"}
        }
        
        # 상태 관리
        self.frame_count = 0
        self.last_detection = ""
        self.detection_time = 0
        self.cooldown = 3.0  # 3초 쿨다운
        
        print("✅ 최소 수어 번역기 초기화 완료")
        print(f"📚 기본 수어: {list(self.basic_signs.keys())}")
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """프레임 처리 - 디버깅 포함"""
        self.frame_count += 1
        current_time = time.time()
        
        # 디버깅 로그
        if self.frame_count % 30 == 0:  # 매 30프레임마다
            print(f"🔄 프레임 {self.frame_count} 처리 중...")
        
        # 쿨다운 체크
        if current_time - self.detection_time < self.cooldown:
            return self._empty_result()
        
        # MediaPipe 손 검출
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        if not results.multi_hand_landmarks:
            if self.frame_count % 60 == 0:  # 매 60프레임마다
                print("👋 손이 감지되지 않음")
            return self._empty_result()
        
        # 손 분석
        hand_info = self._analyze_simple_hand(results.multi_hand_landmarks[0])
        print(f"🖐️ 손 정보: {hand_info}")
        
        # 패턴 매칭
        detected_sign = self._simple_pattern_match(hand_info)
        
        if detected_sign:
            print(f"🎯 수어 감지: {detected_sign}")
            self.last_detection = detected_sign
            self.detection_time = current_time
            
            return {
                "text": detected_sign,
                "confidence": 0.9,
                "landmarks_detected": True,
                "category": "기본",
                "difficulty": "easy",
                "frequency": "high",
                "top10_predictions": [[detected_sign, 0.9]],
                "sentence": detected_sign,
                "grammar_score": 0.8,
                "completion_status": "complete",
                "context_score": 0.7
            }
        
        return self._empty_result()
    
    def _analyze_simple_hand(self, hand_landmarks) -> Dict:
        """간단한 손 분석"""
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append([lm.x, lm.y])
        
        landmarks = np.array(landmarks)
        
        # 손가락 끝점들 (엄지, 검지, 중지, 약지, 새끼)
        fingertips = landmarks[[4, 8, 12, 16, 20]]
        # 손가락 중간 관절들
        finger_mids = landmarks[[3, 6, 10, 14, 18]]
        
        # 펼쳐진 손가락 개수
        extended_count = 0
        
        # 엄지 (x축 기준)
        if abs(fingertips[0][0] - finger_mids[0][0]) > 0.03:
            extended_count += 1
        
        # 나머지 손가락들 (y축 기준)
        for i in range(1, 5):
            if fingertips[i][1] < finger_mids[i][1] - 0.02:
                extended_count += 1
        
        # 손 중심점
        center = np.mean(landmarks, axis=0)
        
        return {
            "extended_fingers": extended_count,
            "center": center,
            "is_moving": False  # 일단 정적으로
        }
    
    def _simple_pattern_match(self, hand_info: Dict) -> Optional[str]:
        """간단한 패턴 매칭"""
        fingers = hand_info["extended_fingers"]
        
        # 매우 단순한 규칙
        if fingers >= 4:
            return "안녕하세요"
        elif fingers == 0:
            return "감사합니다"
        elif fingers == 1:
            return "네"
        
        return None
    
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
            "total_vocabulary": len(self.basic_signs),
            "categories": {"기본": len(self.basic_signs)},
            "frame_count": self.frame_count,
            "last_detection": self.last_detection
        }