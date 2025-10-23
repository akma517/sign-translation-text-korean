import cv2
import numpy as np
import time
from collections import deque
from typing import Dict, Optional, List
import mediapipe as mp

class EnhancedSignTranslator:
    """향상된 수어 번역기 - 10개 기본 수어"""
    
    def __init__(self):
        # MediaPipe 설정
        self.mp_hands = mp.solutions.hands
        self.mp_pose = mp.solutions.pose
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )
        
        # 확장된 수어 패턴 (10개)
        self.sign_patterns = {
            "안녕하세요": {"fingers": [4, 5], "position": "high", "movement": "wave"},
            "감사합니다": {"fingers": [0], "position": "chest", "movement": "bow"},
            "네": {"fingers": [1], "position": "face", "movement": "nod"},
            "아니오": {"fingers": [4, 5], "position": "face", "movement": "shake"},
            "좋아요": {"fingers": [1], "position": "chest", "movement": "up"},  # 엄지 up
            "싫어요": {"fingers": [1], "position": "chest", "movement": "down"}, # 엄지 down
            "물": {"fingers": [3, 4], "position": "mouth", "movement": "drink"},
            "밥": {"fingers": [2, 3], "position": "mouth", "movement": "eat"},
            "집": {"fingers": [4, 5], "position": "head", "movement": "roof"},
            "학교": {"fingers": [4, 5], "position": "chest", "movement": "book"}
        }
        
        # 움직임 히스토리
        self.hand_history = deque(maxlen=10)
        self.position_history = deque(maxlen=5)
        
        # 상태 관리
        self.frame_count = 0
        self.last_detection = ""
        self.detection_time = 0
        self.cooldown = 2.0  # 2초 쿨다운
        self.confidence_threshold = 0.7
        
        print("✅ 향상된 수어 번역기 초기화 완료")
        print(f"📚 지원 수어: {list(self.sign_patterns.keys())}")
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """프레임 처리"""
        self.frame_count += 1
        current_time = time.time()
        
        # 쿨다운 체크
        if current_time - self.detection_time < self.cooldown:
            return self._empty_result()
        
        # MediaPipe 처리
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hand_results = self.hands.process(rgb_frame)
        pose_results = self.pose.process(rgb_frame)
        
        if not hand_results.multi_hand_landmarks:
            if self.frame_count % 60 == 0:
                print("👋 손이 감지되지 않음")
            return self._empty_result()
        
        # 손 분석
        hand_info = self._analyze_enhanced_hand(hand_results.multi_hand_landmarks[0])
        
        # 포즈 분석 (손 위치 판단용)
        position_info = self._analyze_hand_position(hand_info, pose_results)
        
        # 움직임 분석
        movement_info = self._analyze_movement()
        
        # 종합 분석
        combined_info = {
            **hand_info,
            **position_info,
            **movement_info
        }
        
        if self.frame_count % 30 == 0:
            print(f"🖐️ 분석 결과: {combined_info}")
        
        # 패턴 매칭
        detected_sign = self._enhanced_pattern_match(combined_info)
        
        if detected_sign:
            confidence = detected_sign["confidence"]
            if confidence > self.confidence_threshold:
                sign_name = detected_sign["sign"]
                print(f"🎯 수어 감지: {sign_name} (신뢰도: {confidence:.2f})")
                
                self.last_detection = sign_name
                self.detection_time = current_time
                
                return {
                    "text": sign_name,
                    "confidence": confidence,
                    "landmarks_detected": True,
                    "category": self._get_category(sign_name),
                    "difficulty": "easy",
                    "frequency": "high",
                    "top10_predictions": [[sign_name, confidence]],
                    "sentence": sign_name,
                    "grammar_score": 0.8,
                    "completion_status": "complete",
                    "context_score": 0.7
                }
        
        return self._empty_result()
    
    def _analyze_enhanced_hand(self, hand_landmarks) -> Dict:
        """향상된 손 분석"""
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append([lm.x, lm.y, lm.z])
        
        landmarks = np.array(landmarks)
        
        # 손가락 끝점과 관절점
        fingertips = landmarks[[4, 8, 12, 16, 20]]  # 엄지, 검지, 중지, 약지, 새끼
        finger_pips = landmarks[[3, 6, 10, 14, 18]]  # PIP 관절들
        wrist = landmarks[0]
        
        # 펼쳐진 손가락 분석
        extended_fingers = []
        
        # 엄지 (x축 기준)
        if abs(fingertips[0][0] - finger_pips[0][0]) > 0.04:
            extended_fingers.append(0)
        
        # 나머지 손가락들 (y축 기준)
        for i in range(1, 5):
            if fingertips[i][1] < finger_pips[i][1] - 0.03:
                extended_fingers.append(i)
        
        # 손 중심과 방향
        hand_center = np.mean(landmarks, axis=0)
        
        # 손가락 방향 분석 (엄지 방향으로 up/down 판단)
        thumb_direction = "neutral"
        if len(extended_fingers) == 1 and 0 in extended_fingers:
            if fingertips[0][1] < wrist[1] - 0.05:
                thumb_direction = "up"
            elif fingertips[0][1] > wrist[1] + 0.05:
                thumb_direction = "down"
        
        hand_info = {
            "extended_count": len(extended_fingers),
            "extended_fingers": extended_fingers,
            "center": hand_center,
            "thumb_direction": thumb_direction,
            "hand_size": np.linalg.norm(fingertips[2] - wrist)  # 중지-손목 거리
        }
        
        # 히스토리에 추가
        self.hand_history.append(hand_info)
        
        return hand_info
    
    def _analyze_hand_position(self, hand_info: Dict, pose_results) -> Dict:
        """손 위치 분석"""
        hand_center = hand_info["center"]
        
        if pose_results and pose_results.pose_landmarks:
            # 주요 신체 부위
            nose = pose_results.pose_landmarks.landmark[0]
            left_shoulder = pose_results.pose_landmarks.landmark[11]
            right_shoulder = pose_results.pose_landmarks.landmark[12]
            
            shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
            
            # 위치 분류
            if hand_center[1] < nose.y - 0.05:
                position = "head"
            elif hand_center[1] < nose.y + 0.05:
                position = "face"
            elif hand_center[1] < shoulder_y + 0.1:
                position = "mouth"
            elif hand_center[1] < shoulder_y + 0.25:
                position = "chest"
            else:
                position = "low"
        else:
            # 포즈 없을 때 기본 분류
            if hand_center[1] < 0.3:
                position = "high"
            elif hand_center[1] < 0.6:
                position = "chest"
            else:
                position = "low"
        
        position_info = {"position": position}
        self.position_history.append(position_info)
        
        return position_info
    
    def _analyze_movement(self) -> Dict:
        """움직임 분석"""
        if len(self.hand_history) < 3:
            return {"movement": "static"}
        
        # 최근 손 위치들
        recent_centers = [h["center"] for h in list(self.hand_history)[-5:]]
        
        if len(recent_centers) < 2:
            return {"movement": "static"}
        
        # 움직임 벡터 계산
        movements = np.diff(recent_centers, axis=0)
        total_movement = np.sum(np.linalg.norm(movements, axis=1))
        
        if total_movement < 0.02:
            movement_type = "static"
        else:
            # 주요 움직임 방향
            avg_movement = np.mean(movements, axis=0)
            
            if abs(avg_movement[0]) > abs(avg_movement[1]):
                if avg_movement[0] > 0:
                    movement_type = "wave"  # 오른쪽으로
                else:
                    movement_type = "shake"  # 왼쪽으로
            else:
                if avg_movement[1] > 0:
                    movement_type = "down"  # 아래로
                else:
                    movement_type = "up"    # 위로
        
        return {"movement": movement_type}
    
    def _enhanced_pattern_match(self, combined_info: Dict) -> Optional[Dict]:
        """향상된 패턴 매칭"""
        finger_count = combined_info["extended_count"]
        position = combined_info["position"]
        movement = combined_info["movement"]
        thumb_dir = combined_info.get("thumb_direction", "neutral")
        
        best_matches = []
        
        for sign_name, pattern in self.sign_patterns.items():
            score = 0.0
            
            # 손가락 개수 매칭 (40%)
            if finger_count in pattern["fingers"]:
                score += 0.4
            elif abs(finger_count - pattern["fingers"][0]) <= 1:
                score += 0.2
            
            # 위치 매칭 (30%)
            if pattern["position"] == position:
                score += 0.3
            elif self._similar_position(pattern["position"], position):
                score += 0.15
            
            # 움직임 매칭 (20%)
            if pattern["movement"] == movement:
                score += 0.2
            elif self._similar_movement(pattern["movement"], movement):
                score += 0.1
            
            # 특별한 경우들 (10%)
            if sign_name == "좋아요" and thumb_dir == "up":
                score += 0.1
            elif sign_name == "싫어요" and thumb_dir == "down":
                score += 0.1
            elif sign_name in ["물", "밥"] and position == "mouth":
                score += 0.1
            
            if score > 0.5:
                best_matches.append({"sign": sign_name, "confidence": min(0.95, score)})
        
        if best_matches:
            # 가장 높은 점수 반환
            best_match = max(best_matches, key=lambda x: x["confidence"])
            return best_match
        
        return None
    
    def _similar_position(self, pattern_pos: str, detected_pos: str) -> bool:
        """유사한 위치 판단"""
        similar_groups = [
            ["head", "face", "high"],
            ["mouth", "face"],
            ["chest", "low"]
        ]
        
        for group in similar_groups:
            if pattern_pos in group and detected_pos in group:
                return True
        return False
    
    def _similar_movement(self, pattern_move: str, detected_move: str) -> bool:
        """유사한 움직임 판단"""
        similar_groups = [
            ["wave", "shake"],
            ["bow", "down"],
            ["nod", "up"],
            ["drink", "eat", "static"],
            ["roof", "book", "static"]
        ]
        
        for group in similar_groups:
            if pattern_move in group and detected_move in group:
                return True
        return False
    
    def _get_category(self, sign_name: str) -> str:
        """카테고리 분류"""
        categories = {
            "인사": ["안녕하세요", "감사합니다"],
            "응답": ["네", "아니오", "좋아요", "싫어요"],
            "일상": ["물", "밥"],
            "장소": ["집", "학교"]
        }
        
        for category, signs in categories.items():
            if sign_name in signs:
                return category
        return "기타"
    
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
        categories = {}
        for sign in self.sign_patterns.keys():
            cat = self._get_category(sign)
            categories[cat] = categories.get(cat, 0) + 1
        
        return {
            "total_vocabulary": len(self.sign_patterns),
            "categories": categories,
            "frame_count": self.frame_count,
            "last_detection": self.last_detection,
            "confidence_threshold": self.confidence_threshold
        }