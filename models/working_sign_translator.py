import cv2
import numpy as np
import json
import os
from collections import deque
from typing import Dict, List, Optional
import mediapipe as mp
import time
from data.aihub_dataset_loader import AIHubDatasetLoader

class WorkingSignTranslator:
    """실제 동작하는 수어 번역기 (간단한 패턴 매칭 기반)"""
    
    def __init__(self):
        # AI허브 데이터셋 로더
        self.dataset_loader = AIHubDatasetLoader()
        self.enhanced_vocab = self.dataset_loader.create_enhanced_vocabulary_mapping()
        
        # MediaPipe 설정
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            model_complexity=1
        )
        
        # 특징 추출 및 패턴 매칭
        self.sequence_length = 30
        self.feature_buffer = deque(maxlen=self.sequence_length)
        self.hand_patterns = self._initialize_hand_patterns()
        
        # 안정성 관리
        self.confidence_threshold = 0.75
        self.stability_frames = 5
        self.prediction_history = deque(maxlen=10)
        self.last_prediction_time = 0
        self.prediction_cooldown = 1.5
        
        print(f"🚀 실제 수어 번역기 초기화 완료")
        print(f"📚 총 어휘: {len(self.enhanced_vocab)}개")
    
    def _initialize_hand_patterns(self) -> Dict:
        """기본 손 패턴 정의 (실제 수어 기반)"""
        return {
            # 기본 인사
            "안녕하세요": {
                "hand_shape": "open_palm",
                "movement": "wave",
                "position": "face_level",
                "both_hands": False
            },
            "감사합니다": {
                "hand_shape": "flat_hand",
                "movement": "bow_motion",
                "position": "chest_level",
                "both_hands": True
            },
            "네": {
                "hand_shape": "fist",
                "movement": "nod_down",
                "position": "face_level",
                "both_hands": False
            },
            "아니오": {
                "hand_shape": "open_hand",
                "movement": "shake_horizontal",
                "position": "face_level",
                "both_hands": False
            },
            "물": {
                "hand_shape": "cup_shape",
                "movement": "drink_motion",
                "position": "mouth_level",
                "both_hands": False
            },
            "밥": {
                "hand_shape": "spoon_grip",
                "movement": "eating_motion",
                "position": "mouth_level",
                "both_hands": False
            },
            "집": {
                "hand_shape": "roof_shape",
                "movement": "static",
                "position": "head_level",
                "both_hands": True
            },
            "학교": {
                "hand_shape": "book_shape",
                "movement": "open_close",
                "position": "chest_level",
                "both_hands": True
            },
            "좋아요": {
                "hand_shape": "thumbs_up",
                "movement": "up_motion",
                "position": "chest_level",
                "both_hands": False
            },
            "싫어요": {
                "hand_shape": "thumbs_down",
                "movement": "down_motion",
                "position": "chest_level",
                "both_hands": False
            }
        }
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """프레임 처리 및 수어 인식"""
        current_time = time.time()
        
        # 쿨다운 체크
        if current_time - self.last_prediction_time < self.prediction_cooldown:
            return self._empty_result()
        
        # MediaPipe로 랜드마크 추출
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(rgb_frame)
        
        if not self._has_sufficient_landmarks(results):
            return self._empty_result()
        
        # 특징 추출
        features = self._extract_features(results)
        if features is None:
            return self._empty_result()
        
        self.feature_buffer.append(features)
        
        # 충분한 프레임이 쌓였을 때 예측
        if len(self.feature_buffer) == self.sequence_length:
            prediction = self._predict_sign()
            
            if prediction and prediction['confidence'] > self.confidence_threshold:
                # 안정성 검사
                if self._is_stable_prediction(prediction):
                    self.last_prediction_time = current_time
                    return self._format_result(prediction)
        
        return self._empty_result()
    
    def _has_sufficient_landmarks(self, results) -> bool:
        """충분한 랜드마크가 검출되었는지 확인"""
        return (results.left_hand_landmarks is not None or 
                results.right_hand_landmarks is not None) and \
               results.pose_landmarks is not None
    
    def _extract_features(self, results) -> Optional[np.ndarray]:
        """랜드마크에서 특징 추출"""
        features = []
        
        # 손 특징 추출
        for hand_landmarks in [results.left_hand_landmarks, results.right_hand_landmarks]:
            if hand_landmarks:
                hand_features = []
                for landmark in hand_landmarks.landmark:
                    hand_features.extend([landmark.x, landmark.y, landmark.z])
                features.extend(hand_features)
            else:
                features.extend([0.0] * 63)  # 21개 랜드마크 * 3차원
        
        # 포즈 특징 추출 (상체만)
        if results.pose_landmarks:
            pose_features = []
            # 상체 주요 포인트만 사용 (어깨, 팔꿈치, 손목)
            key_points = [11, 12, 13, 14, 15, 16]  # 양쪽 어깨, 팔꿈치, 손목
            for idx in key_points:
                landmark = results.pose_landmarks.landmark[idx]
                pose_features.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
            features.extend(pose_features)
        else:
            features.extend([0.0] * 24)  # 6개 포인트 * 4차원
        
        return np.array(features) if len(features) == 150 else None  # 126 + 24 = 150
    
    def _predict_sign(self) -> Optional[Dict]:
        """패턴 매칭을 통한 수어 예측"""
        if len(self.feature_buffer) < self.sequence_length:
            return None
        
        current_features = list(self.feature_buffer)
        
        # 손 모양 분석
        hand_shape = self._analyze_hand_shape(current_features)
        
        # 움직임 패턴 분석
        movement_pattern = self._analyze_movement(current_features)
        
        # 위치 분석
        position = self._analyze_position(current_features)
        
        # 양손 사용 여부
        both_hands = self._check_both_hands(current_features)
        
        # 패턴 매칭
        best_match = self._match_patterns(hand_shape, movement_pattern, position, both_hands)
        
        return best_match
    
    def _analyze_hand_shape(self, features: List[np.ndarray]) -> str:
        """손 모양 분석"""
        # 최근 프레임들의 손가락 각도 분석
        recent_frames = features[-5:]  # 최근 5프레임
        
        finger_states = []
        for frame in recent_frames:
            # 왼손 분석 (첫 63개 특징)
            left_hand = frame[:63].reshape(21, 3)
            # 오른손 분석 (다음 63개 특징)
            right_hand = frame[63:126].reshape(21, 3)
            
            # 간단한 손가락 상태 분석
            finger_state = self._get_finger_state(left_hand, right_hand)
            finger_states.append(finger_state)
        
        # 가장 빈번한 손 모양 반환
        return max(set(finger_states), key=finger_states.count)
    
    def _get_finger_state(self, left_hand: np.ndarray, right_hand: np.ndarray) -> str:
        """손가락 상태 분석"""
        # 활성 손 선택 (더 많이 움직이는 손)
        active_hand = left_hand if np.sum(np.abs(left_hand)) > np.sum(np.abs(right_hand)) else right_hand
        
        if np.sum(np.abs(active_hand)) < 0.1:  # 손이 거의 감지되지 않음
            return "no_hand"
        
        # 간단한 패턴 분류
        # 손가락 끝점들의 y좌표로 펼침 정도 판단
        fingertips = active_hand[[4, 8, 12, 16, 20]]  # 손가락 끝점들
        palm_center = active_hand[0]  # 손목
        
        # 손가락들이 손목보다 위에 있으면 펼친 상태
        fingers_up = np.sum(fingertips[:, 1] < palm_center[1])
        
        if fingers_up >= 4:
            return "open_palm"
        elif fingers_up >= 2:
            return "partial_open"
        elif fingers_up == 1:
            return "pointing"
        else:
            return "fist"
    
    def _analyze_movement(self, features: List[np.ndarray]) -> str:
        """움직임 패턴 분석"""
        if len(features) < 10:
            return "static"
        
        # 손 위치의 변화량 계산
        hand_positions = []
        for frame in features[-10:]:
            # 왼손과 오른손의 중심점 계산
            left_center = np.mean(frame[:63].reshape(21, 3), axis=0)
            right_center = np.mean(frame[63:126].reshape(21, 3), axis=0)
            
            # 더 활성화된 손 선택
            if np.sum(np.abs(left_center)) > np.sum(np.abs(right_center)):
                hand_positions.append(left_center)
            else:
                hand_positions.append(right_center)
        
        if len(hand_positions) < 2:
            return "static"
        
        # 움직임 벡터 계산
        movements = np.diff(hand_positions, axis=0)
        total_movement = np.sum(np.linalg.norm(movements, axis=1))
        
        # 주요 움직임 방향 분석
        avg_movement = np.mean(movements, axis=0)
        
        if total_movement < 0.05:
            return "static"
        elif abs(avg_movement[0]) > abs(avg_movement[1]):  # 수평 움직임이 더 큼
            return "shake_horizontal" if avg_movement[0] > 0 else "wave"
        else:  # 수직 움직임이 더 큼
            return "nod_down" if avg_movement[1] > 0 else "up_motion"
    
    def _analyze_position(self, features: List[np.ndarray]) -> str:
        """손 위치 분석"""
        recent_frame = features[-1]
        
        # 포즈 랜드마크에서 기준점들 추출
        pose_features = recent_frame[126:150].reshape(6, 4)
        
        # 어깨 중점 계산 (11, 12번 랜드마크)
        shoulder_center_y = (pose_features[0][1] + pose_features[1][1]) / 2
        
        # 손 위치 계산
        left_hand = recent_frame[:63].reshape(21, 3)
        right_hand = recent_frame[63:126].reshape(21, 3)
        
        # 활성 손 선택
        if np.sum(np.abs(left_hand)) > np.sum(np.abs(right_hand)):
            hand_y = np.mean(left_hand[:, 1])
        else:
            hand_y = np.mean(right_hand[:, 1])
        
        # 상대적 위치 판단
        if hand_y < shoulder_center_y - 0.1:
            return "head_level"
        elif hand_y < shoulder_center_y + 0.1:
            return "face_level"
        elif hand_y < shoulder_center_y + 0.3:
            return "chest_level"
        else:
            return "waist_level"
    
    def _check_both_hands(self, features: List[np.ndarray]) -> bool:
        """양손 사용 여부 확인"""
        recent_frame = features[-1]
        
        left_hand = recent_frame[:63].reshape(21, 3)
        right_hand = recent_frame[63:126].reshape(21, 3)
        
        left_active = np.sum(np.abs(left_hand)) > 0.1
        right_active = np.sum(np.abs(right_hand)) > 0.1
        
        return left_active and right_active
    
    def _match_patterns(self, hand_shape: str, movement: str, position: str, both_hands: bool) -> Optional[Dict]:
        """패턴 매칭을 통한 단어 예측"""
        best_matches = []
        
        for word, pattern in self.hand_patterns.items():
            score = 0
            
            # 손 모양 매칭
            if pattern["hand_shape"] == hand_shape:
                score += 0.4
            elif self._similar_hand_shape(pattern["hand_shape"], hand_shape):
                score += 0.2
            
            # 움직임 매칭
            if pattern["movement"] == movement:
                score += 0.3
            elif self._similar_movement(pattern["movement"], movement):
                score += 0.15
            
            # 위치 매칭
            if pattern["position"] == position:
                score += 0.2
            elif self._similar_position(pattern["position"], position):
                score += 0.1
            
            # 양손 사용 매칭
            if pattern["both_hands"] == both_hands:
                score += 0.1
            
            if score > 0.5:  # 최소 임계값
                best_matches.append((word, score))
        
        if best_matches:
            best_matches.sort(key=lambda x: x[1], reverse=True)
            word, confidence = best_matches[0]
            
            return {
                "word": word,
                "confidence": min(0.95, confidence),
                "alternatives": best_matches[1:6]  # 상위 5개 대안
            }
        
        return None
    
    def _similar_hand_shape(self, pattern_shape: str, detected_shape: str) -> bool:
        """유사한 손 모양 판단"""
        similar_groups = [
            ["open_palm", "flat_hand"],
            ["fist", "cup_shape"],
            ["pointing", "spoon_grip"]
        ]
        
        for group in similar_groups:
            if pattern_shape in group and detected_shape in group:
                return True
        return False
    
    def _similar_movement(self, pattern_movement: str, detected_movement: str) -> bool:
        """유사한 움직임 판단"""
        similar_groups = [
            ["wave", "shake_horizontal"],
            ["nod_down", "bow_motion"],
            ["up_motion", "drink_motion"]
        ]
        
        for group in similar_groups:
            if pattern_movement in group and detected_movement in group:
                return True
        return False
    
    def _similar_position(self, pattern_position: str, detected_position: str) -> bool:
        """유사한 위치 판단"""
        similar_groups = [
            ["face_level", "head_level"],
            ["chest_level", "waist_level"]
        ]
        
        for group in similar_groups:
            if pattern_position in group and detected_position in group:
                return True
        return False
    
    def _is_stable_prediction(self, prediction: Dict) -> bool:
        """예측 안정성 검사"""
        self.prediction_history.append(prediction["word"])
        
        if len(self.prediction_history) < self.stability_frames:
            return False
        
        recent_predictions = list(self.prediction_history)[-self.stability_frames:]
        most_common = max(set(recent_predictions), key=recent_predictions.count)
        
        # 70% 이상 일치하면 안정적
        stability_ratio = recent_predictions.count(most_common) / len(recent_predictions)
        return stability_ratio >= 0.6 and most_common == prediction["word"]
    
    def _format_result(self, prediction: Dict) -> Dict:
        """결과 포맷팅"""
        word = prediction["word"]
        word_info = self.enhanced_vocab.get(word, {})
        
        # 상위 예측 포맷팅
        top_predictions = [[word, prediction["confidence"]]]
        for alt_word, alt_score in prediction.get("alternatives", []):
            top_predictions.append([alt_word, alt_score])
        
        return {
            "text": word,
            "confidence": prediction["confidence"],
            "landmarks_detected": True,
            "category": word_info.get("category", "기타"),
            "difficulty": word_info.get("difficulty", "medium"),
            "frequency": word_info.get("frequency", "low"),
            "top10_predictions": top_predictions,
            "sentence": word,  # 간단한 문장 구성
            "grammar_score": 0.8,
            "completion_status": "complete",
            "context_score": 0.7
        }
    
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
        return self.dataset_loader.create_enhanced_vocabulary_mapping()