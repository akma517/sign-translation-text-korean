import cv2
import numpy as np
import json
import os
from collections import deque
from typing import Dict, List, Optional
import mediapipe as mp
import time
from data.aihub_dataset_loader import AIHubDatasetLoader

class PracticalSignTranslator:
    """실용적인 수어 번역기 - 실제 동작하는 버전"""
    
    def __init__(self):
        # AI허브 데이터셋 로더
        self.dataset_loader = AIHubDatasetLoader()
        self.enhanced_vocab = self.dataset_loader.create_enhanced_vocabulary_mapping()
        
        # MediaPipe 설정
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
            model_complexity=1
        )
        
        # 수어 패턴 데이터베이스 (실제 한국 수어 기반)
        self.sign_patterns = self._load_korean_sign_patterns()
        
        # 특징 추출 및 매칭
        self.sequence_length = 20
        self.feature_buffer = deque(maxlen=self.sequence_length)
        self.hand_history = deque(maxlen=10)
        
        # 예측 관리
        self.confidence_threshold = 0.7
        self.stability_frames = 4
        self.prediction_history = deque(maxlen=8)
        self.last_prediction_time = 0
        self.prediction_cooldown = 2.0
        
        print(f"🚀 실용적 수어 번역기 초기화 완료")
        print(f"📚 총 어휘: {len(self.enhanced_vocab)}개")
        print(f"🎯 패턴: {len(self.sign_patterns)}개")
    
    def _load_korean_sign_patterns(self) -> Dict:
        """한국 수어 패턴 로드"""
        return {
            # 기본 인사
            "안녕하세요": {
                "type": "greeting",
                "hand_count": 1,
                "movement": "wave",
                "position": "face",
                "shape": "open",
                "direction": "horizontal"
            },
            "안녕히가세요": {
                "type": "farewell", 
                "hand_count": 1,
                "movement": "wave",
                "position": "face",
                "shape": "open",
                "direction": "horizontal"
            },
            "감사합니다": {
                "type": "gratitude",
                "hand_count": 2,
                "movement": "bow",
                "position": "chest",
                "shape": "flat",
                "direction": "down"
            },
            "죄송합니다": {
                "type": "apology",
                "hand_count": 2,
                "movement": "bow_deep",
                "position": "chest",
                "shape": "flat",
                "direction": "down"
            },
            
            # 기본 응답
            "네": {
                "type": "affirmative",
                "hand_count": 1,
                "movement": "nod",
                "position": "face",
                "shape": "fist",
                "direction": "down"
            },
            "아니오": {
                "type": "negative",
                "hand_count": 1,
                "movement": "shake",
                "position": "face",
                "shape": "open",
                "direction": "horizontal"
            },
            "좋아요": {
                "type": "positive",
                "hand_count": 1,
                "movement": "thumbs_up",
                "position": "chest",
                "shape": "thumb",
                "direction": "up"
            },
            "싫어요": {
                "type": "negative",
                "hand_count": 1,
                "movement": "thumbs_down",
                "position": "chest",
                "shape": "thumb",
                "direction": "down"
            },
            
            # 일상 단어
            "물": {
                "type": "object",
                "hand_count": 1,
                "movement": "drink",
                "position": "mouth",
                "shape": "cup",
                "direction": "up"
            },
            "밥": {
                "type": "food",
                "hand_count": 1,
                "movement": "eat",
                "position": "mouth",
                "shape": "spoon",
                "direction": "mouth"
            },
            "집": {
                "type": "place",
                "hand_count": 2,
                "movement": "roof",
                "position": "head",
                "shape": "triangle",
                "direction": "up"
            },
            "학교": {
                "type": "place",
                "hand_count": 2,
                "movement": "book",
                "position": "chest",
                "shape": "book",
                "direction": "open"
            },
            
            # 가족
            "아버지": {
                "type": "family",
                "hand_count": 1,
                "movement": "point_up",
                "position": "forehead",
                "shape": "point",
                "direction": "up"
            },
            "어머니": {
                "type": "family",
                "hand_count": 1,
                "movement": "point_down",
                "position": "chin",
                "shape": "point",
                "direction": "down"
            },
            
            # 숫자 (1-10)
            "하나": {
                "type": "number",
                "hand_count": 1,
                "movement": "static",
                "position": "chest",
                "shape": "one",
                "direction": "up"
            },
            "둘": {
                "type": "number",
                "hand_count": 1,
                "movement": "static",
                "position": "chest",
                "shape": "two",
                "direction": "up"
            },
            "셋": {
                "type": "number",
                "hand_count": 1,
                "movement": "static",
                "position": "chest",
                "shape": "three",
                "direction": "up"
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
        
        if not self._has_hands(results):
            return self._empty_result()
        
        # 손 특징 분석
        hand_features = self._analyze_hands(results)
        if not hand_features:
            return self._empty_result()
        
        self.hand_history.append(hand_features)
        
        # 충분한 히스토리가 쌓였을 때 패턴 매칭
        if len(self.hand_history) >= 5:
            prediction = self._match_sign_pattern()
            
            if prediction and prediction['confidence'] > self.confidence_threshold:
                if self._is_stable_prediction(prediction):
                    self.last_prediction_time = current_time
                    return self._format_result(prediction)
        
        return self._empty_result()
    
    def _has_hands(self, results) -> bool:
        """손 검출 확인"""
        return (results.left_hand_landmarks is not None or 
                results.right_hand_landmarks is not None)
    
    def _analyze_hands(self, results) -> Optional[Dict]:
        """손 분석"""
        features = {
            "hand_count": 0,
            "left_hand": None,
            "right_hand": None,
            "dominant_hand": None,
            "hand_shape": "unknown",
            "hand_position": "unknown",
            "movement_type": "static"
        }
        
        # 손 개수 및 위치
        if results.left_hand_landmarks:
            features["hand_count"] += 1
            features["left_hand"] = self._get_hand_info(results.left_hand_landmarks)
            features["dominant_hand"] = "left"
        
        if results.right_hand_landmarks:
            features["hand_count"] += 1
            features["right_hand"] = self._get_hand_info(results.right_hand_landmarks)
            features["dominant_hand"] = "right" if not features["left_hand"] else "both"
        
        if features["hand_count"] == 0:
            return None
        
        # 주요 손 선택
        active_hand = features["right_hand"] if features["right_hand"] else features["left_hand"]
        if active_hand:
            features["hand_shape"] = self._classify_hand_shape(active_hand)
            features["hand_position"] = self._classify_hand_position(active_hand, results)
        
        # 움직임 분석
        if len(self.hand_history) > 0:
            features["movement_type"] = self._analyze_movement()
        
        return features
    
    def _get_hand_info(self, hand_landmarks) -> Dict:
        """손 정보 추출"""
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append([lm.x, lm.y, lm.z])
        
        landmarks = np.array(landmarks)
        
        return {
            "landmarks": landmarks,
            "center": np.mean(landmarks, axis=0),
            "bbox": {
                "min_x": np.min(landmarks[:, 0]),
                "max_x": np.max(landmarks[:, 0]),
                "min_y": np.min(landmarks[:, 1]),
                "max_y": np.max(landmarks[:, 1])
            }
        }
    
    def _classify_hand_shape(self, hand_info: Dict) -> str:
        """손 모양 분류"""
        landmarks = hand_info["landmarks"]
        
        # 손가락 끝점들 (엄지, 검지, 중지, 약지, 새끼)
        fingertips = landmarks[[4, 8, 12, 16, 20]]
        # 손가락 관절들
        finger_joints = landmarks[[3, 6, 10, 14, 18]]
        
        # 손목 기준점
        wrist = landmarks[0]
        
        # 펼쳐진 손가락 개수 계산
        extended_fingers = 0
        
        # 엄지 (x축 기준)
        if abs(fingertips[0][0] - finger_joints[0][0]) > 0.04:
            extended_fingers += 1
        
        # 나머지 손가락들 (y축 기준)
        for i in range(1, 5):
            if fingertips[i][1] < finger_joints[i-1][1]:
                extended_fingers += 1
        
        # 손 모양 분류
        if extended_fingers == 0:
            return "fist"
        elif extended_fingers == 1:
            return "point" if fingertips[1][1] < finger_joints[0][1] else "thumb"
        elif extended_fingers == 2:
            return "two"
        elif extended_fingers == 3:
            return "three"
        elif extended_fingers >= 4:
            return "open"
        else:
            return "partial"
    
    def _classify_hand_position(self, hand_info: Dict, results) -> str:
        """손 위치 분류"""
        hand_center = hand_info["center"]
        
        if results.pose_landmarks:
            # 주요 신체 부위
            nose = results.pose_landmarks.landmark[0]
            left_shoulder = results.pose_landmarks.landmark[11]
            right_shoulder = results.pose_landmarks.landmark[12]
            
            shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
            
            # 상대적 위치 판단
            if hand_center[1] < nose.y:
                return "head"
            elif hand_center[1] < shoulder_y:
                return "face"
            elif hand_center[1] < shoulder_y + 0.2:
                return "chest"
            else:
                return "waist"
        
        return "unknown"
    
    def _analyze_movement(self) -> str:
        """움직임 분석"""
        if len(self.hand_history) < 3:
            return "static"
        
        recent_positions = []
        for hand_data in list(self.hand_history)[-5:]:
            if hand_data["right_hand"]:
                recent_positions.append(hand_data["right_hand"]["center"])
            elif hand_data["left_hand"]:
                recent_positions.append(hand_data["left_hand"]["center"])
        
        if len(recent_positions) < 2:
            return "static"
        
        # 움직임 벡터 계산
        movements = np.diff(recent_positions, axis=0)
        total_movement = np.sum(np.linalg.norm(movements, axis=1))
        
        if total_movement < 0.02:
            return "static"
        
        # 주요 움직임 방향
        avg_movement = np.mean(movements, axis=0)
        
        if abs(avg_movement[0]) > abs(avg_movement[1]):
            return "wave" if avg_movement[0] > 0 else "shake"
        else:
            return "nod" if avg_movement[1] > 0 else "up"
    
    def _match_sign_pattern(self) -> Optional[Dict]:
        """수어 패턴 매칭"""
        current_features = self.hand_history[-1]
        
        best_matches = []
        
        for word, pattern in self.sign_patterns.items():
            score = 0.0
            
            # 손 개수 매칭 (30%)
            if pattern["hand_count"] == current_features["hand_count"]:
                score += 0.3
            
            # 손 모양 매칭 (25%)
            if pattern["shape"] == current_features["hand_shape"]:
                score += 0.25
            elif self._similar_shape(pattern["shape"], current_features["hand_shape"]):
                score += 0.15
            
            # 위치 매칭 (25%)
            if pattern["position"] == current_features["hand_position"]:
                score += 0.25
            elif self._similar_position(pattern["position"], current_features["hand_position"]):
                score += 0.15
            
            # 움직임 매칭 (20%)
            if pattern["movement"] == current_features["movement_type"]:
                score += 0.2
            elif self._similar_movement(pattern["movement"], current_features["movement_type"]):
                score += 0.1
            
            if score > 0.5:  # 최소 임계값
                best_matches.append((word, score))
        
        if best_matches:
            best_matches.sort(key=lambda x: x[1], reverse=True)
            word, confidence = best_matches[0]
            
            return {
                "word": word,
                "confidence": confidence,
                "alternatives": best_matches[1:5]
            }
        
        return None
    
    def _similar_shape(self, pattern_shape: str, detected_shape: str) -> bool:
        """유사한 손 모양"""
        similar_groups = [
            ["open", "partial"],
            ["fist", "thumb"],
            ["point", "one"],
            ["two", "three"]
        ]
        
        for group in similar_groups:
            if pattern_shape in group and detected_shape in group:
                return True
        return False
    
    def _similar_position(self, pattern_pos: str, detected_pos: str) -> bool:
        """유사한 위치"""
        similar_groups = [
            ["head", "face"],
            ["chest", "waist"],
            ["mouth", "face"]
        ]
        
        for group in similar_groups:
            if pattern_pos in group and detected_pos in group:
                return True
        return False
    
    def _similar_movement(self, pattern_move: str, detected_move: str) -> bool:
        """유사한 움직임"""
        similar_groups = [
            ["wave", "shake"],
            ["nod", "bow"],
            ["up", "thumbs_up"]
        ]
        
        for group in similar_groups:
            if pattern_move in group and detected_move in group:
                return True
        return False
    
    def _is_stable_prediction(self, prediction: Dict) -> bool:
        """예측 안정성 검사"""
        self.prediction_history.append(prediction["word"])
        
        if len(self.prediction_history) < self.stability_frames:
            return False
        
        recent = list(self.prediction_history)[-self.stability_frames:]
        most_common = max(set(recent), key=recent.count)
        
        stability_ratio = recent.count(most_common) / len(recent)
        return stability_ratio >= 0.5 and most_common == prediction["word"]
    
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
            "sentence": word,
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
        return {
            "total_vocabulary": len(self.enhanced_vocab),
            "sign_patterns": len(self.sign_patterns),
            "categories": {cat: len([w for w in self.sign_patterns.keys() 
                                  if self.enhanced_vocab.get(w, {}).get("category") == cat])
                         for cat in set(info.get("category", "기타") 
                                      for info in self.enhanced_vocab.values())},
            "confidence_threshold": self.confidence_threshold,
            "stability_frames": self.stability_frames
        }