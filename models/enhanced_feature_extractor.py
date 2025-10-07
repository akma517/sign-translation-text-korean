import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, Dict, List, Tuple
from scipy.spatial.distance import euclidean
from scipy import signal
import math

class EnhancedFeatureExtractor:
    """고급 특징 추출기 - 정확성 향상을 위한 다차원 특징 분석"""
    
    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=0.8,
            min_tracking_confidence=0.8,
            model_complexity=2
        )
        
        # 손 모양 분류를 위한 기준점들
        self.hand_shape_landmarks = [0, 4, 8, 12, 16, 20]  # 손목, 엄지, 검지, 중지, 약지, 새끼
        self.face_expression_landmarks = [
            # 입술 모양
            61, 84, 17, 314, 405, 320, 307, 375, 321, 308,
            # 눈썹 표정
            70, 63, 105, 66, 107, 55, 65, 52, 53, 46
        ]
        
        # 동작 패턴 분석을 위한 히스토리
        self.motion_history = []
        self.hand_shape_history = []
        
    def extract_comprehensive_features(self, frame: np.ndarray) -> Optional[Dict]:
        """포괄적 특징 추출"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(rgb_frame)
        
        if not self._has_sufficient_landmarks(results):
            return None
            
        features = {
            'hand_features': self._extract_hand_features(results),
            'pose_features': self._extract_pose_features(results),
            'face_features': self._extract_face_features(results),
            'motion_features': self._extract_motion_features(results),
            'spatial_features': self._extract_spatial_relationships(results),
            'temporal_features': self._extract_temporal_patterns(results)
        }
        
        # 특징 벡터 통합
        feature_vector = self._combine_features(features)
        
        return {
            'features': feature_vector,
            'confidence': self._calculate_feature_confidence(features),
            'hand_shape': self._classify_hand_shape(results),
            'motion_type': self._classify_motion_type(features['motion_features']),
            'spatial_context': self._analyze_spatial_context(features['spatial_features'])
        }
    
    def _has_sufficient_landmarks(self, results) -> bool:
        """충분한 랜드마크가 감지되었는지 확인"""
        hand_detected = (results.left_hand_landmarks is not None or 
                        results.right_hand_landmarks is not None)
        pose_detected = results.pose_landmarks is not None
        return hand_detected and pose_detected
    
    def _extract_hand_features(self, results) -> np.ndarray:
        """고급 손 특징 추출"""
        features = []
        
        for hand_landmarks in [results.left_hand_landmarks, results.right_hand_landmarks]:
            if hand_landmarks:
                # 기본 좌표
                coords = []
                for lm in hand_landmarks.landmark:
                    coords.extend([lm.x, lm.y, lm.z])
                
                # 손가락 각도 계산
                finger_angles = self._calculate_finger_angles(hand_landmarks)
                
                # 손 모양 기하학적 특징
                geometric_features = self._calculate_hand_geometry(hand_landmarks)
                
                # 손목 기준 정규화된 좌표
                normalized_coords = self._normalize_hand_coordinates(hand_landmarks)
                
                features.extend(coords + finger_angles + geometric_features + normalized_coords)
            else:
                features.extend([0.0] * 150)  # 손이 없을 때 패딩
        
        return np.array(features)
    
    def _calculate_finger_angles(self, hand_landmarks) -> List[float]:
        """손가락 관절 각도 계산"""
        angles = []
        
        # 각 손가락별 관절 각도
        finger_connections = [
            [1, 2, 3, 4],    # 엄지
            [5, 6, 7, 8],    # 검지
            [9, 10, 11, 12], # 중지
            [13, 14, 15, 16], # 약지
            [17, 18, 19, 20]  # 새끼
        ]
        
        for finger in finger_connections:
            for i in range(len(finger) - 2):
                p1 = hand_landmarks.landmark[finger[i]]
                p2 = hand_landmarks.landmark[finger[i + 1]]
                p3 = hand_landmarks.landmark[finger[i + 2]]
                
                angle = self._calculate_angle(
                    (p1.x, p1.y), (p2.x, p2.y), (p3.x, p3.y)
                )
                angles.append(angle)
        
        return angles
    
    def _calculate_hand_geometry(self, hand_landmarks) -> List[float]:
        """손 기하학적 특징 계산"""
        landmarks = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
        
        # 손바닥 면적
        palm_area = self._calculate_palm_area(landmarks)
        
        # 손가락 길이 비율
        finger_ratios = self._calculate_finger_ratios(landmarks)
        
        # 손 펼침 정도
        spread_factor = self._calculate_hand_spread(landmarks)
        
        # 손목-중지 거리 (크기 정규화용)
        wrist_middle_distance = euclidean(landmarks[0], landmarks[12])
        
        return [palm_area, spread_factor, wrist_middle_distance] + finger_ratios
    
    def _extract_pose_features(self, results) -> np.ndarray:
        """향상된 포즈 특징 추출"""
        if not results.pose_landmarks:
            return np.zeros(100)
        
        features = []
        
        # 상체 주요 포인트
        upper_body_indices = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
        
        for idx in upper_body_indices:
            lm = results.pose_landmarks.landmark[idx]
            features.extend([lm.x, lm.y, lm.z, lm.visibility])
        
        # 어깨-팔꿈치-손목 각도
        shoulder_angles = self._calculate_arm_angles(results.pose_landmarks)
        
        # 몸통 기울기
        body_tilt = self._calculate_body_tilt(results.pose_landmarks)
        
        # 어깨 너비 (정규화 기준)
        shoulder_width = self._calculate_shoulder_width(results.pose_landmarks)
        
        features.extend(shoulder_angles + [body_tilt, shoulder_width])
        
        return np.array(features[:100])  # 고정 크기
    
    def _extract_face_features(self, results) -> np.ndarray:
        """얼굴 표정 특징 추출"""
        if not results.face_landmarks:
            return np.zeros(50)
        
        features = []
        
        # 주요 얼굴 포인트만 선택
        for idx in self.face_expression_landmarks:
            if idx < len(results.face_landmarks.landmark):
                lm = results.face_landmarks.landmark[idx]
                features.extend([lm.x, lm.y, lm.z])
        
        # 입 모양 분석
        mouth_features = self._analyze_mouth_shape(results.face_landmarks)
        
        # 눈썹 표정 분석
        eyebrow_features = self._analyze_eyebrow_expression(results.face_landmarks)
        
        features.extend(mouth_features + eyebrow_features)
        
        return np.array(features[:50])  # 고정 크기
    
    def _extract_motion_features(self, results) -> Dict:
        """동작 특징 추출"""
        current_frame = {
            'hands': self._get_hand_positions(results),
            'pose': self._get_pose_positions(results),
            'timestamp': len(self.motion_history)
        }
        
        self.motion_history.append(current_frame)
        
        # 최근 10프레임만 유지
        if len(self.motion_history) > 10:
            self.motion_history.pop(0)
        
        if len(self.motion_history) < 3:
            return {'velocity': [0] * 20, 'acceleration': [0] * 20, 'trajectory': [0] * 10}
        
        # 속도 계산
        velocity = self._calculate_velocity()
        
        # 가속도 계산
        acceleration = self._calculate_acceleration()
        
        # 궤적 패턴
        trajectory = self._analyze_trajectory_pattern()
        
        return {
            'velocity': velocity,
            'acceleration': acceleration,
            'trajectory': trajectory
        }
    
    def _extract_spatial_relationships(self, results) -> Dict:
        """공간적 관계 특징 추출"""
        if not (results.left_hand_landmarks or results.right_hand_landmarks or results.pose_landmarks):
            return {'hand_distance': 0, 'hand_to_body': [0] * 10, 'symmetry': 0}
        
        # 양손 간 거리
        hand_distance = self._calculate_hand_distance(results)
        
        # 손-몸 상대 위치
        hand_to_body = self._calculate_hand_body_relations(results)
        
        # 좌우 대칭성
        symmetry = self._calculate_symmetry(results)
        
        return {
            'hand_distance': hand_distance,
            'hand_to_body': hand_to_body,
            'symmetry': symmetry
        }
    
    def _extract_temporal_patterns(self, results) -> List[float]:
        """시간적 패턴 특징"""
        if len(self.motion_history) < 5:
            return [0] * 15
        
        # 주기성 분석
        periodicity = self._analyze_periodicity()
        
        # 동작 지속성
        consistency = self._analyze_motion_consistency()
        
        # 리듬 패턴
        rhythm = self._analyze_rhythm_pattern()
        
        return periodicity + consistency + rhythm
    
    def _combine_features(self, features: Dict) -> np.ndarray:
        """모든 특징을 하나의 벡터로 결합"""
        combined = []
        
        # 손 특징 (300차원)
        combined.extend(features['hand_features'])
        
        # 포즈 특징 (100차원)
        combined.extend(features['pose_features'])
        
        # 얼굴 특징 (50차원)
        combined.extend(features['face_features'])
        
        # 동작 특징 (50차원)
        motion = features['motion_features']
        combined.extend(motion['velocity'] + motion['acceleration'] + motion['trajectory'])
        
        # 공간 특징 (20차원)
        spatial = features['spatial_features']
        combined.extend([spatial['hand_distance']] + spatial['hand_to_body'] + [spatial['symmetry']])
        
        # 시간 특징 (15차원)
        combined.extend(features['temporal_features'])
        
        # 총 535차원 특징 벡터
        return np.array(combined[:535])
    
    def _calculate_feature_confidence(self, features: Dict) -> float:
        """특징 추출 신뢰도 계산"""
        confidence_factors = []
        
        # 손 랜드마크 품질
        hand_quality = np.mean([f for f in features['hand_features'] if f != 0])
        confidence_factors.append(min(hand_quality * 2, 1.0))
        
        # 동작 일관성
        motion_consistency = np.std(features['motion_features']['velocity'])
        confidence_factors.append(max(0, 1 - motion_consistency))
        
        # 공간적 안정성
        spatial_stability = 1 - abs(features['spatial_features']['symmetry'] - 0.5) * 2
        confidence_factors.append(spatial_stability)
        
        return np.mean(confidence_factors)
    
    # 헬퍼 메서드들
    def _calculate_angle(self, p1: Tuple, p2: Tuple, p3: Tuple) -> float:
        """세 점 사이의 각도 계산"""
        v1 = (p1[0] - p2[0], p1[1] - p2[1])
        v2 = (p3[0] - p2[0], p3[1] - p2[1])
        
        dot_product = v1[0] * v2[0] + v1[1] * v2[1]
        mag1 = math.sqrt(v1[0]**2 + v1[1]**2)
        mag2 = math.sqrt(v2[0]**2 + v2[1]**2)
        
        if mag1 == 0 or mag2 == 0:
            return 0
        
        cos_angle = dot_product / (mag1 * mag2)
        cos_angle = max(-1, min(1, cos_angle))
        
        return math.acos(cos_angle)
    
    def _normalize_hand_coordinates(self, hand_landmarks) -> List[float]:
        """손목 기준 좌표 정규화"""
        wrist = hand_landmarks.landmark[0]
        normalized = []
        
        for lm in hand_landmarks.landmark[1:]:  # 손목 제외
            normalized.extend([
                lm.x - wrist.x,
                lm.y - wrist.y,
                lm.z - wrist.z
            ])
        
        return normalized
    
    def _classify_hand_shape(self, results) -> str:
        """손 모양 분류"""
        # 간단한 손 모양 분류 로직
        if not (results.left_hand_landmarks or results.right_hand_landmarks):
            return "none"
        
        # 실제 구현에서는 더 정교한 분류 알고리즘 사용
        return "open"  # 임시
    
    def _classify_motion_type(self, motion_features: Dict) -> str:
        """동작 유형 분류"""
        velocity_magnitude = np.linalg.norm(motion_features['velocity'])
        
        if velocity_magnitude < 0.01:
            return "static"
        elif velocity_magnitude < 0.05:
            return "slow"
        else:
            return "dynamic"
    
    def _analyze_spatial_context(self, spatial_features: Dict) -> str:
        """공간적 맥락 분석"""
        hand_distance = spatial_features['hand_distance']
        
        if hand_distance < 0.1:
            return "close"
        elif hand_distance < 0.3:
            return "medium"
        else:
            return "wide"
    
    # 추가 헬퍼 메서드들 (간소화된 구현)
    def _calculate_palm_area(self, landmarks) -> float:
        return 0.1  # 임시 구현
    
    def _calculate_finger_ratios(self, landmarks) -> List[float]:
        return [0.2, 0.3, 0.25, 0.22, 0.18]  # 임시 구현
    
    def _calculate_hand_spread(self, landmarks) -> float:
        return 0.5  # 임시 구현
    
    def _calculate_arm_angles(self, pose_landmarks) -> List[float]:
        return [1.5, 1.2]  # 임시 구현
    
    def _calculate_body_tilt(self, pose_landmarks) -> float:
        return 0.0  # 임시 구현
    
    def _calculate_shoulder_width(self, pose_landmarks) -> float:
        return 0.3  # 임시 구현
    
    def _analyze_mouth_shape(self, face_landmarks) -> List[float]:
        return [0.1, 0.2, 0.15]  # 임시 구현
    
    def _analyze_eyebrow_expression(self, face_landmarks) -> List[float]:
        return [0.0, 0.1]  # 임시 구현
    
    def _get_hand_positions(self, results) -> List[float]:
        return [0.5, 0.5, 0.6, 0.4]  # 임시 구현
    
    def _get_pose_positions(self, results) -> List[float]:
        return [0.5, 0.5, 0.5, 0.5]  # 임시 구현
    
    def _calculate_velocity(self) -> List[float]:
        return [0.01] * 20  # 임시 구현
    
    def _calculate_acceleration(self) -> List[float]:
        return [0.001] * 20  # 임시 구현
    
    def _analyze_trajectory_pattern(self) -> List[float]:
        return [0.1] * 10  # 임시 구현
    
    def _calculate_hand_distance(self, results) -> float:
        return 0.2  # 임시 구현
    
    def _calculate_hand_body_relations(self, results) -> List[float]:
        return [0.1] * 10  # 임시 구현
    
    def _calculate_symmetry(self, results) -> float:
        return 0.5  # 임시 구현
    
    def _analyze_periodicity(self) -> List[float]:
        return [0.1] * 5  # 임시 구현
    
    def _analyze_motion_consistency(self) -> List[float]:
        return [0.2] * 5  # 임시 구현
    
    def _analyze_rhythm_pattern(self) -> List[float]:
        return [0.15] * 5  # 임시 구현