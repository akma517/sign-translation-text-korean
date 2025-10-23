import cv2
import numpy as np
import time
from collections import deque
from typing import Dict, Optional, List, Tuple
import mediapipe as mp
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pickle
import os

class MLSignTranslator:
    """머신러닝 기반 수어 번역기"""
    
    def __init__(self):
        # MediaPipe 설정
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            model_complexity=1
        )
        
        # 확장된 수어 목록 (20개)
        self.sign_vocabulary = [
            "안녕하세요", "감사합니다", "네", "아니오", "좋아요", "싫어요",
            "물", "밥", "집", "학교", "병원", "회사", "친구", "가족",
            "사랑", "행복", "미안해요", "도와주세요", "괜찮아요", "잘가요"
        ]
        
        # 특징 추출 설정
        self.feature_dim = 126  # 손 랜드마크 21*3*2 = 126
        self.sequence_length = 15
        self.feature_buffer = deque(maxlen=self.sequence_length)
        
        # ML 모델
        self.classifier = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
        # 훈련 데이터 수집
        self.training_data = []
        self.training_labels = []
        self.current_label = None
        self.collect_mode = False
        
        # 예측 관리
        self.prediction_history = deque(maxlen=7)
        self.confidence_threshold = 0.75
        self.stability_threshold = 0.6
        self.last_prediction_time = 0
        self.cooldown = 1.5
        
        # 모델 초기화
        self._initialize_model()
        
        print("✅ ML 수어 번역기 초기화 완료")
        print(f"📚 어휘 크기: {len(self.sign_vocabulary)}")
        print(f"🤖 모델 상태: {'훈련됨' if self.is_trained else '미훈련'}")
    
    def _initialize_model(self):
        """모델 초기화 또는 로드"""
        model_path = "data/sign_model.pkl"
        scaler_path = "data/sign_scaler.pkl"
        
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            try:
                with open(model_path, 'rb') as f:
                    self.classifier = pickle.load(f)
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                self.is_trained = True
                print("📁 기존 모델 로드 완료")
            except:
                self._create_new_model()
        else:
            self._create_new_model()
    
    def _create_new_model(self):
        """새 모델 생성"""
        self.classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        # 기본 훈련 데이터 생성 (시뮬레이션)
        self._generate_synthetic_data()
        
        if len(self.training_data) > 0:
            self._train_model()
    
    def _generate_synthetic_data(self):
        """합성 훈련 데이터 생성"""
        print("🔄 합성 데이터 생성 중...")
        
        # 각 수어별로 기본 패턴 생성
        patterns = {
            "안녕하세요": self._generate_wave_pattern(),
            "감사합니다": self._generate_bow_pattern(),
            "네": self._generate_nod_pattern(),
            "아니오": self._generate_shake_pattern(),
            "좋아요": self._generate_thumbs_up_pattern(),
            "싫어요": self._generate_thumbs_down_pattern(),
        }
        
        # 각 패턴에 노이즈 추가하여 다양성 확보
        for label, base_pattern in patterns.items():
            for _ in range(20):  # 각 패턴당 20개 샘플
                noisy_pattern = self._add_noise(base_pattern)
                self.training_data.append(noisy_pattern)
                self.training_labels.append(label)
        
        print(f"✅ 합성 데이터 생성 완료: {len(self.training_data)}개 샘플")
    
    def _generate_wave_pattern(self) -> np.ndarray:
        """손 흔들기 패턴"""
        pattern = np.zeros(self.feature_dim)
        # 오른손 기본 위치 (손가락 펼침)
        pattern[63:66] = [0.5, 0.3, 0.0]  # 손목
        pattern[75:78] = [0.4, 0.2, 0.0]  # 검지 끝
        pattern[87:90] = [0.6, 0.2, 0.0]  # 중지 끝
        return pattern
    
    def _generate_bow_pattern(self) -> np.ndarray:
        """인사 패턴"""
        pattern = np.zeros(self.feature_dim)
        # 주먹 쥔 상태
        pattern[63:66] = [0.5, 0.5, 0.0]  # 손목
        pattern[75:78] = [0.5, 0.4, 0.0]  # 접힌 검지
        return pattern
    
    def _generate_nod_pattern(self) -> np.ndarray:
        """끄덕임 패턴"""
        pattern = np.zeros(self.feature_dim)
        pattern[63:66] = [0.5, 0.3, 0.0]  # 손목
        pattern[75:78] = [0.5, 0.2, 0.0]  # 검지만 펼침
        return pattern
    
    def _generate_shake_pattern(self) -> np.ndarray:
        """좌우 흔들기 패턴"""
        pattern = np.zeros(self.feature_dim)
        pattern[63:66] = [0.5, 0.3, 0.0]  # 손목
        # 모든 손가락 펼침
        for i in range(5):
            start_idx = 75 + i * 12
            pattern[start_idx:start_idx+3] = [0.4 + i*0.05, 0.2, 0.0]
        return pattern
    
    def _generate_thumbs_up_pattern(self) -> np.ndarray:
        """엄지 올리기 패턴"""
        pattern = np.zeros(self.feature_dim)
        pattern[63:66] = [0.5, 0.4, 0.0]  # 손목
        pattern[66:69] = [0.5, 0.3, 0.0]  # 엄지만 펼침
        return pattern
    
    def _generate_thumbs_down_pattern(self) -> np.ndarray:
        """엄지 내리기 패턴"""
        pattern = np.zeros(self.feature_dim)
        pattern[63:66] = [0.5, 0.4, 0.0]  # 손목
        pattern[66:69] = [0.5, 0.5, 0.0]  # 엄지 아래로
        return pattern
    
    def _add_noise(self, pattern: np.ndarray, noise_level: float = 0.05) -> np.ndarray:
        """패턴에 노이즈 추가"""
        noise = np.random.normal(0, noise_level, pattern.shape)
        return pattern + noise
    
    def _train_model(self):
        """모델 훈련"""
        if len(self.training_data) < 10:
            print("⚠️ 훈련 데이터 부족")
            return
        
        print("🔄 모델 훈련 중...")
        
        X = np.array(self.training_data)
        y = np.array(self.training_labels)
        
        # 데이터 정규화
        X_scaled = self.scaler.fit_transform(X)
        
        # 모델 훈련
        self.classifier.fit(X_scaled, y)
        self.is_trained = True
        
        # 모델 저장
        os.makedirs("data", exist_ok=True)
        with open("data/sign_model.pkl", 'wb') as f:
            pickle.dump(self.classifier, f)
        with open("data/sign_scaler.pkl", 'wb') as f:
            pickle.dump(self.scaler, f)
        
        print("✅ 모델 훈련 및 저장 완료")
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """프레임 처리"""
        current_time = time.time()
        
        # 쿨다운 체크
        if current_time - self.last_prediction_time < self.cooldown:
            return self._empty_result()
        
        # MediaPipe 처리
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(rgb_frame)
        
        if not (results.left_hand_landmarks or results.right_hand_landmarks):
            return self._empty_result()
        
        # 특징 추출
        features = self._extract_ml_features(results)
        if features is None:
            return self._empty_result()
        
        self.feature_buffer.append(features)
        
        # 충분한 시퀀스가 쌓였을 때 예측
        if len(self.feature_buffer) == self.sequence_length and self.is_trained:
            prediction = self._ml_predict()
            
            if prediction:
                confidence = prediction["confidence"]
                if confidence > self.confidence_threshold:
                    # 안정성 검사
                    if self._is_stable_ml_prediction(prediction):
                        self.last_prediction_time = current_time
                        return self._format_ml_result(prediction)
        
        return self._empty_result()
    
    def _extract_ml_features(self, results) -> Optional[np.ndarray]:
        """ML용 특징 추출"""
        features = np.zeros(self.feature_dim)
        
        # 왼손 특징 (63차원)
        if results.left_hand_landmarks:
            for i, lm in enumerate(results.left_hand_landmarks.landmark):
                features[i*3:(i+1)*3] = [lm.x, lm.y, lm.z]
        
        # 오른손 특징 (63차원)
        if results.right_hand_landmarks:
            for i, lm in enumerate(results.right_hand_landmarks.landmark):
                features[63 + i*3:63 + (i+1)*3] = [lm.x, lm.y, lm.z]
        
        return features
    
    def _ml_predict(self) -> Optional[Dict]:
        """ML 모델 예측"""
        if not self.is_trained:
            return None
        
        # 시퀀스 평균 특징 계산
        sequence_features = np.array(list(self.feature_buffer))
        avg_features = np.mean(sequence_features, axis=0).reshape(1, -1)
        
        # 정규화
        scaled_features = self.scaler.transform(avg_features)
        
        # 예측
        probabilities = self.classifier.predict_proba(scaled_features)[0]
        predicted_idx = np.argmax(probabilities)
        confidence = probabilities[predicted_idx]
        
        # 상위 예측들
        top_indices = np.argsort(probabilities)[::-1][:5]
        top_predictions = []
        
        for idx in top_indices:
            if idx < len(self.sign_vocabulary):
                sign_name = self.sign_vocabulary[idx]
                prob = probabilities[idx]
                top_predictions.append([sign_name, prob])
        
        if predicted_idx < len(self.sign_vocabulary):
            predicted_sign = self.sign_vocabulary[predicted_idx]
            
            return {
                "sign": predicted_sign,
                "confidence": confidence,
                "top_predictions": top_predictions
            }
        
        return None
    
    def _is_stable_ml_prediction(self, prediction: Dict) -> bool:
        """ML 예측 안정성 검사"""
        self.prediction_history.append(prediction["sign"])
        
        if len(self.prediction_history) < 5:
            return False
        
        recent_predictions = list(self.prediction_history)[-5:]
        most_common = max(set(recent_predictions), key=recent_predictions.count)
        
        stability_ratio = recent_predictions.count(most_common) / len(recent_predictions)
        return stability_ratio >= self.stability_threshold and most_common == prediction["sign"]
    
    def _format_ml_result(self, prediction: Dict) -> Dict:
        """ML 결과 포맷팅"""
        sign_name = prediction["sign"]
        confidence = prediction["confidence"]
        
        return {
            "text": sign_name,
            "confidence": confidence,
            "landmarks_detected": True,
            "category": self._get_category(sign_name),
            "difficulty": "medium",
            "frequency": "high" if confidence > 0.8 else "medium",
            "top10_predictions": prediction.get("top_predictions", []),
            "sentence": sign_name,
            "grammar_score": min(0.95, confidence + 0.1),
            "completion_status": "complete",
            "context_score": confidence * 0.9,
            "model_info": {
                "type": "RandomForest",
                "confidence": confidence,
                "trained": self.is_trained
            }
        }
    
    def _get_category(self, sign_name: str) -> str:
        """카테고리 분류"""
        categories = {
            "인사": ["안녕하세요", "감사합니다", "잘가요"],
            "응답": ["네", "아니오", "좋아요", "싫어요", "괜찮아요"],
            "일상": ["물", "밥"],
            "장소": ["집", "학교", "병원", "회사"],
            "관계": ["친구", "가족"],
            "감정": ["사랑", "행복", "미안해요"],
            "도움": ["도와주세요"]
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
            "context_score": 0.0,
            "model_info": {
                "type": "RandomForest",
                "confidence": 0.0,
                "trained": self.is_trained
            }
        }
    
    def get_enhanced_stats(self) -> Dict:
        """통계 정보"""
        categories = {}
        for sign in self.sign_vocabulary:
            cat = self._get_category(sign)
            categories[cat] = categories.get(cat, 0) + 1
        
        return {
            "total_vocabulary": len(self.sign_vocabulary),
            "categories": categories,
            "model_trained": self.is_trained,
            "training_samples": len(self.training_data),
            "confidence_threshold": self.confidence_threshold,
            "model_type": "RandomForest + MediaPipe"
        }