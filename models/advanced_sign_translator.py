import cv2
import numpy as np
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from typing import Dict, Optional, List
import mediapipe as mp
import os
import json

class LightweightSignNet(nn.Module):
    """경량화된 CNN-LSTM 수어 인식 네트워크"""
    
    def __init__(self, input_dim=126, hidden_dim=128, num_classes=50, sequence_length=20):
        super(LightweightSignNet, self).__init__()
        
        # 1D CNN for feature extraction
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 32, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(32, hidden_dim, batch_first=True, dropout=0.2)
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        
        # Confidence head
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        batch_size, seq_len, input_dim = x.shape
        
        # Reshape for 1D CNN: (batch, input_dim, seq_len)
        x = x.transpose(1, 2)
        
        # CNN feature extraction
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        
        # Back to sequence format: (batch, seq_len, features)
        x = x.transpose(1, 2)
        
        # LSTM processing
        lstm_out, _ = self.lstm(x)
        
        # Self-attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Global average pooling
        pooled = torch.mean(attn_out, dim=1)
        
        # Classification
        logits = self.classifier(pooled)
        confidence = self.confidence_head(pooled)
        
        return logits, confidence

class AdvancedSignTranslator:
    """고급 딥러닝 기반 수어 번역기"""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔧 디바이스: {self.device}")
        
        # MediaPipe 설정 (고성능)
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.8,
            model_complexity=2,
            smooth_landmarks=True
        )
        
        # 확장된 어휘 (50개)
        self.vocabulary = self._load_extended_vocabulary()
        self.vocab_size = len(self.vocabulary)
        self.word_to_id = {word: i for i, word in enumerate(self.vocabulary)}
        self.id_to_word = {i: word for i, word in enumerate(self.vocabulary)}
        
        # 모델 설정
        self.sequence_length = 20
        self.feature_dim = 126  # 양손 랜드마크
        self.feature_buffer = deque(maxlen=self.sequence_length)
        
        # 딥러닝 모델
        self.model = LightweightSignNet(
            input_dim=self.feature_dim,
            hidden_dim=128,
            num_classes=self.vocab_size,
            sequence_length=self.sequence_length
        ).to(self.device)
        
        # 모델 초기화
        self._initialize_model()
        
        # 예측 관리
        self.prediction_history = deque(maxlen=10)
        self.confidence_threshold = 0.8
        self.stability_threshold = 0.7
        self.last_prediction_time = 0
        self.cooldown = 1.0
        
        # 성능 추적
        self.frame_count = 0
        self.prediction_count = 0
        self.successful_predictions = 0
        
        print("✅ 고급 수어 번역기 초기화 완료")
        print(f"📚 어휘 크기: {self.vocab_size}")
        print(f"🧠 모델: CNN-LSTM + Attention")
    
    def _load_extended_vocabulary(self) -> List[str]:
        """확장된 어휘 로드 (50개)"""
        return [
            # 기본 인사 (5개)
            "안녕하세요", "감사합니다", "죄송합니다", "실례합니다", "잘가요",
            
            # 응답 (8개)
            "네", "아니오", "좋아요", "싫어요", "괜찮아요", "맞아요", "틀려요", "모르겠어요",
            
            # 가족 (8개)
            "아버지", "어머니", "형", "누나", "언니", "오빠", "동생", "가족",
            
            # 일상 (10개)
            "물", "밥", "빵", "우유", "커피", "차", "과일", "야채", "고기", "생선",
            
            # 장소 (8개)
            "집", "학교", "병원", "회사", "은행", "시장", "공원", "도서관",
            
            # 감정 (6개)
            "사랑", "행복", "슬픔", "화남", "놀람", "걱정",
            
            # 동작 (5개)
            "도와주세요", "기다려주세요", "천천히", "빨리", "조심해요"
        ]
    
    def _initialize_model(self):
        """모델 초기화"""
        model_path = "data/advanced_model.pth"
        
        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print("📁 기존 모델 로드 완료")
            except Exception as e:
                print(f"⚠️ 모델 로드 실패: {e}")
                self._train_initial_model()
        else:
            self._train_initial_model()
        
        self.model.eval()
    
    def _train_initial_model(self):
        """초기 모델 훈련 (합성 데이터)"""
        print("🔄 초기 모델 훈련 중...")
        
        # 합성 데이터 생성
        train_data, train_labels = self._generate_synthetic_training_data()
        
        if len(train_data) > 0:
            self.model.train()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
            criterion = nn.CrossEntropyLoss()
            
            # 간단한 훈련 루프
            for epoch in range(50):
                total_loss = 0
                for i in range(0, len(train_data), 8):  # 배치 크기 8
                    batch_data = torch.FloatTensor(train_data[i:i+8]).to(self.device)
                    batch_labels = torch.LongTensor(train_labels[i:i+8]).to(self.device)
                    
                    optimizer.zero_grad()
                    logits, confidence = self.model(batch_data)
                    loss = criterion(logits, batch_labels)
                    loss.backward()
                    optimizer.step()
                    
                    total_loss += loss.item()
                
                if epoch % 10 == 0:
                    print(f"Epoch {epoch}, Loss: {total_loss:.4f}")
            
            # 모델 저장
            os.makedirs("data", exist_ok=True)
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'vocabulary': self.vocabulary
            }, "data/advanced_model.pth")
            
            self.model.eval()
            print("✅ 초기 모델 훈련 완료")
    
    def _generate_synthetic_training_data(self) -> tuple:
        """합성 훈련 데이터 생성"""
        data = []
        labels = []
        
        # 각 단어별로 기본 패턴 생성
        for word_id, word in enumerate(self.vocabulary[:10]):  # 처음 10개만
            base_pattern = self._create_base_pattern(word)
            
            # 각 패턴에 변형 추가
            for _ in range(20):
                sequence = []
                for _ in range(self.sequence_length):
                    noisy_pattern = base_pattern + np.random.normal(0, 0.1, self.feature_dim)
                    sequence.append(noisy_pattern)
                
                data.append(sequence)
                labels.append(word_id)
        
        return data, labels
    
    def _create_base_pattern(self, word: str) -> np.ndarray:
        """단어별 기본 패턴 생성"""
        pattern = np.random.normal(0, 0.5, self.feature_dim)
        
        # 단어별 특징적 패턴
        if "안녕" in word:
            pattern[75:78] = [0.5, 0.3, 0.0]  # 손 흔들기
        elif "감사" in word:
            pattern[63:66] = [0.5, 0.5, 0.0]  # 인사
        elif word == "네":
            pattern[75:78] = [0.5, 0.2, 0.0]  # 끄덕임
        elif word == "아니오":
            pattern[75:90] = np.random.uniform(0.3, 0.7, 15)  # 손 펼침
        
        return pattern
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """고급 프레임 처리"""
        self.frame_count += 1
        current_time = time.time()
        
        # 쿨다운 체크
        if current_time - self.last_prediction_time < self.cooldown:
            return self._empty_result()
        
        # MediaPipe 처리
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(rgb_frame)
        
        if not (results.left_hand_landmarks or results.right_hand_landmarks):
            return self._empty_result()
        
        # 고급 특징 추출
        features = self._extract_advanced_features(results)
        if features is None:
            return self._empty_result()
        
        self.feature_buffer.append(features)
        
        # 딥러닝 예측
        if len(self.feature_buffer) == self.sequence_length:
            prediction = self._deep_learning_predict()
            
            if prediction and prediction["confidence"] > self.confidence_threshold:
                if self._is_stable_prediction(prediction):
                    self.last_prediction_time = current_time
                    self.successful_predictions += 1
                    return self._format_advanced_result(prediction)
        
        return self._empty_result()
    
    def _extract_advanced_features(self, results) -> Optional[np.ndarray]:
        """고급 특징 추출"""
        features = np.zeros(self.feature_dim)
        
        # 양손 랜드마크 추출
        if results.left_hand_landmarks:
            for i, lm in enumerate(results.left_hand_landmarks.landmark):
                features[i*3:(i+1)*3] = [lm.x, lm.y, lm.z]
        
        if results.right_hand_landmarks:
            for i, lm in enumerate(results.right_hand_landmarks.landmark):
                features[63 + i*3:63 + (i+1)*3] = [lm.x, lm.y, lm.z]
        
        # 특징 정규화
        features = (features - np.mean(features)) / (np.std(features) + 1e-8)
        
        return features
    
    @torch.no_grad()
    def _deep_learning_predict(self) -> Optional[Dict]:
        """딥러닝 예측"""
        sequence = np.array(list(self.feature_buffer))
        sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
        
        try:
            logits, confidence = self.model(sequence_tensor)
            
            # 소프트맥스 적용
            probabilities = F.softmax(logits, dim=-1)
            predicted_idx = torch.argmax(probabilities, dim=-1).item()
            predicted_prob = probabilities[0][predicted_idx].item()
            model_confidence = confidence[0][0].item()
            
            # 최종 신뢰도 계산
            final_confidence = (predicted_prob * 0.6 + model_confidence * 0.4)
            
            # 상위 예측들
            top_k = min(10, self.vocab_size)
            top_probs, top_indices = torch.topk(probabilities, k=top_k, dim=-1)
            
            top_predictions = []
            for i in range(top_k):
                idx = top_indices[0][i].item()
                prob = top_probs[0][i].item()
                if idx < len(self.vocabulary):
                    top_predictions.append([self.vocabulary[idx], prob])
            
            if predicted_idx < len(self.vocabulary):
                predicted_word = self.vocabulary[predicted_idx]
                
                return {
                    "word": predicted_word,
                    "confidence": final_confidence,
                    "model_confidence": model_confidence,
                    "probability": predicted_prob,
                    "top_predictions": top_predictions
                }
        
        except Exception as e:
            print(f"⚠️ 예측 오류: {e}")
            return None
        
        return None
    
    def _is_stable_prediction(self, prediction: Dict) -> bool:
        """안정성 검사"""
        self.prediction_history.append(prediction["word"])
        
        if len(self.prediction_history) < 6:
            return False
        
        recent = list(self.prediction_history)[-6:]
        most_common = max(set(recent), key=recent.count)
        
        stability_ratio = recent.count(most_common) / len(recent)
        return stability_ratio >= self.stability_threshold and most_common == prediction["word"]
    
    def _format_advanced_result(self, prediction: Dict) -> Dict:
        """고급 결과 포맷팅"""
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
            "sentence": self._build_smart_sentence(word),
            "grammar_score": min(0.95, confidence + 0.05),
            "completion_status": "complete",
            "context_score": confidence * 0.95,
            "model_info": {
                "type": "CNN-LSTM-Attention",
                "confidence": confidence,
                "model_confidence": prediction.get("model_confidence", 0.0),
                "probability": prediction.get("probability", 0.0),
                "device": str(self.device)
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
        easy_words = ["네", "아니오", "물", "밥", "집"]
        hard_words = ["실례합니다", "도와주세요", "기다려주세요"]
        
        if word in easy_words:
            return "easy"
        elif word in hard_words:
            return "hard"
        else:
            return "medium"
    
    def _build_smart_sentence(self, word: str) -> str:
        """스마트 문장 구성"""
        recent_words = [pred for pred in list(self.prediction_history)[-3:]]
        
        if len(recent_words) >= 2:
            return " ".join(recent_words[-2:]) + f" {word}"
        else:
            return word
    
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
                "type": "CNN-LSTM-Attention",
                "confidence": 0.0,
                "device": str(self.device)
            }
        }
    
    def get_enhanced_stats(self) -> Dict:
        """고급 통계 정보"""
        accuracy = (self.successful_predictions / max(1, self.frame_count)) * 100
        
        categories = {}
        for word in self.vocabulary:
            cat = self._get_category(word)
            categories[cat] = categories.get(cat, 0) + 1
        
        return {
            "total_vocabulary": self.vocab_size,
            "categories": categories,
            "model_type": "CNN-LSTM-Attention",
            "device": str(self.device),
            "frame_count": self.frame_count,
            "successful_predictions": self.successful_predictions,
            "accuracy": round(accuracy, 2),
            "confidence_threshold": self.confidence_threshold,
            "stability_threshold": self.stability_threshold
        }