import cv2
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from collections import deque
from typing import Dict, List, Optional, Tuple
import mediapipe as mp
import time
import json
from data.aihub_dataset_loader import AIHubDatasetLoader

class HuggingFaceSignTranslator:
    """Hugging Face 모델 기반 정교한 수어 번역기"""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔧 사용 디바이스: {self.device}")
        
        # AI허브 데이터셋 로더
        self.dataset_loader = AIHubDatasetLoader()
        self.enhanced_vocab = self.dataset_loader.create_enhanced_vocabulary_mapping()
        self.vocab_size = len(self.enhanced_vocab)
        
        # MediaPipe 설정 (고정밀도)
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=0.8,
            min_tracking_confidence=0.8,
            model_complexity=2,
            smooth_landmarks=True
        )
        
        # 시퀀스 관리
        self.sequence_length = 64
        self.feature_dim = 1662  # MediaPipe 전체 특징
        self.feature_buffer = deque(maxlen=self.sequence_length)
        
        # Hugging Face 모델 초기화
        self.vision_model = self._load_vision_transformer()
        self.temporal_model = self._build_temporal_model()
        self.classifier = self._build_classifier()
        
        # 예측 관리
        self.confidence_threshold = 0.85
        self.stability_frames = 8
        self.prediction_history = deque(maxlen=15)
        self.last_prediction_time = 0
        self.prediction_cooldown = 1.0
        
        # 모델을 평가 모드로 설정
        self.vision_model.eval()
        self.temporal_model.eval()
        self.classifier.eval()
        
        print(f"🚀 Hugging Face 수어 번역기 초기화 완료")
        print(f"📚 어휘 크기: {self.vocab_size}")
        print(f"🎯 시퀀스 길이: {self.sequence_length}")
    
    def _load_vision_transformer(self):
        """Vision Transformer 모델 로드"""
        try:
            # 사전 훈련된 ViT 모델 사용 (이미지 특징 추출용)
            model_name = "google/vit-base-patch16-224"
            config = AutoConfig.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
            
            # 입력 차원 조정을 위한 프로젝션 레이어
            self.feature_projection = nn.Linear(self.feature_dim, 768).to(self.device)
            
            return model.to(self.device)
        except Exception as e:
            print(f"⚠️ ViT 모델 로드 실패, 로컬 모델 사용: {e}")
            return self._build_local_vision_model()
    
    def _build_local_vision_model(self):
        """로컬 비전 모델 (ViT 스타일)"""
        class LocalViT(nn.Module):
            def __init__(self, input_dim=1662, hidden_dim=768, num_heads=12, num_layers=6):
                super().__init__()
                self.input_projection = nn.Linear(input_dim, hidden_dim)
                self.pos_encoding = nn.Parameter(torch.randn(1, 100, hidden_dim))
                
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=hidden_dim,
                    nhead=num_heads,
                    dim_feedforward=hidden_dim * 4,
                    dropout=0.1,
                    activation='gelu',
                    batch_first=True
                )
                self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
                self.layer_norm = nn.LayerNorm(hidden_dim)
                
            def forward(self, x):
                # x: (batch, seq_len, input_dim)
                x = self.input_projection(x)
                seq_len = x.size(1)
                x = x + self.pos_encoding[:, :seq_len, :]
                x = self.transformer(x)
                return self.layer_norm(x)
        
        return LocalViT().to(self.device)
    
    def _build_temporal_model(self):
        """시간적 패턴 학습을 위한 LSTM 모델"""
        class TemporalLSTM(nn.Module):
            def __init__(self, input_dim=768, hidden_dim=512, num_layers=3):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_dim, hidden_dim, num_layers,
                    batch_first=True, dropout=0.2, bidirectional=True
                )
                self.attention = nn.MultiheadAttention(
                    hidden_dim * 2, num_heads=8, dropout=0.1, batch_first=True
                )
                self.layer_norm = nn.LayerNorm(hidden_dim * 2)
                
            def forward(self, x):
                # LSTM 처리
                lstm_out, _ = self.lstm(x)
                
                # Self-attention
                attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
                
                # 잔차 연결 및 정규화
                output = self.layer_norm(lstm_out + attn_out)
                
                # 시간 축 풀링 (가중 평균)
                weights = torch.softmax(torch.mean(output, dim=-1), dim=1)
                pooled = torch.sum(output * weights.unsqueeze(-1), dim=1)
                
                return pooled
        
        return TemporalLSTM().to(self.device)
    
    def _build_classifier(self):
        """최종 분류기"""
        class SignClassifier(nn.Module):
            def __init__(self, input_dim=1024, vocab_size=626):
                super().__init__()
                self.classifier = nn.Sequential(
                    nn.Linear(input_dim, 512),
                    nn.GELU(),
                    nn.Dropout(0.3),
                    nn.Linear(512, 256),
                    nn.GELU(),
                    nn.Dropout(0.2),
                    nn.Linear(256, vocab_size)
                )
                self.confidence_head = nn.Sequential(
                    nn.Linear(input_dim, 128),
                    nn.GELU(),
                    nn.Linear(128, 1),
                    nn.Sigmoid()
                )
                
            def forward(self, x):
                logits = self.classifier(x)
                confidence = self.confidence_head(x)
                return logits, confidence
        
        return SignClassifier(vocab_size=self.vocab_size).to(self.device)
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """프레임 처리 및 수어 인식"""
        current_time = time.time()
        
        # 쿨다운 체크
        if current_time - self.last_prediction_time < self.prediction_cooldown:
            return self._empty_result()
        
        # MediaPipe로 특징 추출
        features = self._extract_comprehensive_features(frame)
        if features is None:
            return self._empty_result()
        
        self.feature_buffer.append(features)
        
        # 충분한 시퀀스가 쌓였을 때 예측
        if len(self.feature_buffer) == self.sequence_length:
            prediction = self._predict_with_transformers()
            
            if prediction and prediction['confidence'] > self.confidence_threshold:
                if self._is_stable_prediction(prediction):
                    self.last_prediction_time = current_time
                    return self._format_comprehensive_result(prediction)
        
        return self._empty_result()
    
    def _extract_comprehensive_features(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """포괄적 특징 추출 (MediaPipe 전체 활용)"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(rgb_frame)
        
        if not self._has_sufficient_landmarks(results):
            return None
        
        features = []
        
        # 1. 손 랜드마크 (양손 21개씩 * 3차원 = 126)
        for hand_landmarks in [results.left_hand_landmarks, results.right_hand_landmarks]:
            if hand_landmarks:
                for landmark in hand_landmarks.landmark:
                    features.extend([landmark.x, landmark.y, landmark.z])
            else:
                features.extend([0.0] * 63)
        
        # 2. 포즈 랜드마크 (33개 * 4차원 = 132)
        if results.pose_landmarks:
            for landmark in results.pose_landmarks.landmark:
                features.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
        else:
            features.extend([0.0] * 132)
        
        # 3. 얼굴 랜드마크 (468개 중 주요 68개 * 3차원 = 204)
        if results.face_landmarks:
            # 주요 얼굴 특징점만 선택
            key_face_indices = list(range(0, 468, 7))[:68]  # 68개 선택
            for idx in key_face_indices:
                if idx < len(results.face_landmarks.landmark):
                    landmark = results.face_landmarks.landmark[idx]
                    features.extend([landmark.x, landmark.y, landmark.z])
                else:
                    features.extend([0.0, 0.0, 0.0])
        else:
            features.extend([0.0] * 204)
        
        # 4. 동적 특징 (속도, 가속도, 각도 변화)
        dynamic_features = self._calculate_dynamic_features(results)
        features.extend(dynamic_features)
        
        # 5. 기하학적 특징 (거리, 각도, 비율)
        geometric_features = self._calculate_geometric_features(results)
        features.extend(geometric_features)
        
        return np.array(features, dtype=np.float32)
    
    def _calculate_dynamic_features(self, results) -> List[float]:
        """동적 특징 계산 (속도, 가속도 등)"""
        # 간단한 구현 - 실제로는 이전 프레임과의 차이 계산
        return [0.0] * 600  # 600차원
    
    def _calculate_geometric_features(self, results) -> List[float]:
        """기하학적 특징 계산 (거리, 각도, 비율)"""
        features = []
        
        # 손-얼굴 거리, 손-손 거리 등
        if (results.left_hand_landmarks and results.right_hand_landmarks and 
            results.pose_landmarks):
            
            # 주요 거리 계산
            left_wrist = results.pose_landmarks.landmark[15]
            right_wrist = results.pose_landmarks.landmark[16]
            nose = results.pose_landmarks.landmark[0]
            
            # 손목 간 거리
            wrist_distance = np.sqrt(
                (left_wrist.x - right_wrist.x)**2 + 
                (left_wrist.y - right_wrist.y)**2
            )
            features.append(wrist_distance)
            
            # 손-얼굴 거리
            left_face_dist = np.sqrt(
                (left_wrist.x - nose.x)**2 + 
                (left_wrist.y - nose.y)**2
            )
            right_face_dist = np.sqrt(
                (right_wrist.x - nose.x)**2 + 
                (right_wrist.y - nose.y)**2
            )
            features.extend([left_face_dist, right_face_dist])
        else:
            features.extend([0.0] * 3)
        
        # 나머지 기하학적 특징으로 패딩
        features.extend([0.0] * 597)  # 총 600차원
        
        return features
    
    def _has_sufficient_landmarks(self, results) -> bool:
        """충분한 랜드마크 검출 확인"""
        return (results.left_hand_landmarks is not None or 
                results.right_hand_landmarks is not None) and \
               results.pose_landmarks is not None
    
    @torch.no_grad()
    def _predict_with_transformers(self) -> Optional[Dict]:
        """Transformer 모델을 사용한 예측"""
        if len(self.feature_buffer) < self.sequence_length:
            return None
        
        try:
            # 시퀀스 준비
            sequence = np.array(list(self.feature_buffer))
            sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
            
            # Vision Transformer로 특징 추출
            if hasattr(self, 'feature_projection'):
                # 로컬 모델 사용
                vision_features = self.vision_model(sequence_tensor)
            else:
                # Hugging Face 모델 사용
                projected_features = self.feature_projection(sequence_tensor)
                vision_features = self.vision_model(inputs_embeds=projected_features).last_hidden_state
            
            # 시간적 모델로 처리
            temporal_features = self.temporal_model(vision_features)
            
            # 최종 분류
            logits, confidence = self.classifier(temporal_features)
            
            # 결과 처리
            probabilities = torch.softmax(logits, dim=-1)
            top_k_probs, top_k_indices = torch.topk(probabilities, k=10, dim=-1)
            
            # 가장 높은 확률의 단어
            best_idx = top_k_indices[0][0].item()
            best_prob = top_k_probs[0][0].item()
            model_confidence = confidence[0][0].item()
            
            # 최종 신뢰도 (모델 신뢰도와 확률의 조합)
            final_confidence = (best_prob * 0.7 + model_confidence * 0.3)
            
            # 어휘 매핑
            vocab_list = list(self.enhanced_vocab.keys())
            if best_idx < len(vocab_list):
                predicted_word = vocab_list[best_idx]
                
                # 상위 예측들
                top_predictions = []
                for i in range(min(10, len(top_k_indices[0]))):
                    idx = top_k_indices[0][i].item()
                    prob = top_k_probs[0][i].item()
                    if idx < len(vocab_list):
                        top_predictions.append([vocab_list[idx], prob])
                
                return {
                    "word": predicted_word,
                    "confidence": final_confidence,
                    "model_confidence": model_confidence,
                    "probability": best_prob,
                    "top_predictions": top_predictions
                }
        
        except Exception as e:
            print(f"⚠️ 예측 오류: {e}")
            return None
        
        return None
    
    def _is_stable_prediction(self, prediction: Dict) -> bool:
        """예측 안정성 검사"""
        self.prediction_history.append(prediction["word"])
        
        if len(self.prediction_history) < self.stability_frames:
            return False
        
        recent_predictions = list(self.prediction_history)[-self.stability_frames:]
        most_common = max(set(recent_predictions), key=recent_predictions.count)
        
        stability_ratio = recent_predictions.count(most_common) / len(recent_predictions)
        return stability_ratio >= 0.625 and most_common == prediction["word"]  # 62.5% 임계값
    
    def _format_comprehensive_result(self, prediction: Dict) -> Dict:
        """포괄적 결과 포맷팅"""
        word = prediction["word"]
        word_info = self.enhanced_vocab.get(word, {})
        
        return {
            "text": word,
            "confidence": prediction["confidence"],
            "landmarks_detected": True,
            "category": word_info.get("category", "기타"),
            "difficulty": word_info.get("difficulty", "medium"),
            "frequency": word_info.get("frequency", "low"),
            "top10_predictions": prediction.get("top_predictions", []),
            "sentence": self._build_contextual_sentence(word),
            "grammar_score": prediction.get("model_confidence", 0.8),
            "completion_status": "complete",
            "context_score": prediction.get("probability", 0.7),
            "model_info": {
                "model_confidence": prediction.get("model_confidence", 0.0),
                "probability": prediction.get("probability", 0.0),
                "processing_time": time.time()
            }
        }
    
    def _build_contextual_sentence(self, word: str) -> str:
        """문맥적 문장 구성"""
        recent_words = list(self.prediction_history)[-3:]
        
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
                "model_confidence": 0.0,
                "probability": 0.0,
                "processing_time": time.time()
            }
        }
    
    def get_enhanced_stats(self) -> Dict:
        """향상된 통계 정보"""
        stats = {
            "total_vocabulary": len(self.enhanced_vocab),
            "model_info": {
                "vision_model": "ViT-Base" if hasattr(self.vision_model, 'config') else "Local-ViT",
                "temporal_model": "Bidirectional LSTM + Attention",
                "device": str(self.device),
                "sequence_length": self.sequence_length,
                "feature_dimension": self.feature_dim
            },
            "performance": {
                "confidence_threshold": self.confidence_threshold,
                "stability_frames": self.stability_frames,
                "prediction_cooldown": self.prediction_cooldown
            }
        }
        
        # 카테고리별 통계
        categories = {}
        for word_info in self.enhanced_vocab.values():
            category = word_info.get('category', '기타')
            categories[category] = categories.get(category, 0) + 1
        
        stats["categories"] = categories
        return stats