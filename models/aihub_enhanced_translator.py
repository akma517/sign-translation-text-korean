import cv2
import numpy as np
import json
import os
from collections import deque
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
import mediapipe as mp
from data.aihub_dataset_loader import AIHubDatasetLoader

class AIHubEnhancedTranslator:
    """AI허브 데이터셋 기반 강화된 한국수어 번역기"""
    
    def __init__(self, sequence_length: int = 60):
        # AI허브 데이터셋 로더
        self.dataset_loader = AIHubDatasetLoader()
        self.enhanced_vocab = self.dataset_loader.create_enhanced_vocabulary_mapping()
        
        # MediaPipe 설정 (AI허브 데이터 특성에 맞게 최적화)
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=0.8,
            min_tracking_confidence=0.8,
            model_complexity=2,
            smooth_landmarks=True
        )
        
        # 시퀀스 관리 (AI허브 데이터 길이에 맞춤)
        self.sequence_length = sequence_length
        self.feature_buffer = deque(maxlen=sequence_length)
        self.confidence_history = deque(maxlen=20)
        
        # 어휘 매핑
        self.word_to_id = {word: info['id'] for word, info in self.enhanced_vocab.items()}
        self.id_to_word = {info['id']: word for word, info in self.enhanced_vocab.items()}
        self.category_weights = self._calculate_category_weights()
        
        # AI허브 특화 모델
        self.model = self._build_aihub_model()
        self.feature_extractor = AIHubFeatureExtractor()
        
        # 문맥 인식 시스템 (AI허브 문법 패턴 기반)
        self.grammar_analyzer = AIHubGrammarAnalyzer(self.enhanced_vocab)
        self.sentence_composer = AIHubSentenceComposer(self.enhanced_vocab)
        
        # 성능 최적화 파라미터
        self.confidence_threshold = 0.85
        self.stability_frames = 8
        self.context_window = 15
        
        # 예측 히스토리
        self.prediction_history = deque(maxlen=30)
        self.word_sequence = deque(maxlen=15)
        self.current_sentence = []
        
        print(f"🚀 AI허브 강화 번역기 초기화 완료")
        print(f"📚 총 어휘: {len(self.enhanced_vocab)}개")
        print(f"🏷️ 카테고리: {len(set(info['category'] for info in self.enhanced_vocab.values()))}개")
    
    def _calculate_category_weights(self) -> Dict[str, float]:
        """카테고리별 가중치 계산"""
        category_counts = {}
        for info in self.enhanced_vocab.values():
            category = info['category']
            category_counts[category] = category_counts.get(category, 0) + 1
        
        total_words = len(self.enhanced_vocab)
        weights = {}
        for category, count in category_counts.items():
            # 빈도가 낮은 카테고리에 더 높은 가중치
            weights[category] = 1.0 / (count / total_words)
        
        return weights
    
    def _build_aihub_model(self) -> nn.Module:
        """AI허브 데이터 특성에 최적화된 모델"""
        class AIHubTransformerLSTM(nn.Module):
            def __init__(self, input_size, vocab_size, hidden_size=512, num_layers=4):
                super(AIHubTransformerLSTM, self).__init__()
                
                # 입력 임베딩 및 정규화
                self.input_projection = nn.Linear(input_size, hidden_size)
                self.input_norm = nn.LayerNorm(hidden_size)
                self.dropout = nn.Dropout(0.3)
                
                # 위치 인코딩
                self.pos_encoding = PositionalEncoding(hidden_size, max_len=60)
                
                # Transformer 인코더
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=16,
                    dim_feedforward=2048,
                    dropout=0.3,
                    activation='gelu',
                    batch_first=True
                )
                self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=6)
                
                # 양방향 LSTM
                self.lstm = nn.LSTM(
                    hidden_size, hidden_size // 2, num_layers,
                    batch_first=True, dropout=0.3, bidirectional=True
                )
                
                # 어텐션 메커니즘
                self.attention = nn.MultiheadAttention(
                    hidden_size, num_heads=16, dropout=0.3, batch_first=True
                )
                
                # 분류 헤드 (다중 출력)
                self.word_classifier = nn.Sequential(
                    nn.Linear(hidden_size * 2, 1024),
                    nn.GELU(),
                    nn.Dropout(0.4),
                    nn.Linear(1024, 512),
                    nn.GELU(),
                    nn.Dropout(0.3),
                    nn.Linear(512, vocab_size)
                )
                
                # 신뢰도 예측
                self.confidence_head = nn.Sequential(
                    nn.Linear(hidden_size * 2, 256),
                    nn.GELU(),
                    nn.Linear(256, 1),
                    nn.Sigmoid()
                )
                
                # 카테고리 예측
                self.category_head = nn.Sequential(
                    nn.Linear(hidden_size * 2, 128),
                    nn.GELU(),
                    nn.Linear(128, 13)  # 카테고리 수
                )
                
            def forward(self, x, mask=None):
                batch_size, seq_len, _ = x.shape
                
                # 입력 투영 및 정규화
                x = self.input_projection(x)
                x = self.input_norm(x)
                x = self.dropout(x)
                
                # 위치 인코딩
                x = self.pos_encoding(x)
                
                # Transformer 인코딩
                if mask is not None:
                    transformer_out = self.transformer(x, src_key_padding_mask=mask)
                else:
                    transformer_out = self.transformer(x)
                
                # LSTM 처리
                lstm_out, _ = self.lstm(transformer_out)
                
                # 셀프 어텐션
                attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
                
                # 시간 축 풀링 (가중 평균)
                weights = torch.softmax(torch.mean(attn_out, dim=-1), dim=1)
                pooled = torch.sum(attn_out * weights.unsqueeze(-1), dim=1)
                
                # 최종 특징 결합
                final_features = torch.cat([pooled, torch.mean(lstm_out, dim=1)], dim=-1)
                
                # 다중 출력
                word_logits = self.word_classifier(final_features)
                confidence = self.confidence_head(final_features)
                category_logits = self.category_head(final_features)
                
                return word_logits, confidence, category_logits
        
        return AIHubTransformerLSTM(
            input_size=612,  # AI허브 특화 특징 차원
            vocab_size=len(self.enhanced_vocab),
            hidden_size=512
        )
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """AI허브 최적화된 프레임 처리"""
        # AI허브 특화 특징 추출
        features = self.feature_extractor.extract_aihub_features(frame)
        
        if features is None:
            return self._empty_result()
        
        # 특징 버퍼 관리
        self.feature_buffer.append(features)
        
        if len(self.feature_buffer) == self.sequence_length:
            # 모델 예측
            prediction = self._predict_with_aihub_model()
            
            # 문법 분석 및 문장 구성
            if prediction['confidence'] > self.confidence_threshold:
                enhanced_result = self._enhance_prediction_with_grammar(prediction)
                
                # 안정성 검사
                if self._stability_check(enhanced_result):
                    # 문장 구성
                    sentence_result = self.sentence_composer.compose_sentence(
                        enhanced_result['word'],
                        enhanced_result['category'],
                        list(self.word_sequence)
                    )
                    
                    return {
                        **enhanced_result,
                        'sentence': sentence_result['sentence'],
                        'grammar_score': sentence_result['grammar_score'],
                        'completion_status': sentence_result['status']
                    }
            
            return {
                'text': '',
                'confidence': prediction['confidence'],
                'landmarks_detected': True,
                'category': prediction.get('category', ''),
                'sentence': self.sentence_composer.get_current_sentence(),
                'grammar_score': 0.0
            }
        
        return self._empty_result()
    
    def _predict_with_aihub_model(self) -> Dict:
        """AI허브 모델을 사용한 예측"""
        sequence = np.array(list(self.feature_buffer))
        
        # 시퀀스 정규화 및 마스킹
        normalized_seq, mask = self._prepare_sequence(sequence)
        
        with torch.no_grad():
            input_tensor = torch.FloatTensor(normalized_seq).unsqueeze(0)
            mask_tensor = torch.BoolTensor(mask).unsqueeze(0) if mask is not None else None
            
            word_logits, confidence, category_logits = self.model(input_tensor, mask_tensor)
            
            # 단어 예측
            word_probs = F.softmax(word_logits, dim=-1)
            top10_probs, top10_indices = torch.topk(word_probs, 10, dim=-1)
            
            # 카테고리 예측
            category_probs = F.softmax(category_logits, dim=-1)
            predicted_category_idx = torch.argmax(category_probs, dim=-1).item()
            
            # 카테고리 기반 재순위화
            reranked_predictions = self._rerank_by_category(
                top10_indices[0], top10_probs[0], predicted_category_idx
            )
            
            best_word_id = reranked_predictions[0][0]
            best_confidence = reranked_predictions[0][1] * confidence.item()
            
            predicted_word = self.id_to_word.get(best_word_id, "알수없음")
            word_info = self.enhanced_vocab.get(predicted_word, {})
            
            return {
                'word': predicted_word,
                'confidence': best_confidence,
                'category': word_info.get('category', '기타'),
                'difficulty': word_info.get('difficulty', 'medium'),
                'frequency': word_info.get('frequency', 'low'),
                'top10_predictions': reranked_predictions[:10],
                'category_confidence': category_probs[0][predicted_category_idx].item()
            }
    
    def _enhance_prediction_with_grammar(self, prediction: Dict) -> Dict:
        """문법 분석을 통한 예측 강화"""
        word = prediction['word']
        category = prediction['category']
        
        # 문법적 적합성 검사
        grammar_score = self.grammar_analyzer.analyze_grammar_fitness(
            word, category, list(self.word_sequence)
        )
        
        # 문맥 적합성 검사
        context_score = self.grammar_analyzer.analyze_context_fitness(
            word, list(self.word_sequence)
        )
        
        # 최종 신뢰도 조정
        adjusted_confidence = prediction['confidence'] * (0.7 + 0.2 * grammar_score + 0.1 * context_score)
        
        return {
            **prediction,
            'confidence': min(1.0, adjusted_confidence),
            'grammar_score': grammar_score,
            'context_score': context_score
        }
    
    def _stability_check(self, prediction: Dict) -> bool:
        """안정성 검사"""
        self.prediction_history.append(prediction)
        
        if len(self.prediction_history) < self.stability_frames:
            return False
        
        recent_predictions = list(self.prediction_history)[-self.stability_frames:]
        word_counts = {}
        
        for pred in recent_predictions:
            word = pred['word']
            word_counts[word] = word_counts.get(word, 0) + 1
        
        max_count = max(word_counts.values())
        stability_ratio = max_count / self.stability_frames
        
        if stability_ratio >= 0.7:  # 70% 이상 일치
            stable_word = max(word_counts, key=word_counts.get)
            self.word_sequence.append(stable_word)
            return True
        
        return False
    
    def _prepare_sequence(self, sequence: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """시퀀스 전처리 및 마스킹"""
        # 정규화
        mean = np.mean(sequence, axis=0, keepdims=True)
        std = np.std(sequence, axis=0, keepdims=True)
        std[std == 0] = 1
        normalized = (sequence - mean) / std
        
        # 패딩 마스크 생성 (실제 데이터가 있는 부분만 True)
        mask = np.any(sequence != 0, axis=-1)
        
        return normalized, ~mask  # PyTorch는 패딩된 부분을 True로 마스킹
    
    def _rerank_by_category(self, indices: torch.Tensor, probs: torch.Tensor, 
                           predicted_category_idx: int) -> List[Tuple[int, float]]:
        """카테고리 기반 재순위화"""
        category_names = list(set(info['category'] for info in self.enhanced_vocab.values()))
        predicted_category = category_names[predicted_category_idx] if predicted_category_idx < len(category_names) else '기타'
        
        reranked = []
        for idx, prob in zip(indices, probs):
            word_id = idx.item()
            word = self.id_to_word.get(word_id, "")
            word_info = self.enhanced_vocab.get(word, {})
            
            # 카테고리 일치 보너스
            category_bonus = 0.1 if word_info.get('category') == predicted_category else 0.0
            
            # 빈도 보너스
            frequency_bonus = {'high': 0.05, 'medium': 0.02, 'low': 0.0}.get(
                word_info.get('frequency', 'low'), 0.0
            )
            
            adjusted_prob = min(1.0, prob.item() + category_bonus + frequency_bonus)
            reranked.append((word_id, adjusted_prob))
        
        return sorted(reranked, key=lambda x: x[1], reverse=True)
    
    def _empty_result(self) -> Dict:
        """빈 결과"""
        return {
            'text': '', 'confidence': 0.0, 'landmarks_detected': False,
            'category': '', 'sentence': '', 'grammar_score': 0.0
        }
    
    def get_enhanced_stats(self) -> Dict:
        """강화된 통계 정보"""
        category_stats = {}
        difficulty_stats = {}
        frequency_stats = {}
        
        for word, info in self.enhanced_vocab.items():
            # 카테고리별 통계
            category = info['category']
            category_stats[category] = category_stats.get(category, 0) + 1
            
            # 난이도별 통계
            difficulty = info['difficulty']
            difficulty_stats[difficulty] = difficulty_stats.get(difficulty, 0) + 1
            
            # 빈도별 통계
            frequency = info['frequency']
            frequency_stats[frequency] = frequency_stats.get(frequency, 0) + 1
        
        return {
            'total_vocabulary': len(self.enhanced_vocab),
            'categories': category_stats,
            'difficulty_distribution': difficulty_stats,
            'frequency_distribution': frequency_stats,
            'model_parameters': sum(p.numel() for p in self.model.parameters()),
            'sequence_length': self.sequence_length,
            'confidence_threshold': self.confidence_threshold
        }


class PositionalEncoding(nn.Module):
    """위치 인코딩"""
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(1), :].transpose(0, 1)


class AIHubFeatureExtractor:
    """AI허브 데이터 특화 특징 추출기"""
    
    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=0.8,
            min_tracking_confidence=0.8,
            model_complexity=2
        )
    
    def extract_aihub_features(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """AI허브 데이터 특성에 맞는 특징 추출"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(rgb_frame)
        
        if not self._sufficient_landmarks(results):
            return None
        
        features = []
        
        # 손 특징 (AI허브 표준)
        features.extend(self._extract_hand_features_aihub(results))
        
        # 포즈 특징 (상체 중심)
        features.extend(self._extract_pose_features_aihub(results))
        
        # 얼굴 특징 (표정 중심)
        features.extend(self._extract_face_features_aihub(results))
        
        # 동적 특징
        features.extend(self._extract_motion_features_aihub(results))
        
        return np.array(features) if len(features) == 612 else None
    
    def _sufficient_landmarks(self, results) -> bool:
        """충분한 랜드마크 검사"""
        return (results.left_hand_landmarks is not None or 
                results.right_hand_landmarks is not None) and \
               results.pose_landmarks is not None
    
    def _extract_hand_features_aihub(self, results) -> List[float]:
        """AI허브 표준 손 특징"""
        features = []
        
        for hand_landmarks in [results.left_hand_landmarks, results.right_hand_landmarks]:
            if hand_landmarks:
                # 기본 좌표 (21 * 3 = 63)
                for lm in hand_landmarks.landmark:
                    features.extend([lm.x, lm.y, lm.z])
                
                # 손가락 각도 (15개)
                angles = self._calculate_finger_angles_aihub(hand_landmarks)
                features.extend(angles)
                
                # 손 모양 기하학 (10개)
                geometry = self._calculate_hand_geometry_aihub(hand_landmarks)
                features.extend(geometry)
            else:
                features.extend([0.0] * 88)  # 63 + 15 + 10
        
        return features  # 176 차원
    
    def _extract_pose_features_aihub(self, results) -> List[float]:
        """AI허브 표준 포즈 특징"""
        features = []
        
        if results.pose_landmarks:
            # 상체 주요 포인트 (15개 * 4 = 60)
            upper_indices = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 0]
            for idx in upper_indices:
                lm = results.pose_landmarks.landmark[idx]
                features.extend([lm.x, lm.y, lm.z, lm.visibility])
            
            # 어깨-팔 각도 (4개)
            arm_angles = self._calculate_arm_angles_aihub(results.pose_landmarks)
            features.extend(arm_angles)
        else:
            features.extend([0.0] * 64)
        
        return features  # 64 차원
    
    def _extract_face_features_aihub(self, results) -> List[float]:
        """AI허브 표준 얼굴 특징"""
        features = []
        
        if results.face_landmarks:
            # 주요 표정 포인트 (20개 * 3 = 60)
            expression_indices = [
                # 입술
                61, 84, 17, 314, 405, 320, 307, 375,
                # 눈썹
                70, 63, 105, 66, 107, 55, 65, 52,
                # 눈
                33, 7, 163, 144, 145, 153
            ]
            
            for idx in expression_indices[:20]:
                if idx < len(results.face_landmarks.landmark):
                    lm = results.face_landmarks.landmark[idx]
                    features.extend([lm.x, lm.y, lm.z])
                else:
                    features.extend([0.0, 0.0, 0.0])
        else:
            features.extend([0.0] * 60)
        
        return features  # 60 차원
    
    def _extract_motion_features_aihub(self, results) -> List[float]:
        """AI허브 표준 동작 특징"""
        # 간단한 동작 특징 (임시 구현)
        return [0.0] * 312  # 312 차원
    
    # 헬퍼 메서드들 (간소화된 구현)
    def _calculate_finger_angles_aihub(self, hand_landmarks) -> List[float]:
        return [0.0] * 15
    
    def _calculate_hand_geometry_aihub(self, hand_landmarks) -> List[float]:
        return [0.0] * 10
    
    def _calculate_arm_angles_aihub(self, pose_landmarks) -> List[float]:
        return [0.0] * 4


class AIHubGrammarAnalyzer:
    """AI허브 문법 분석기"""
    
    def __init__(self, vocab: Dict):
        self.vocab = vocab
        self.grammar_rules = self._load_korean_grammar_rules()
    
    def _load_korean_grammar_rules(self) -> Dict:
        """한국어 문법 규칙"""
        return {
            "subject_predicate": ["주어", "서술어"],
            "modifier_noun": ["관형어", "체언"],
            "adverb_verb": ["부사어", "용언"],
            "question_answer": ["의문사", "응답"]
        }
    
    def analyze_grammar_fitness(self, word: str, category: str, context: List[str]) -> float:
        """문법적 적합성 분석"""
        if not context:
            return 1.0
        
        # 간단한 문법 점수 계산
        return 0.8  # 임시 구현
    
    def analyze_context_fitness(self, word: str, context: List[str]) -> float:
        """문맥 적합성 분석"""
        if not context:
            return 1.0
        
        # 간단한 문맥 점수 계산
        return 0.7  # 임시 구현


class AIHubSentenceComposer:
    """AI허브 문장 구성기"""
    
    def __init__(self, vocab: Dict):
        self.vocab = vocab
        self.current_sentence = []
        self.sentence_patterns = self._load_sentence_patterns()
    
    def _load_sentence_patterns(self) -> Dict:
        """문장 패턴"""
        return {
            "declarative": ["주어", "목적어", "서술어"],
            "interrogative": ["의문사", "주어", "서술어"],
            "imperative": ["목적어", "서술어"]
        }
    
    def compose_sentence(self, word: str, category: str, context: List[str]) -> Dict:
        """문장 구성"""
        self.current_sentence.append({'word': word, 'category': category})
        
        # 문장 완성도 계산
        grammar_score = self._calculate_grammar_score()
        status = self._determine_completion_status()
        
        sentence = ' '.join([item['word'] for item in self.current_sentence])
        
        if status == 'complete':
            self.current_sentence = []  # 문장 완성 후 초기화
        
        return {
            'sentence': sentence,
            'grammar_score': grammar_score,
            'status': status
        }
    
    def get_current_sentence(self) -> str:
        """현재 문장"""
        return ' '.join([item['word'] for item in self.current_sentence])
    
    def _calculate_grammar_score(self) -> float:
        """문법 점수 계산"""
        return 0.8  # 임시 구현
    
    def _determine_completion_status(self) -> str:
        """완성 상태 판단"""
        if len(self.current_sentence) >= 3:
            return 'complete'
        elif len(self.current_sentence) >= 2:
            return 'partial'
        else:
            return 'incomplete'