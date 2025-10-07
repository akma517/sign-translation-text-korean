# 한국 수어 실시간 번역 시스템

웹캠을 통해 한국 수어를 실시간으로 인식하고 한국어 텍스트로 번역하는 웹 애플리케이션입니다.

## 개요

청각 장애인과 건청인 간의 원활한 소통을 위해 개발된 실시간 수어 번역 도구입니다. AI허브의 한국수어 번역 데이터를 기반으로 하여 높은 정확도의 번역 서비스를 제공합니다.

## 주요 기능

- **실시간 수어 인식**: 웹캠을 통한 즉시 수어 감지 및 번역
- **모바일 최적화**: 태블릿과 스마트폰에서 원활한 사용 가능
- **문장 구성**: 개별 단어를 연결하여 완전한 문장 생성
- **높은 정확도**: 85% 이상의 신뢰도로 안정적인 번역 제공
- **PWA 지원**: 앱처럼 설치하여 오프라인에서도 기본 기능 사용

## 기술 스택

### 백엔드
- **FastAPI**: 고성능 웹 프레임워크
- **WebSocket**: 실시간 양방향 통신
- **MediaPipe**: 손과 포즈 랜드마크 추출
- **PyTorch**: 딥러닝 모델 구동

### 프론트엔드
- **Vue.js 3**: 반응형 사용자 인터페이스
- **Tailwind CSS**: 모던한 스타일링
- **Progressive Web App**: 네이티브 앱 경험

### AI 모델
- **Transformer + LSTM**: 시계열 패턴 학습
- **Multi-head Attention**: 중요 특징 집중 분석
- **612차원 특징 벡터**: 손, 포즈, 얼굴, 동작 정보 통합

## 설치 방법

### 로컬 실행
```bash
# 1. 저장소 클론
git clone https://github.com/your-username/sign-translation-text-korean.git
cd sign-translation-text-korean

# 2. 가상환경 설정
./setup_env.sh
source sign_translation_env/bin/activate

# 3. 서버 실행
python main.py
```

### Docker 실행
```bash
# Docker Compose로 실행
docker-compose up -d

# 또는 Docker 직접 실행
docker build -t sign-translator .
docker run -p 8000:8000 sign-translator
```

### 접속
- 모바일 최적화: http://localhost:8000
- 데스크톱 버전: http://localhost:8000/desktop

## 사용 방법

1. **카메라 권한 허용**: 브라우저에서 웹캠 접근 권한을 승인합니다
2. **카메라 시작**: '카메라 시작' 버튼을 클릭합니다
3. **수어 실행**: 카메라 앞에서 한국 수어를 실행합니다
4. **번역 확인**: 화면에 실시간으로 번역 결과가 표시됩니다

## 지원 어휘

현재 3,000개 이상의 한국어 단어를 지원하며, 다음 카테고리로 분류됩니다:

- 일상대화 (인사, 예의, 응답)
- 가족 관계 및 인간관계
- 숫자 및 시간 표현
- 장소 및 교통수단
- 음식 및 의복
- 감정 및 상태 표현
- 동작 및 형용사
- 문법 요소 (조사, 어미)

## 성능 특징

- **처리 속도**: 15-20 FPS 실시간 처리
- **정확도**: 85% 이상 신뢰도 임계값
- **안정성**: 8프레임 연속 검증으로 오인식 방지
- **문맥 이해**: 이전 단어들을 고려한 문장 구성

## 시스템 요구사항

- **브라우저**: Chrome, Safari, Firefox 최신 버전
- **카메라**: 웹캠 또는 내장 카메라
- **네트워크**: 인터넷 연결 (모델 로딩 시)
- **권장 환경**: 밝은 조명, 단색 배경

## API 문서

### REST API
- `GET /`: 메인 애플리케이션
- `GET /api/vocabulary`: 지원 어휘 통계
- `GET /api/aihub-info`: 데이터셋 정보

### WebSocket
- `ws://localhost:8000/ws`: 실시간 번역 통신

## 개발 환경

### 디렉토리 구조
```
sign-translation-text-korean/
├── main.py                     # FastAPI 서버
├── models/
│   ├── aihub_enhanced_translator.py  # 메인 번역 모델
│   └── enhanced_feature_extractor.py # 특징 추출기
├── data/
│   ├── comprehensive_korean_vocab.json  # 어휘 사전
│   └── aihub_dataset_loader.py         # 데이터 로더
├── static/
│   ├── mobile-app.html         # 모바일 UI
│   ├── index.html             # 데스크톱 UI
│   ├── manifest.json          # PWA 설정
│   └── sw.js                  # 서비스 워커
└── scripts/
    └── setup_aihub_data.py    # 환경 설정
```

### 개발 서버 실행
```bash
# 개발 모드 (자동 재시작)
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

## 기여 방법

1. 이슈 등록 또는 기능 제안
2. Fork 후 feature 브랜치 생성
3. 코드 작성 및 테스트
4. Pull Request 제출

## 라이선스

MIT License - 자세한 내용은 LICENSE 파일을 참조하세요.

## 문의 및 지원

- 버그 리포트: GitHub Issues
- 기능 요청: GitHub Discussions
- 이메일: your-email@example.com

---

이 프로젝트는 청각 장애인의 소통 접근성 향상을 목표로 개발되었습니다.