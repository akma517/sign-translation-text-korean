from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn
import cv2
import asyncio
import json
import base64
import numpy as np
from models.fast_sign_translator import FastSignTranslator

app = FastAPI(
    title="Korean Sign Language Real-time Translation",
    description="실시간 한국 수어 번역 시스템",
    version="2.0.0"
)

# 정적 파일 서빙
app.mount("/static", StaticFiles(directory="static"), name="static")

# 전역 번역기 인스턴스
translator = FastSignTranslator()

@app.get("/")
async def get_index():
    return HTMLResponse(open("static/mobile-app.html").read())

@app.get("/desktop")
async def get_desktop():
    return HTMLResponse(open("static/index.html").read())

@app.get("/guide")
async def get_guide():
    return HTMLResponse(open("static/sign-guide.html").read())

@app.get("/monitor")
async def get_monitor():
    return HTMLResponse(open("static/performance-monitor.html").read())

@app.get("/dashboard")
async def get_dashboard():
    return HTMLResponse(open("static/advanced-dashboard.html").read())

@app.get("/api/vocabulary")
async def get_vocabulary():
    """어휘 정보 API"""
    return JSONResponse(translator.get_enhanced_stats())

@app.get("/api/aihub-info")
async def get_aihub_info():
    """AI허브 데이터셋 정보 API"""
    return JSONResponse({
        "dataset_source": "AI허브 한국수어 번역 데이터",
        "model_type": "Transformer + LSTM Hybrid",
        "features": "612차원 고급 특징",
        "sequence_length": 60,
        "confidence_threshold": 0.85,
        "categories": 13
    })

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("🔗 WebSocket 연결 수락됨")
    
    try:
        frame_count = 0
        while True:
            # 클라이언트로부터 프레임 데이터 수신
            data = await websocket.receive_text()
            frame_data = json.loads(data)
            frame_count += 1
            
            if frame_count % 30 == 0:
                print(f"📡 프레임 {frame_count} 수신됨")
            
            # Base64 디코딩
            try:
                frame_bytes = base64.b64decode(frame_data['frame'])
                nparr = np.frombuffer(frame_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is None:
                    print("❌ 프레임 디코딩 실패")
                    continue
                    
            except Exception as decode_error:
                print(f"❌ 프레임 디코딩 오류: {decode_error}")
                continue
            
            # 실시간 번역 처리
            try:
                result = translator.process_frame(frame)
                
                # 결과가 있을 때만 로그
                if result.get("text"):
                    print(f"✅ 번역 결과: {result['text']} (신뢰도: {result['confidence']:.2f})")
                
            except Exception as process_error:
                print(f"❌ 처리 오류: {process_error}")
                result = translator._empty_result()
            
            # 결과 전송
            try:
                response = {
                    "translated_text": result.get("text", ""),
                    "text": result.get("text", ""),
                    "confidence": result.get("confidence", 0.0),
                    "landmarks_detected": result.get("landmarks_detected", False),
                    "category": result.get("category", ""),
                    "difficulty": result.get("difficulty", "medium"),
                    "frequency": result.get("frequency", "low"),
                    "top10_predictions": result.get("top10_predictions", []),
                    "sentence": result.get("sentence", ""),
                    "grammar_score": result.get("grammar_score", 0.0),
                    "completion_status": result.get("completion_status", "incomplete"),
                    "context_score": result.get("context_score", 0.0)
                }
                
                await websocket.send_text(json.dumps(response))
                
            except Exception as send_error:
                print(f"❌ 전송 오류: {send_error}")
                break
            
    except WebSocketDisconnect:
        print("🔌 클라이언트 연결 해제")
    except Exception as e:
        print(f"❌ WebSocket 오류: {e}")
        try:
            await websocket.close()
        except:
            pass

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)