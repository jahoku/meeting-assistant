# Meeting Assistant

Teams / Zoom 화상회의 실시간 영어→한국어 번역 데스크톱 앱

## 주요 기능

| 기능 | 설명 |
|------|------|
| 실시간 음성인식 | 시스템 오디오(WASAPI Loopback) 캡처 → Whisper / Deepgram STT |
| 영→한 번역 | Claude API 스트리밍 번역 (토큰 단위 실시간 표시) |
| 한→영 번역 | 한국어 입력 → 회의 맥락 반영 영어 번역 |
| 모델 선택 | STT: base/small/medium/distil/Deepgram, LLM: Haiku/Sonnet 토글 |
| GPU 가속 | CUDA 자동 감지, Whisper float16 추론 |

## 설치 및 실행

### 요구사항
- Windows 10/11
- Python 3.9+
- Anthropic API 키 (필수), Deepgram API 키 (선택)

### 설치

```bash
# 방법 1: setup.bat 실행 (패키지 설치 + 바탕화면 바로가기 생성)
setup.bat

# 방법 2: 수동 설치
pip install -r requirements.txt
```

### API 키 설정

`key.txt.example`을 `key.txt`로 복사 후 본인 키 입력:

```
ANTHROPIC_API_KEY=sk-ant-api03-...
DEEPGRAM_API_KEY=...(선택)
```

### 실행

```bash
python meeting_assistant.py
# 또는 run.bat 실행
# 또는 바탕화면 "Meeting Assistant" 바로가기
```

## 사용 방법

1. **▶ 번역 시작** 클릭 → 시스템 오디오 캡처 + 음성인식 + 번역 시작
2. 상단 영어 원문 / 하단 한국어 번역이 실시간 표시
3. 한국어 입력창에 텍스트 입력 → **Ctrl+Enter** → 영어 번역
4. 패널 경계를 드래그하여 영역 크기 조절 가능

## GPU 가속 (선택)

CUDA 지원 GPU가 있으면 자동 감지되어 Whisper 추론 속도가 향상됩니다.

```bash
# CUDA 라이브러리 설치
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```
