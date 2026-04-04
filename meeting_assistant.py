"""
Meeting Assistant - Teams/Zoom 화상회의 실시간 번역
- 시스템 오디오 직접 캡처 (WASAPI Loopback)
- Whisper 음성인식 (영어 → 텍스트)
- Claude API 번역 (영어 → 한국어)
"""

import tkinter as tk
from tkinter import scrolledtext, messagebox
import threading
import queue
import os
import sys

# ─── 설정 ──────────────────────────────────────────
def load_keys():
    """key.txt에서 API 키들 로드"""
    keys = {}
    key_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "key.txt")
    if os.path.exists(key_file):
        try:
            with open(key_file, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if "=" in line and not line.startswith("#"):
                        k, v = line.split("=", 1)
                        keys[k.strip()] = v.strip()
        except Exception:
            pass
    # 환경변수 우선
    for name in ("ANTHROPIC_API_KEY", "DEEPGRAM_API_KEY"):
        env = os.environ.get(name, "")
        if env:
            keys[name] = env
    return keys

_KEYS = load_keys()
ANTHROPIC_API_KEY = _KEYS.get("ANTHROPIC_API_KEY", "")
DEEPGRAM_API_KEY = _KEYS.get("DEEPGRAM_API_KEY", "")
CHUNK_SECONDS = 5        # 오디오 청크 길이 (초)
WHISPER_MODEL = "small"  # base / small / medium / distil-small.en / distil-medium.en

# CUDA DLL 경로 등록 + GPU 자동 감지
def _setup_cuda_path():
    try:
        import nvidia.cublas
        cuda_bin = os.path.join(os.path.dirname(nvidia.cublas.__path__[0]), "cublas", "bin")
        if os.path.isdir(cuda_bin):
            os.environ["PATH"] = cuda_bin + os.pathsep + os.environ.get("PATH", "")
        cudnn_bin = os.path.join(os.path.dirname(nvidia.cublas.__path__[0]), "cudnn", "bin")
        if os.path.isdir(cudnn_bin):
            os.environ["PATH"] = cudnn_bin + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass

_setup_cuda_path()

def detect_device():
    try:
        import ctranslate2
        ctranslate2.get_supported_compute_types("cuda")
        return "cuda"
    except Exception:
        return "cpu"

WHISPER_DEVICE = detect_device()

def _check_whisper_available():
    """subprocess로 WhisperModel 로딩 가능 여부를 안전하게 테스트 (segfault 방지)"""
    import subprocess
    try:
        result = subprocess.run(
            [sys.executable, "-c",
             "from faster_whisper import WhisperModel; "
             "WhisperModel('tiny', device='cpu', compute_type='int8'); "
             "print('OK')"],
            capture_output=True, text=True, timeout=120)
        return result.stdout.strip() == "OK"
    except Exception:
        return False

# None = 아직 체크 안됨, True/False = 결과 확정
WHISPER_AVAILABLE = None

# 폰트 설정
FONT_KR = "Noto Sans KR"
FONT_EN = "Segoe UI"
FONT_MONO = "Consolas"
# ────────────────────────────────────────────────────


class MeetingAssistant:
    def __init__(self):
        self.is_running = False
        self.audio_queue = queue.Queue()
        self.translate_queue = queue.Queue()
        self.transcript_lines = []
        self.translated_lines = []

        # 지연 초기화 (시작 버튼 누를 때 로드)
        self._pyaudio = None
        self._pyaudio_instance = None
        self._device_info = None
        self._sample_rate = None
        self._channels = None
        self._whisper_model = None
        self._claude_client = None

        self._build_ui()

    # ─── UI ───────────────────────────────────────────
    def _build_ui(self):
        self.root = tk.Tk()
        self.root.title("Meeting Assistant")
        self.root.geometry("600x760")
        self.root.configure(bg="#0f0f13")
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.95)
        self.root.resizable(True, True)
        self.root.minsize(400, 500)

        BG = "#0f0f13"
        ACCENT = "#4f8ef7"
        TEXT = "#e8e8f0"
        MUTED = "#6b6b85"
        GREEN = "#34d399"
        PURPLE = "#a78bfa"
        ORANGE = "#fb923c"
        PANEL = "#1a1a24"

        # ── 헤더 (고정)
        hdr = tk.Frame(self.root, bg=BG, pady=6)
        hdr.pack(fill="x", padx=16)
        tk.Label(hdr, text="Meeting Assistant",
                 font=(FONT_KR, 13, "bold"),
                 bg=BG, fg=TEXT).pack(side="left")
        gpu_tag = "GPU" if WHISPER_DEVICE == "cuda" else "CPU"
        self.status_lbl = tk.Label(hdr, text=f"● 대기 중 [{gpu_tag}]",
                                   font=(FONT_KR, 9),
                                   bg=BG, fg=MUTED)
        self.status_lbl.pack(side="right")

        # ── 컨트롤 (고정)
        ctrl = tk.Frame(self.root, bg=BG)
        ctrl.pack(fill="x", padx=16, pady=(0, 6))

        self.start_btn = tk.Button(
            ctrl, text="▶ 번역 시작",
            font=(FONT_KR, 10, "bold"),
            bg=ACCENT, fg="white",
            activebackground=ACCENT, activeforeground="white",
            relief="flat", padx=16, pady=5, cursor="hand2",
            command=self._toggle)
        self.start_btn.pack(side="left")

        tk.Button(
            ctrl, text="초기화",
            font=(FONT_KR, 9),
            bg=MUTED, fg="white",
            activebackground=MUTED, activeforeground="white",
            relief="flat", padx=12, pady=5, cursor="hand2",
            command=self._clear).pack(side="left", padx=(8, 0))

        # 토글 프레임 (우측 정렬)
        toggle_frame = tk.Frame(ctrl, bg=BG)
        toggle_frame.pack(side="right")

        # 번역 모델 토글 (Haiku / Sonnet)
        self._llm_var = tk.StringVar(value="sonnet")
        tk.Label(toggle_frame, text="LLM:",
                 font=(FONT_EN, 8), bg=BG, fg=MUTED).pack(side="left", padx=(0, 3))

        self._llm_btns = {}
        for name, label in [("haiku", "Haiku"), ("sonnet", "Sonnet")]:
            btn = tk.Button(
                toggle_frame, text=label,
                font=(FONT_EN, 8, "bold"),
                relief="flat", padx=6, pady=2, cursor="hand2",
                command=lambda n=name: self._switch_llm(n))
            btn.pack(side="left", padx=1)
            self._llm_btns[name] = btn
        self._update_llm_btns()

        # 구분
        tk.Label(toggle_frame, text=" │ ",
                 font=(FONT_EN, 8), bg=BG, fg="#333345").pack(side="left")

        # Whisper 모델 토글
        # 시작 시 Deepgram 기본, 백그라운드에서 Whisper 가용성 체크 후 버튼 활성화
        default_stt = "deepgram" if DEEPGRAM_API_KEY else WHISPER_MODEL
        self._whisper_var = tk.StringVar(value=default_stt)
        tk.Label(toggle_frame, text="STT:",
                 font=(FONT_EN, 8), bg=BG, fg=MUTED).pack(side="left", padx=(0, 3))

        self._whisper_options = [("base", "Base"), ("small", "Small"),
                                 ("medium", "Med"), ("distil-small.en", "Distil-S"),
                                 ("distil-medium.en", "Distil-M")]
        stt_options = []
        if DEEPGRAM_API_KEY:
            stt_options.append(("deepgram", "Deepgram"))

        # 백그라운드에서 Whisper 가용성 체크
        threading.Thread(target=self._check_whisper_bg, daemon=True).start()

        self._model_btns = {}
        for name, label in stt_options:
            btn = tk.Button(
                toggle_frame, text=label,
                font=(FONT_EN, 7, "bold"),
                relief="flat", padx=5, pady=2, cursor="hand2",
                command=lambda n=name: self._switch_model(n))
            btn.pack(side="left", padx=1)
            self._model_btns[name] = btn

        self._update_model_btns()

        # ── PanedWindow (가변 영역 - 드래그로 높이 조절)
        self.paned = tk.PanedWindow(
            self.root,
            orient=tk.VERTICAL,
            bg="#2a2a3a",
            sashwidth=6,
            sashrelief="flat",
            opaqueresize=True,
        )
        self.paned.pack(fill="both", expand=True, padx=12, pady=(0, 8))

        # 패널 1: 영어 원문
        en_frame = tk.Frame(self.paned, bg=BG)
        tk.Label(en_frame, text="  English (원문)",
                 font=(FONT_KR, 9, "bold"),
                 bg=BG, fg=MUTED, anchor="w").pack(fill="x", pady=(4, 2))
        self.en_text = scrolledtext.ScrolledText(
            en_frame, font=(FONT_EN, 10),
            bg=PANEL, fg=TEXT, insertbackground=TEXT,
            relief="flat", padx=10, pady=8,
            wrap=tk.WORD, state="disabled")
        self.en_text.pack(fill="both", expand=True, padx=4)
        self.paned.add(en_frame, minsize=60)

        # 패널 2: 한국어 번역
        ko_frame = tk.Frame(self.paned, bg=BG)
        tk.Label(ko_frame, text="  한국어 번역",
                 font=(FONT_KR, 9, "bold"),
                 bg=BG, fg=MUTED, anchor="w").pack(fill="x", pady=(4, 2))
        self.ko_text = scrolledtext.ScrolledText(
            ko_frame, font=(FONT_KR, 13),
            bg="#1a1424", fg=PURPLE, insertbackground=PURPLE,
            relief="flat", padx=10, pady=8,
            wrap=tk.WORD, state="disabled")
        self.ko_text.pack(fill="both", expand=True, padx=4)
        self.paned.add(ko_frame, minsize=60)

        # 패널 3: 한→영 번역 입력
        input_frame = tk.Frame(self.paned, bg=BG)
        lbl_row = tk.Frame(input_frame, bg=BG)
        lbl_row.pack(fill="x", pady=(4, 2))
        tk.Label(lbl_row, text="  한국어 입력 → 영어 번역",
                 font=(FONT_KR, 9, "bold"),
                 bg=BG, fg=MUTED, anchor="w").pack(side="left")

        # 단축키 표시 + 번역 버튼
        tk.Label(lbl_row, text="Ctrl+Enter",
                 font=(FONT_EN, 8),
                 bg=BG, fg="#555570").pack(side="right", padx=(0, 4))
        self.translate_btn = tk.Button(
            lbl_row, text="🔄 영어로 번역",
            font=(FONT_KR, 9, "bold"),
            bg=GREEN, fg="white",
            activebackground=GREEN, activeforeground="white",
            relief="flat", padx=10, pady=2, cursor="hand2",
            command=self._translate_input)
        self.translate_btn.pack(side="right", padx=4)

        self.ko_input = scrolledtext.ScrolledText(
            input_frame, height=3,
            font=(FONT_KR, 11),
            bg="#252535", fg=TEXT,
            insertbackground=TEXT,
            relief="flat", padx=10, pady=6, wrap=tk.WORD)
        self.ko_input.pack(fill="both", expand=True, padx=4, pady=(0, 4))
        self.ko_input.bind("<Control-Return>", lambda e: self._translate_input())

        # 영어 번역 결과
        self.en_output = scrolledtext.ScrolledText(
            input_frame, font=(FONT_EN, 11, "bold"),
            bg="#0d2018", fg=GREEN, insertbackground=GREEN,
            relief="flat", padx=10, pady=8,
            wrap=tk.WORD, state="disabled")
        self.en_output.pack(fill="both", expand=True, padx=4)
        self.paned.add(input_frame, minsize=80)

        if not ANTHROPIC_API_KEY:
            self._status("key.txt에 API 키 필요", ORANGE)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ─── 모델 전환 ─────────────────────────────────────
    def _get_llm_model_id(self):
        v = self._llm_var.get()
        if v == "haiku":
            return "claude-haiku-4-5-20251001"
        return "claude-sonnet-4-6-20250415"

    def _switch_llm(self, name):
        self._llm_var.set(name)
        self._update_llm_btns()
        self._status(f"번역: {name.capitalize()} 적용됨", "#34d399")

    def _update_llm_btns(self):
        cur = self._llm_var.get()
        for name, btn in self._llm_btns.items():
            if name == cur:
                btn.config(bg="#a78bfa", fg="white", activebackground="#a78bfa")
            else:
                btn.config(bg="#333345", fg="#888", activebackground="#333345")

    def _update_model_btns(self):
        cur = self._whisper_var.get()
        for name, btn in self._model_btns.items():
            if name == cur:
                btn.config(bg="#4f8ef7", fg="white", activebackground="#4f8ef7")
            else:
                btn.config(bg="#333345", fg="#888", activebackground="#333345")

    def _switch_model(self, model_name):
        if self._whisper_var.get() == model_name:
            return
        self._whisper_var.set(model_name)
        self._update_model_btns()

        if model_name == "deepgram":
            self.root.after(0, lambda: self._status(
                "Deepgram 스트리밍 모드", "#34d399"))
            return

        # Whisper 모델 재로드 (백그라운드)
        def reload():
            try:
                self._status(f"Whisper '{model_name}' 로딩 중...", "#fb923c")
                from faster_whisper import WhisperModel
                ct = "float16" if WHISPER_DEVICE == "cuda" else "int8"
                self._whisper_model = WhisperModel(
                    model_name, device=WHISPER_DEVICE, compute_type=ct)
                self.root.after(0, lambda: self._status(
                    f"Whisper '{model_name}' 적용됨", "#34d399"))
            except Exception as e:
                self.root.after(0, lambda: self._status(
                    f"모델 전환 실패: {e}", "#ef4444"))
        threading.Thread(target=reload, daemon=True).start()

    def _check_whisper_bg(self):
        """백그라운드에서 Whisper 가용성 체크, 가능하면 버튼 추가"""
        global WHISPER_AVAILABLE
        WHISPER_AVAILABLE = _check_whisper_available()
        if WHISPER_AVAILABLE:
            def add_buttons():
                for name, label in self._whisper_options:
                    btn = tk.Button(
                        self._model_btns["deepgram"].master if "deepgram" in self._model_btns
                        else list(self._model_btns.values())[0].master,
                        text=label,
                        font=(FONT_EN, 7, "bold"),
                        relief="flat", padx=5, pady=2, cursor="hand2",
                        command=lambda n=name: self._switch_model(n))
                    btn.pack(side="left", padx=1)
                    self._model_btns[name] = btn
                self._update_model_btns()
            self.root.after(0, add_buttons)

    def _is_deepgram_mode(self):
        return self._whisper_var.get() == "deepgram"

    # ─── 시작 / 중지 ─────────────────────────────────
    def _toggle(self):
        if not self.is_running:
            self._status("초기화 중...", "#fb923c")
            self.start_btn.config(state="disabled")
            threading.Thread(target=self._init_and_start, daemon=True).start()
        else:
            self._stop()

    def _init_and_start(self):
        """컴포넌트를 초기화하고 캡처 시작"""
        errors = []

        # 1) 오디오 캡처 (Loopback 장치 찾기)
        if not self._pyaudio:
            try:
                import pyaudiowpatch as pyaudio
                p = pyaudio.PyAudio()
                wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
                default_output = p.get_device_info_by_index(
                    wasapi["defaultOutputDevice"])

                # 기본 출력장치의 Loopback 버전 찾기
                loopback_device = None
                for i in range(p.get_device_count()):
                    dev = p.get_device_info_by_index(i)
                    if (dev.get("hostApi") == wasapi["index"]
                            and dev.get("isLoopbackDevice", False)
                            and default_output["name"] in dev["name"]):
                        loopback_device = dev
                        break

                # 못 찾으면 아무 Loopback 장치 사용
                if not loopback_device:
                    for i in range(p.get_device_count()):
                        dev = p.get_device_info_by_index(i)
                        if (dev.get("hostApi") == wasapi["index"]
                                and dev.get("isLoopbackDevice", False)):
                            loopback_device = dev
                            break

                if not loopback_device:
                    errors.append("Loopback 오디오 장치를 찾을 수 없습니다")
                else:
                    self._pyaudio = pyaudio
                    self._pyaudio_instance = p
                    self._device_info = loopback_device
                    self._sample_rate = int(loopback_device["defaultSampleRate"])
                    self._channels = loopback_device["maxInputChannels"]
                    self.root.after(0, lambda: self._status(
                        "오디오 ✓  Whisper 로딩 중...", "#fb923c"))
            except ImportError:
                errors.append("pyaudiowpatch 미설치\n→ pip install pyaudiowpatch")
            except Exception as e:
                errors.append(f"오디오 장치 오류: {e}")

        # 2) Whisper (Deepgram 모드 또는 Whisper 불가면 스킵)
        if not self._is_deepgram_mode() and WHISPER_AVAILABLE is not False and not self._whisper_model and not errors:
            try:
                from faster_whisper import WhisperModel
                selected_model = self._whisper_var.get()
                self.root.after(0, lambda: self._status(
                    f"Whisper '{selected_model}' 로딩 중 (첫 실행 시 다운로드)...", "#fb923c"))
                ct = "float16" if WHISPER_DEVICE == "cuda" else "int8"
                self._whisper_model = WhisperModel(
                    selected_model, device=WHISPER_DEVICE, compute_type=ct)
                self.root.after(0, lambda: self._status(
                    "Whisper ✓  준비 완료", "#fb923c"))
            except ImportError:
                errors.append("faster-whisper 미설치\n→ pip install faster-whisper")
            except Exception as e:
                errors.append(f"Whisper 오류: {e}")

        # 3) Claude
        if not self._claude_client and not errors:
            if not ANTHROPIC_API_KEY:
                errors.append("API 키 없음\n→ key.txt 파일에 API 키 입력")
            else:
                try:
                    import anthropic
                    self._claude_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
                except ImportError:
                    errors.append("anthropic 미설치\n→ pip install anthropic")

        if errors:
            msg = "\n\n".join(errors)
            def show_error():
                messagebox.showerror("설정 오류", msg)
                self.start_btn.config(state="normal")
                self._status("설정 필요", "#fb923c")
            self.root.after(0, show_error)
            return

        # 모두 준비 → 시작
        self.is_running = True

        def on_ready():
            self.start_btn.config(
                text="⏹ 번역 중지", bg="#ef4444", state="normal")
            self._status("번역 중...", "#34d399")
        self.root.after(0, on_ready)

        if self._is_deepgram_mode():
            threading.Thread(target=self._deepgram_loop, daemon=True).start()
        else:
            threading.Thread(target=self._capture_loop, daemon=True).start()
            threading.Thread(target=self._stt_loop, daemon=True).start()
        threading.Thread(target=self._translate_loop, daemon=True).start()

    def _stop(self):
        self.is_running = False
        self.start_btn.config(text="▶ 번역 시작", bg="#4f8ef7")
        self._status("중지됨", "#6b6b85")

    # ─── Deepgram 스트리밍 루프 ───────────────────────
    def _deepgram_loop(self):
        from deepgram import DeepgramClient
        from deepgram.core.events import EventType
        from deepgram.listen import ListenV1Results

        try:
            # 오디오 장치 (Int16)
            stream = self._pyaudio_instance.open(
                format=self._pyaudio.paInt16,
                channels=self._channels,
                rate=self._sample_rate,
                input=True,
                input_device_index=self._device_info["index"],
                frames_per_buffer=1024)

            client = DeepgramClient(api_key=DEEPGRAM_API_KEY)
            interim_buf = {"text": ""}

            with client.listen.v1.connect(
                model="nova-2",
                language="en",
                smart_format="true",
                interim_results="true",
                utterance_end_ms="1000",
                vad_events="true",
                encoding="linear16",
                sample_rate=str(self._sample_rate),
                channels=str(self._channels),
            ) as dg_conn:

                # 이벤트 핸들러 등록
                def on_message(msg):
                    if not isinstance(msg, ListenV1Results):
                        return
                    try:
                        alt = msg.channel.alternatives
                        if not alt:
                            return
                        transcript = alt[0].transcript
                        if not transcript:
                            return

                        is_final = msg.is_final or False
                        speech_final = msg.speech_final or False

                        if is_final and speech_final:
                            # 확정 결과: 누적된 interim + 현재
                            full = (interim_buf["text"] + " " + transcript).strip()
                            interim_buf["text"] = ""
                            self.transcript_lines.append(full)
                            self.root.after(0, lambda t=full:
                                self._append(self.en_text, t))
                            self.translate_queue.put(full)
                        elif is_final:
                            # 부분 확정: 버퍼에 누적
                            interim_buf["text"] = (
                                interim_buf["text"] + " " + transcript).strip()
                        else:
                            # interim: 실시간 미리보기
                            preview = (
                                interim_buf["text"] + " " + transcript).strip()
                            self.root.after(0, lambda t=preview:
                                self._show_interim(t))
                    except Exception:
                        pass

                def on_error(err):
                    self.root.after(0, lambda: self._status(
                        f"Deepgram: {err}", "#ef4444"))

                dg_conn.on(EventType.MESSAGE, on_message)
                dg_conn.on(EventType.ERROR, on_error)

                # start_listening을 별도 스레드에서 실행 (블로킹)
                listen_thread = threading.Thread(
                    target=dg_conn.start_listening, daemon=True)
                listen_thread.start()

                # 오디오 전송 루프
                while self.is_running:
                    data = stream.read(1024, exception_on_overflow=False)
                    dg_conn.send_media(data)

                dg_conn.send_close_stream()

            stream.stop_stream()
            stream.close()

        except Exception as e:
            err_msg = str(e)[:80]
            self.root.after(0, lambda: self._status(
                f"Deepgram 오류: {err_msg}", "#ef4444"))

    def _show_interim(self, text):
        """Deepgram interim 결과를 회색으로 미리보기"""
        if not text:
            return
        self.en_text.config(state="normal")
        # interim 태그 영역 제거
        ranges = self.en_text.tag_ranges("interim")
        if ranges:
            self.en_text.delete(ranges[0], ranges[-1])
            # 줄바꿈도 제거
            content = self.en_text.get("1.0", "end").strip()
            self.en_text.delete("1.0", "end")
            if content:
                self.en_text.insert("end", content)

        content = self.en_text.get("1.0", "end").strip()
        if content:
            self.en_text.insert("end", "\n")
        self.en_text.insert("end", text, "interim")
        self.en_text.tag_config("interim", foreground="#6b6b85")
        self.en_text.config(state="disabled")
        self.en_text.see("end")

    # ─── 오디오 캡처 루프 ─────────────────────────────
    def _capture_loop(self):
        import numpy as np

        try:
            stream = self._pyaudio_instance.open(
                format=self._pyaudio.paFloat32,
                channels=self._channels,
                rate=self._sample_rate,
                input=True,
                input_device_index=self._device_info["index"],
                frames_per_buffer=1024)

            frames_needed = int(self._sample_rate * CHUNK_SECONDS)

            while self.is_running:
                frames = []
                collected = 0
                while collected < frames_needed and self.is_running:
                    data = stream.read(1024, exception_on_overflow=False)
                    frames.append(np.frombuffer(data, dtype=np.float32))
                    collected += 1024

                if frames and self.is_running:
                    audio = np.concatenate(frames)
                    # 스테레오 → 모노
                    if self._channels > 1:
                        audio = audio.reshape(-1, self._channels).mean(axis=1)
                    self.audio_queue.put(audio)

            stream.stop_stream()
            stream.close()
        except Exception as e:
            self.root.after(0, lambda: self._status(f"오디오 오류: {e}", "#ef4444"))

    # ─── STT 루프 (음성인식만) ──────────────────────────
    def _stt_loop(self):
        import numpy as np

        HALLUCINATIONS = {
            "", ".", "Thank you.", "Thanks for watching.",
            "Bye.", "you", "Thank you for watching.",
            "Thanks.", "Thank you for watching!",
            "Subtitles by the Amara.org community",
            "MBC 뉴스 이덕영입니다.",
            "ご視聴ありがとうございました",
        }

        while self.is_running:
            try:
                audio = self.audio_queue.get(timeout=1)
            except queue.Empty:
                continue

            # 무음 스킵
            rms = float(np.sqrt(np.mean(audio ** 2)))
            if rms < 0.005:
                continue

            # 16kHz 리샘플링 (Whisper 요구사항)
            if self._sample_rate != 16000:
                duration = len(audio) / self._sample_rate
                new_len = int(duration * 16000)
                audio = np.interp(
                    np.linspace(0, len(audio) - 1, new_len),
                    np.arange(len(audio)),
                    audio,
                ).astype(np.float32)

            # 음성인식
            try:
                segments, _ = self._whisper_model.transcribe(
                    audio,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=500),
                )
                text = " ".join(s.text for s in segments).strip()
            except Exception:
                continue

            if not text or text in HALLUCINATIONS:
                continue

            # 영어 원문 즉시 표시
            self.transcript_lines.append(text)
            self.root.after(0, lambda t=text: self._append(self.en_text, t))

            # 번역 큐에 넣기 (블로킹 없이 즉시 다음 청크 처리)
            self.translate_queue.put(text)

    # ─── 번역 루프 (별도 스레드) ──────────────────────
    def _translate_loop(self):
        while self.is_running:
            try:
                text = self.translate_queue.get(timeout=1)
            except queue.Empty:
                continue

            # 큐에 밀린 문장이 있으면 묶어서 한번에 번역
            lines = [text]
            while not self.translate_queue.empty():
                try:
                    lines.append(self.translate_queue.get_nowait())
                except queue.Empty:
                    break
            combined = "\n".join(lines)
            is_batch = len(lines) > 1

            try:
                system_prompt = (
                    "Translate the following English to natural Korean. "
                    "Output ONLY the plain Korean translation, nothing else. "
                    "Do NOT output HTML, XML, code, markdown, or any markup tags. "
                    "Only plain Korean text."
                )
                if is_batch:
                    system_prompt += (
                        "\nThe input contains multiple lines. "
                        "Translate each line separately, keeping one translation per line."
                    )

                # 스트리밍 번역 - 토큰 단위로 표시
                stream = self._claude_client.messages.stream(
                    model=self._get_llm_model_id(),
                    max_tokens=300 * len(lines),
                    system=system_prompt,
                    messages=[{"role": "user", "content": combined}],
                )
                # 번역 줄 시작
                self.root.after(0, lambda: self._start_stream_line(self.ko_text))
                full_text = ""
                with stream as s:
                    for text_chunk in s.text_stream:
                        full_text += text_chunk
                        self.root.after(0, lambda c=text_chunk:
                            self._append_stream_chunk(self.ko_text, c))
                self.translated_lines.append(full_text.strip())
            except Exception as e:
                err = str(e)[:60]
                self.root.after(0, lambda: self._append(
                    self.ko_text, f"[번역오류: {err}]"))

    # ─── 한→영 번역 ──────────────────────────────────
    def _translate_input(self):
        if not self._claude_client:
            self._set(self.en_output, "API 키를 먼저 설정하세요")
            return
        text = self.ko_input.get("1.0", "end").strip()
        if not text:
            return
        self.ko_input.delete("1.0", "end")
        self._set(self.en_output, "번역 중...")

        def work():
            try:
                ctx = "\n".join(self.transcript_lines[-5:])
                sys_prompt = (
                    "You are a Korean-English translator. "
                    "Translate the given Korean text to natural spoken English. "
                    "The input is always valid Korean. Do NOT interpret Korean characters "
                    "as any other language. Just translate accurately. "
                    "Output ONLY the English translation, nothing else."
                )
                if ctx:
                    sys_prompt += f"\n\nRecent meeting context:\n{ctx}"
                resp = self._claude_client.messages.create(
                    model=self._get_llm_model_id(),
                    max_tokens=300,
                    system=sys_prompt,
                    messages=[{"role": "user", "content": text}],
                )
                result = resp.content[0].text.strip()
                self.root.after(0, lambda: self._set(self.en_output, result))
            except Exception as e:
                self.root.after(0, lambda: self._set(
                    self.en_output, f"Error: {e}"))

        threading.Thread(target=work, daemon=True).start()

    # ─── 유틸 ─────────────────────────────────────────
    def _clear(self):
        self.transcript_lines.clear()
        self.translated_lines.clear()
        self._set(self.en_text, "")
        self._set(self.ko_text, "")

    def _set(self, w, text):
        w.config(state="normal")
        w.delete("1.0", "end")
        w.insert("end", text)
        w.config(state="disabled")
        w.see("end")

    def _append(self, w, text):
        w.config(state="normal")
        content = w.get("1.0", "end").strip()
        if content:
            w.insert("end", "\n")
        w.insert("end", text)
        w.config(state="disabled")
        w.see("end")

    def _start_stream_line(self, w):
        """스트리밍 번역 시작 - 새 줄 추가"""
        w.config(state="normal")
        content = w.get("1.0", "end").strip()
        if content:
            w.insert("end", "\n")
        w.config(state="disabled")

    def _append_stream_chunk(self, w, chunk):
        """스트리밍 번역 토큰 추가 (줄바꿈 없이)"""
        w.config(state="normal")
        w.insert("end", chunk)
        w.config(state="disabled")
        w.see("end")

    def _status(self, msg, color):
        self.status_lbl.config(text=f"● {msg}", fg=color)

    def _on_close(self):
        self.is_running = False
        if self._pyaudio_instance:
            try:
                self._pyaudio_instance.terminate()
            except Exception:
                pass
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = MeetingAssistant()
    app.run()
