"""
============================================================
  main.py — Servidor FastAPI principal
  Asistente de diagnóstico/orientación médica por imágenes
  con salida de texto (ES / EN - Baymax) y voz en la nube Groq.
============================================================
"""

import io
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from groq import Groq
from pydantic import BaseModel, Field

from core.agent_core import agente_service
from routes.agent import router as agent_router
from routes.chat import router as chat_router
from routes.health import router as health_router

load_dotenv()

NOMBRE_AGENTE = os.getenv("AGENT_NAME", "Agente Médico")
NOMBRE_AGENTE_EN = os.getenv("AGENT_NAME_EN", "Baymax")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
REASONING_MODEL = os.getenv("GROQ_REASONING_MODEL", "openai/gpt-oss-120b")
TTS_MODEL = os.getenv("GROQ_TTS_MODEL", "canopylabs/orpheus-v1-english")
TTS_VOICE = os.getenv("GROQ_TTS_VOICE", "troy")

groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

app = FastAPI(
    title=f"API — {NOMBRE_AGENTE} / {NOMBRE_AGENTE_EN}",
    description=f"""
## {NOMBRE_AGENTE} / {NOMBRE_AGENTE_EN}

API para análisis preliminar de imágenes médicas con **Qwen 3.8 27B** (visión)
y **GPT-OSS 120B** (razonamiento en español e inglés con estilo Baymax), con soporte de voz.

### Endpoints principales:
- **POST /analyze-image** — Analiza una imagen médica y devuelve respuesta en ES o EN
- **POST /tts-english** — Genera audio en inglés con Groq (`canopylabs/orpheus-v1-english`)
- **POST /chat** — Conversar con el agente (con memoria por sesión)
- **POST /agent** — Ejecutar tareas específicas con contexto
- **GET /health** — Verificar estado del servicio
""",
    version="1.2.0",
    contact={
        "name": "Seminario Agentes IA",
        "email": "tu@email.com",
    },
    license_info={"name": "MIT"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router, tags=["Monitoreo"])
app.include_router(chat_router, tags=["Chat"])
app.include_router(agent_router, tags=["Agente"])

FRONTEND_INDEX = Path(__file__).parent / "frontend" / "index.html"


class TtsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1500)
    voice: Optional[str] = Field(default=None)


@app.get("/", tags=["Info"])
async def root():
    """GET / — sirve la interfaz de chat (frontend/index.html)"""
    return FileResponse(FRONTEND_INDEX, media_type="text/html; charset=utf-8")


@app.get("/api", tags=["Info"])
async def info():
    """GET /api — información básica de la API, en JSON"""
    return {
        "api": f"Agente IA — {NOMBRE_AGENTE} / {NOMBRE_AGENTE_EN}",
        "version": "1.2.0",
        "vision_model": VISION_MODEL,
        "reasoning_model": REASONING_MODEL,
        "tts_model": TTS_MODEL,
        "docs": "/docs",
        "health": "/health",
    }


@app.post("/analyze-image", tags=["Diagnóstico por Imagen"])
async def analyze_image(
    file: UploadFile = File(...),
    prompt: str = Form("Describe los hallazgos visibles, posibles hipótesis clínicas orientativas y signos de alarma."),
    session_id: Optional[str] = Form("default"),
    idioma: Optional[str] = Form("es"),
):
    """
    Pipeline en dos etapas en Groq:
    1. qwen/qwen3.8-27b interpreta la imagen médica.
    2. openai/gpt-oss-120b redacta en español o en inglés con personalidad de Baymax.
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo subido debe ser una imagen válida.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="La imagen está vacía.")

    try:
        result = agente_service.analizar_imagen(
            image_bytes=raw_bytes,
            mime_type=file.content_type,
            prompt=prompt,
            session_id=session_id or "default",
            idioma=idioma or "es",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en pipeline de análisis: {e}")

    return {
        "session_id": session_id,
        "idioma": idioma,
        "vision_model": result["vision_modelo"],
        "reasoning_model": result["reasoning_modelo"],
        "vision_notes": result["vision_notes"],
        "response": result["respuesta"],
    }


from pathlib import Path
import httpx  # asegúrate de tener httpx en requirements.txt

VOICE_CLONE_URL = os.getenv("VOICE_CLONE_URL", "").strip()
VOICE_CLONE_REF_PATH = os.getenv("VOICE_CLONE_REF_PATH", "assets/baymax_ref.wav").strip()
VOICE_CLONE_TIMEOUT = float(os.getenv("VOICE_CLONE_TIMEOUT", "30"))


async def _synthesize_cloned_english(text: str) -> Optional[bytes]:
    """Llama a un servicio HTTP de clonación de voz y devuelve bytes WAV."""
    if not VOICE_CLONE_URL:
        return None

    ref_file = Path(VOICE_CLONE_REF_PATH)
    if not ref_file.is_absolute():
        ref_file = Path(__file__).parent / ref_file

    try:
        async with httpx.AsyncClient(timeout=VOICE_CLONE_TIMEOUT) as client:
            if ref_file.exists():
                mime = "audio/mpeg" if ref_file.suffix.lower() == ".mp3" else "audio/wav"
                with open(ref_file, "rb") as f:
                    resp = await client.post(
                        VOICE_CLONE_URL,
                        data={"text": text, "language": "en"},
                        files={"ref_audio": (ref_file.name, f, mime)},
                    )
            else:
                resp = await client.post(
                    VOICE_CLONE_URL,
                    json={"text": text, "language": "en"},
                )

            if resp.status_code == 200 and resp.content:
                return resp.content
    except Exception as e:
        print(f"⚠️ Falló VOICE_CLONE_URL ({VOICE_CLONE_URL}), usando respaldo Orpheus: {e}")

    return None


@app.post("/tts-english", tags=["Voz / TTS"])
async def tts_english(payload: TtsRequest):
    clean_input = payload.text[:200].strip()
    if not clean_input:
        raise HTTPException(status_code=400, detail="El texto para TTS está vacío.")

    cloned_wav = await _synthesize_cloned_english(clean_input)
    if cloned_wav:
        return StreamingResponse(io.BytesIO(cloned_wav), media_type="audio/wav")

    if not groq_client:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY no configurada en el servidor.")

    voice_to_use = payload.voice or TTS_VOICE
    try:
        speech = groq_client.audio.speech.create(
            model=TTS_MODEL,
            voice=voice_to_use,
            input=clean_input,
            response_format="wav",
        )
        audio_bytes = speech.read() if hasattr(speech, "read") else bytes(speech)
        return StreamingResponse(io.BytesIO(audio_bytes), media_type="audio/wav")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Orpheus TTS error: {e}")


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    debug = os.getenv("API_DEBUG", "True").lower() == "true"

    print(f"\n{'─' * 50}")
    print("  🚀 Servidor arrancando...")
    print(f"  Agente:  {NOMBRE_AGENTE} / {NOMBRE_AGENTE_EN}")
    print(f"  URL:     http://localhost:{port}")
    print(f"  Docs:    http://localhost:{port}/docs")
    print(f"{'─' * 50}\n")

    uvicorn.run("main:app", host=host, port=port, reload=debug)