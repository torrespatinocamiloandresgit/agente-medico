"""
============================================================
  main.py — Servidor FastAPI principal
  Asistente de diagnóstico/orientación médica por imágenes
  con salida de texto (español) y voz en la nube Groq.
============================================================
"""

import base64
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from groq import Groq

from routes.agent import router as agent_router
from routes.chat import router as chat_router
from routes.health import router as health_router

load_dotenv()

NOMBRE_AGENTE = os.getenv("AGENT_NAME", "Agente Médico")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
REASONING_MODEL = os.getenv("GROQ_REASONING_MODEL", "openai/gpt-oss-120b")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))
VISION_MAX_TOKENS = int(os.getenv("VISION_MAX_TOKENS", "600"))

groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

app = FastAPI(
    title=f"API — {NOMBRE_AGENTE}",
    description=f"""
## {NOMBRE_AGENTE}

API para análisis preliminar de imágenes médicas con **Qwen 3.8 27B** (visión)
y **GPT-OSS 120B** (razonamiento y respuesta en español), con soporte de voz.

### Endpoints principales:
- **POST /analyze-image** — Analiza una imagen médica y devuelve texto en español
- **POST /chat** — Conversar con el agente (con memoria por sesión)
- **POST /agent** — Ejecutar tareas específicas con contexto
- **GET /health** — Verificar estado del servicio
""",
    version="1.1.0",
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


@app.get("/", tags=["Info"])
async def root():
    """GET / — sirve la interfaz de chat (frontend/index.html)"""
    return FileResponse(FRONTEND_INDEX, media_type="text/html; charset=utf-8")


@app.get("/api", tags=["Info"])
async def info():
    """GET /api — información básica de la API, en JSON"""
    return {
        "api": f"Agente IA — {NOMBRE_AGENTE}",
        "version": "1.1.0",
        "vision_model": VISION_MODEL,
        "reasoning_model": REASONING_MODEL,
        "docs": "/docs",
        "health": "/health",
    }


@app.post("/analyze-image", tags=["Diagnóstico por Imagen"])
async def analyze_image(
    file: UploadFile = File(...),
    prompt: str = Form("Describe los hallazgos visibles, posibles hipótesis clínicas orientativas y signos de alarma."),
    session_id: Optional[str] = Form("default"),
):
    """
    Pipeline en dos etapas en Groq:
    1. qwen/qwen3.8-27b interpreta la imagen médica con respuesta concisa para baja latencia.
    2. openai/gpt-oss-120b refina el razonamiento y redacta la respuesta final en español.
    """
    if not groq_client:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY no configurada en el servidor.")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo subido debe ser una imagen válida.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="La imagen está vacía.")

    b64_image = base64.b64encode(raw_bytes).decode("utf-8")
    data_url = f"data:{file.content_type};base64,{b64_image}"

    # Paso 1: Inferencia multimodal rápida con Qwen 3.8 27B
    vision_completion = groq_client.chat.completions.create(
        model=VISION_MODEL,
        temperature=0.2,
        max_tokens=VISION_MAX_TOKENS,
        messages=[
            {
                "role": "system",
                "content": (
                    "Eres un asistente de visión médica. Observa la imagen con precisión, "
                    "señala calidad/visibilidad, hallazgos visuales objetivos y posibles "
                    "patrones de interés de forma concisa y estructurada."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
    )
    vision_findings = vision_completion.choices[0].message.content or ""

    # Paso 2: Razonamiento y refinamiento final en español con GPT-OSS 120B
    reasoning_completion = groq_client.chat.completions.create(
        model=REASONING_MODEL,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        messages=[
            {
                "role": "system",
                "content": (
                    "Eres un asistente médico educativo en español. A partir de los hallazgos "
                    "visuales extraídos de una imagen y la consulta del usuario, elabora una "
                    "respuesta clara, empática y bien organizada en español con:\n"
                    "1) Observaciones clave de la imagen\n"
                    "2) Posibles causas o hipótesis orientativas (no definitivas)\n"
                    "3) Preguntas recomendadas o exámenes a consultar con un médico\n"
                    "4) Signos de alarma para buscar atención urgente\n"
                    "Incluye siempre un recordatorio breve de que esto es orientación preliminar "
                    "y no reemplaza el diagnóstico de un profesional de la salud."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Consulta del usuario: {prompt}\n\n"
                    f"Hallazgos del modelo multimodal ({VISION_MODEL}):\n{vision_findings}"
                ),
            },
        ],
    )
    final_response_es = reasoning_completion.choices[0].message.content or vision_findings

    return {
        "session_id": session_id,
        "vision_model": VISION_MODEL,
        "reasoning_model": REASONING_MODEL,
        "vision_notes": vision_findings,
        "response": final_response_es,
    }


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    debug = os.getenv("API_DEBUG", "True").lower() == "true"

    print(f"\n{'─' * 50}")
    print("  🚀 Servidor arrancando...")
    print(f"  Agente:  {NOMBRE_AGENTE}")
    print(f"  URL:     http://localhost:{port}")
    print(f"  Docs:    http://localhost:{port}/docs")
    print(f"{'─' * 50}\n")

    uvicorn.run("main:app", host=host, port=port, reload=debug)