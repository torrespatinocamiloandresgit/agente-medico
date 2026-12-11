"""
core/agent_core.py — El agente completo, encapsulado como servicio
Seminario: Agentes de IA · Sesión 6 (Despliegue)
"""

import base64
import os
from dotenv import load_dotenv
from groq import Groq
from langchain_community.chat_message_histories import ChatMessageHistory

from core.graph import construir_grafo
from core.tools import TOOLS_BASE

load_dotenv()

NOMBRE_AGENTE = os.getenv("AGENT_NAME", "Agente Médico")


class AgentService:
    """Servicio que encapsula el grafo del agente completo y el análisis visual."""

    def __init__(self):
        self._historiales: dict[str, ChatMessageHistory] = {}
        self._modelo = os.getenv("GROQ_MODEL", os.getenv("OLLAMA_MODEL", "openai/gpt-oss-120b"))
        self._vision_modelo = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
        self._reasoning_modelo = os.getenv("GROQ_REASONING_MODEL", self._modelo)
        self._proveedor = os.getenv("LLM_PROVIDER", "groq")
        self._memory_type = os.getenv("MEMORY_TYPE", "buffer")
        self._window = int(os.getenv("MEMORY_WINDOW_SIZE", "8"))
        self._temperature = float(os.getenv("TEMPERATURE", "0.3"))
        self._max_tokens = int(os.getenv("MAX_TOKENS", "1024"))
        self._vision_max_tokens = int(os.getenv("VISION_MAX_TOKENS", "600"))

        api_key = os.getenv("GROQ_API_KEY", "")
        self._groq = Groq(api_key=api_key) if api_key else None
        self._grafo = construir_grafo()
        print(
            f"✅ AgentService listo — {self._proveedor}/{self._reasoning_modelo} "
            f"(visión: {self._vision_modelo}) · memoria={self._memory_type}"
        )

    def _obtener_historial(self, session_id: str) -> ChatMessageHistory:
        if session_id not in self._historiales:
            self._historiales[session_id] = ChatMessageHistory()
        historial = self._historiales[session_id]
        if self._memory_type == "window" and len(historial.messages) > self._window:
            historial.messages = historial.messages[-self._window:]
        return historial

    def chat(self, mensaje: str, session_id: str = "default") -> dict:
        """
        Procesa un mensaje a través del grafo completo del agente.
        """
        historial = self._obtener_historial(session_id)

        estado_inicial = {
            "entrada_usuario": mensaje,
            "historial": historial.messages,
            "categoria": "",
            "respuesta_final": "",
            "fuentes": [],
        }

        try:
            resultado = self._grafo.invoke(estado_inicial)
        except Exception as e:
            raise RuntimeError(f"Error en el agente: {e}")

        respuesta = resultado["respuesta_final"]
        historial.add_user_message(mensaje)
        historial.add_ai_message(respuesta)

        return {
            "respuesta": respuesta,
            "categoria": resultado.get("categoria", ""),
            "fuentes": resultado.get("fuentes", []),
        }

    def analizar_imagen(
        self,
        image_bytes: bytes,
        mime_type: str,
        prompt: str,
        session_id: str = "default",
    ) -> dict:
        """
        Paso 1: interpreta la imagen médica con GROQ_VISION_MODEL (qwen/qwen3.8-27b).
        Paso 2: refina y redacta la orientación en español con GROQ_REASONING_MODEL (openai/gpt-oss-120b).
        Registra el turno en el historial de la sesión para consultas posteriores.
        """
        if not self._groq:
            raise RuntimeError("GROQ_API_KEY no configurada en el entorno.")

        b64_image = base64.b64encode(image_bytes).decode("utf-8")
        data_url = f"data:{mime_type};base64,{b64_image}"

        vision_completion = self._groq.chat.completions.create(
            model=self._vision_modelo,
            temperature=0.2,
            max_tokens=self._vision_max_tokens,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Eres un asistente de visión médica. Analiza la imagen con precisión, "
                        "describe la calidad/visibilidad, los hallazgos visuales objetivos y "
                        "los patrones de interés de forma concisa y estructurada."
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
        vision_notes = vision_completion.choices[0].message.content or ""

        reasoning_completion = self._groq.chat.completions.create(
            model=self._reasoning_modelo,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Eres un asistente médico educativo en español. A partir de los hallazgos "
                        "visuales de una imagen y la consulta del usuario, entrega una respuesta "
                        "clara, empática y bien estructurada en español con:\n"
                        "1) Observaciones clave de la imagen\n"
                        "2) Posibles causas o hipótesis orientativas (no definitivas)\n"
                        "3) Preguntas recomendadas o exámenes a consultar con un médico\n"
                        "4) Signos de alarma para buscar atención urgente\n"
                        "Incluye un recordatorio breve de que es orientación preliminar y no "
                        "reemplaza el criterio de un profesional de la salud."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Consulta del usuario: {prompt}\n\n"
                        f"Hallazgos visuales ({self._vision_modelo}):\n{vision_notes}"
                    ),
                },
            ],
        )
        respuesta_final = reasoning_completion.choices[0].message.content or vision_notes

        historial = self._obtener_historial(session_id)
        historial.add_user_message(f"[Imagen analizada] {prompt}")
        historial.add_ai_message(respuesta_final)

        return {
            "respuesta": respuesta_final,
            "vision_notes": vision_notes,
            "vision_modelo": self._vision_modelo,
            "reasoning_modelo": self._reasoning_modelo,
        }

    def ejecutar_tarea(self, tarea: str, contexto: str = None, session_id: str = "default") -> dict:
        """Ejecuta una tarea específica con contexto opcional (POST /agent)."""
        entrada = tarea
        if contexto:
            entrada = f"Contexto: {contexto}\n\nTarea: {tarea}"
        return self.chat(entrada, session_id)

    def limpiar_sesion(self, session_id: str) -> bool:
        if session_id in self._historiales:
            del self._historiales[session_id]
            return True
        return False

    @property
    def nombre(self) -> str:
        return NOMBRE_AGENTE

    @property
    def proveedor(self) -> str:
        return self._proveedor

    @property
    def modelo(self) -> str:
        return self._reasoning_modelo

    @property
    def vision_modelo(self) -> str:
        return self._vision_modelo

    @property
    def herramientas(self) -> list:
        return [t.name for t in TOOLS_BASE]


# Instancia global — se crea una sola vez al arrancar el servidor
# ✏️ No modifiques esta línea
agente_service = AgentService()