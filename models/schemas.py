"""
============================================================
  models/schemas.py — Modelos Pydantic de entrada y salida
  Seminario: Agentes de IA · Sesión 5
============================================================
"""

from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Cuerpo del POST /chat"""
    mensaje: str = Field(..., description="Mensaje del usuario en español", min_length=1, max_length=2000)
    session_id: str = Field(default="default", description="ID de sesión para memoria")

    class Config:
        json_schema_extra = {
            "example": {
                "mensaje": "¿Qué preguntas debo llevar a consulta sobre este hallazgo?",
                "session_id": "paciente_001",
            }
        }


class AgentRequest(BaseModel):
    """Cuerpo del POST /agent — para tareas específicas"""
    tarea: str = Field(..., description="Tarea a ejecutar por el agente en español")
    contexto: Optional[str] = Field(default=None, description="Contexto adicional opcional")
    session_id: str = Field(default="default", description="ID de sesión")

    class Config:
        json_schema_extra = {
            "example": {
                "tarea": "Resume los signos de alarma y próximos pasos orientativos",
                "contexto": "Imagen revisada previamente en sesión",
                "session_id": "caso_clinico_001",
            }
        }


class ChatResponse(BaseModel):
    """Respuesta del POST /chat"""
    respuesta: str = Field(..., description="Respuesta del agente en español")
    session_id: str = Field(..., description="ID de sesión usado")
    timestamp: datetime = Field(default_factory=datetime.now)
    modelo: str = Field(..., description="Modelo LLM usado")
    categoria: Optional[str] = Field(default=None, description="Camino que tomó el coordinador")
    fuentes: List[str] = Field(default_factory=list, description="Fuentes citadas cuando la respuesta usó RAG")


class AgentResponse(BaseModel):
    """Respuesta del POST /agent"""
    resultado: str = Field(..., description="Resultado de la tarea en español")
    tarea: str = Field(..., description="Tarea ejecutada")
    session_id: str = Field(..., description="ID de sesión")
    timestamp: datetime = Field(default_factory=datetime.now)
    categoria: Optional[str] = Field(default=None, description="Camino que tomó el coordinador")
    fuentes: List[str] = Field(default_factory=list, description="Fuentes citadas cuando aplique")


class ImageAnalysisResponse(BaseModel):
    """Respuesta del POST /analyze-image"""
    respuesta: str = Field(..., description="Orientación final en español")
    vision_notes: str = Field(..., description="Observación visual inicial del modelo de visión")
    vision_modelo: str = Field(..., description="Modelo multimodal utilizado")
    reasoning_modelo: str = Field(..., description="Modelo de razonamiento utilizado")
    session_id: str = Field(..., description="ID de sesión")
    timestamp: datetime = Field(default_factory=datetime.now)


class HealthResponse(BaseModel):
    """Respuesta del GET /health"""
    status: str = Field(..., description="Estado del servicio")
    agente: str = Field(..., description="Nombre del agente")
    proveedor: str = Field(..., description="Proveedor LLM activo")
    version: str = Field(default="1.1.0")


class ErrorResponse(BaseModel):
    """Respuesta de error estándar"""
    error: str = Field(..., description="Descripción del error")
    detalle: Optional[str] = Field(default=None, description="Detalle técnico")