"""
============================================================
  routes/agent.py — Endpoint POST /agent
  Seminario: Agentes de IA · Sesión 5

  Para tareas específicas que requieren más contexto
  que una simple conversación.
============================================================
"""

from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from core.agent_core import agente_service
from models.schemas import AgentRequest, AgentResponse, ErrorResponse

router = APIRouter()


class OrientacionClinicaRequest(BaseModel):
    hallazgos_imagen: str = Field(..., description="Descripción visual o nota previa de la imagen")
    contexto_paciente: Optional[str] = Field(None, description="Edad, síntomas o antecedentes relevantes")
    session_id: str = Field("default", description="Identificador de sesión")


@router.post(
    "/agent",
    response_model=AgentResponse,
    summary="Ejecutar tarea con el agente",
    description="Ejecuta una tarea específica en español. Permite pasar contexto adicional.",
    responses={500: {"model": ErrorResponse}},
)
async def ejecutar_agente(request: AgentRequest):
    """
    POST /agent

    Body:
        tarea:      Descripción de la tarea a ejecutar
        contexto:   Información adicional (opcional)
        session_id: Identificador de sesión
    """
    try:
        resultado = agente_service.ejecutar_tarea(
            tarea=request.tarea,
            contexto=request.contexto,
            session_id=request.session_id,
        )
        return AgentResponse(
            resultado=resultado["respuesta"],
            tarea=request.tarea,
            session_id=request.session_id,
            categoria=resultado.get("categoria"),
            fuentes=resultado.get("fuentes", []),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/agent/orientacion-imagen",
    response_model=AgentResponse,
    summary="Generar guía orientativa desde hallazgos de imagen",
    description="Estructura hipótesis orientativas, preguntas para consulta y signos de alarma en español.",
    responses={500: {"model": ErrorResponse}},
)
async def orientacion_imagen(payload: OrientacionClinicaRequest):
    tarea_estructurada = (
        "Con base en los hallazgos de imagen y el contexto clínico, redacta en español: "
        "1) Resumen orientativo, 2) Posibles causas a descartar por un médico, "
        "3) Preguntas clave para consulta y 4) Signos de alarma. "
        "Aclara que no es un diagnóstico médico definitivo."
    )
    contexto_combinado = f"Hallazgos de imagen: {payload.hallazgos_imagen}"
    if payload.contexto_paciente:
        contexto_combinado += f"\nContexto adicional: {payload.contexto_paciente}"

    try:
        resultado = agente_service.ejecutar_tarea(
            tarea=tarea_estructurada,
            contexto=contexto_combinado,
            session_id=payload.session_id,
        )
        return AgentResponse(
            resultado=resultado["respuesta"],
            tarea="orientacion-imagen",
            session_id=payload.session_id,
            categoria=resultado.get("categoria", "salud_imagen"),
            fuentes=resultado.get("fuentes", []),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))