"""
core/structured.py — Esquemas Pydantic para Salida Estructurada
Seminario: Agentes de IA · Sesión 6 (Despliegue)
"""

from typing import List
from pydantic import BaseModel, Field


class Alerta(BaseModel):
    """Un signo de alarma, riesgo o consideración relevante en la orientación."""
    area: str = Field(
        description="Ámbito o aspecto: Hallazgo visual, Seguimiento clínico, Síntoma asociado, etc."
    )
    descripcion: str = Field(description="Descripción clara y objetiva de la observación o riesgo")
    accion_recomendada: str = Field(description="Acción prudente o consulta recomendada")


class ReporteEjecutivo(BaseModel):
    """Resumen estructurado orientativo en español (no constituye diagnóstico médico)."""
    resumen_ejecutivo: str = Field(description="Resumen general orientativo en 2-3 oraciones")
    alertas: List[Alerta] = Field(default_factory=list, description="Signos de alarma o puntos de atención")
    oportunidades: List[str] = Field(default_factory=list, description="Aspectos favorables o datos útiles a reunir")
    recomendaciones: List[str] = Field(default_factory=list, description="Preguntas o pasos sugeridos para consulta médica")