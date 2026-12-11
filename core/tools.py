"""
core/tools.py — Herramientas del agente
Seminario: Agentes de IA · Sesión 6 (Despliegue)
"""

import math
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
from langchain_core.tools import tool

from core.rag import obtener_motor


@tool
def calculadora(expresion: str) -> str:
    """Evalúa expresiones matemáticas. Úsala para cálculos numéricos o conversiones simples."""
    try:
        ctx = {
            "sqrt": math.sqrt,
            "log": math.log,
            "pi": math.pi,
            "e": math.e,
            "abs": abs,
            "round": round,
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
        }
        return f"{expresion} = {eval(expresion, {'__builtins__': {}}, ctx)}"
    except Exception as e:
        return f"Error al calcular: {e}"


@tool
def fecha_hora_actual(zona: str = "America/Bogota") -> str:
    """Devuelve la fecha y hora actual. Úsala cuando pregunten qué hora o qué día es."""
    try:
        now = datetime.now(ZoneInfo(zona))
        return now.strftime(f"%A %d de %B de %Y, %H:%M en {zona}")
    except Exception:
        return datetime.now().strftime("%A %d de %B de %Y, %H:%M")


@tool
def consultar_clima(ciudad: str) -> str:
    """Consulta el clima actual de una ciudad."""
    key = os.getenv("OPENWEATHER_API_KEY", "")
    if not key or "TU_CLAVE" in key:
        return "La herramienta de clima no está configurada (falta OPENWEATHER_API_KEY)."
    try:
        r = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": ciudad, "appid": key, "units": "metric", "lang": "es"},
            timeout=10,
        )
        if r.status_code == 404:
            return f"Ciudad '{ciudad}' no encontrada."
        r.raise_for_status()
        d = r.json()
        return (
            f"{d['name']}, {d['sys']['country']}: {d['main']['temp']:.1f}°C, "
            f"{d['weather'][0]['description']}, humedad {d['main']['humidity']}%"
        )
    except Exception as e:
        return f"Error al consultar el clima: {e}"


@tool
def buscar_documentos(pregunta: str) -> str:
    """
    Busca información en los documentos cargados en el sistema (guías, manuales,
    protocolos o notas de referencia). Úsala antes de afirmar datos documentales.
    """
    motor = obtener_motor()
    texto, fuentes = motor.buscar(pregunta)
    if not texto:
        return "No se encontró información relevante en los documentos cargados."
    return texto + "\n\nFuentes consultadas: " + ", ".join(fuentes)


TOOLS_BASE = [calculadora, fecha_hora_actual, consultar_clima, buscar_documentos]