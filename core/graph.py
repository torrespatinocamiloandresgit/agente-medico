"""
core/graph.py — Grafo coordinador (LangGraph)
Seminario: Agentes de IA · Sesión 6 (Despliegue)
"""

import os
import sys
from typing import Literal, TypedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from core.rag import obtener_motor
from core.structured import ReporteEjecutivo
from core.tools import TOOLS_BASE, buscar_documentos
from s6_llm_factory import crear_llm

NOMBRE_AGENTE = os.getenv("AGENT_NAME", "Agente Médico")
ROL_AGENTE = os.getenv(
    "AGENT_ROLE",
    "asistente de orientación y análisis preliminar de imágenes médicas en español.",
)

AVISO_MEDICO = (
    "Nota: Esta información es orientativa y educativa; no sustituye el diagnóstico "
    "ni la valoración de un médico o especialista."
)


def limpiar_pensamiento(texto: str) -> str:
    """Elimina bloques <think>...</think> si el modelo los incluye."""
    if texto and "</think>" in texto:
        return texto.split("</think>")[-1].strip()
    return (texto or "").strip()


class EstadoAgente(TypedDict):
    entrada_usuario: str
    historial: list
    categoria: str
    respuesta_final: str
    fuentes: list


def nodo_coordinador(estado: EstadoAgente) -> dict:
    llm = crear_llm(temperature=0.0)
    instrucciones = """Clasifica la consulta del usuario en UNA categoría:
- documentos: preguntas sobre guías, protocolos, manuales o documentos cargados en el sistema.
- reporte: el usuario pide explícitamente un reporte estructurado, resumen clínico o guía para consulta médica.
- analisis: el usuario pide analizar, comparar, evaluar o profundizar hallazgos, síntomas o alternativas con detalle.
- conversacion: saludos, preguntas generales, cálculos, fecha/hora o clima.

Responde SOLO con la categoría, en minúsculas, sin explicación ni puntuación."""

    resp = llm.invoke([
        SystemMessage(content=instrucciones),
        HumanMessage(content=estado["entrada_usuario"]),
    ])
    contenido = limpiar_pensamiento(resp.content).lower()

    categoria = "conversacion"
    for opcion in ("documentos", "reporte", "analisis", "conversacion"):
        if opcion in contenido:
            categoria = opcion
            break

    print(f"  🎯 [COORDINADOR] → {categoria.upper()}")
    return {"categoria": categoria}


def router(estado: EstadoAgente) -> Literal["conversacion", "documentos", "reporte", "analisis"]:
    return estado.get("categoria", "conversacion")


def nodo_conversacion(estado: EstadoAgente) -> dict:
    llm = crear_llm()
    system_prompt = f"""Eres {NOMBRE_AGENTE}, un {ROL_AGENTE}
Responde siempre en español, de forma clara, empática y ordenada.
Usa tus herramientas cuando las necesites en vez de inventar datos.
Cuando des orientación relacionada con salud, recuerda brevemente que no reemplaza una consulta médica."""

    agente = create_agent(model=llm, tools=TOOLS_BASE, system_prompt=system_prompt)
    resultado = agente.invoke({
        "messages": estado["historial"] + [HumanMessage(content=estado["entrada_usuario"])]
    })
    return {"respuesta_final": limpiar_pensamiento(resultado["messages"][-1].content)}


def nodo_documentos(estado: EstadoAgente) -> dict:
    motor = obtener_motor()
    contexto, fuentes = motor.buscar(estado["entrada_usuario"])

    llm = crear_llm(temperature=0.2)
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"""Eres {NOMBRE_AGENTE}, {ROL_AGENTE}
Responde ÚNICAMENTE basándote en el contexto documental proporcionado.
Si la información no está en el contexto, indícalo claramente en vez de suponer.
Cita el archivo o fuente cuando sea posible. Responde en español."""),
        ("human", "Contexto documental:\n{contexto}\n\nConsulta: {pregunta}"),
    ])
    chain = prompt | llm | StrOutputParser()
    respuesta = chain.invoke({
        "contexto": contexto or "(no se encontró contexto relevante en los documentos)",
        "pregunta": estado["entrada_usuario"],
    })
    return {"respuesta_final": limpiar_pensamiento(respuesta), "fuentes": fuentes}


def nodo_analisis(estado: EstadoAgente) -> dict:
    print("  🔍 [INVESTIGADOR] Recopilando referencia...")
    agente_investigador = create_agent(
        model=crear_llm(temperature=0.3),
        tools=[buscar_documentos],
        system_prompt="""Eres un investigador clínico-documental. Consulta los documentos
disponibles si aplica y resume los puntos clave relevantes en español.""",
    )
    investigacion = limpiar_pensamiento(agente_investigador.invoke({
        "messages": [HumanMessage(content=f"Revisa antecedentes o referencias sobre: {estado['entrada_usuario']}")]
    })["messages"][-1].content)

    print("  📊 [ANALISTA] Estructurando hallazgos y consideraciones...")
    analisis = limpiar_pensamiento(crear_llm(temperature=0.3).invoke([
        SystemMessage(content="""Eres un analista de orientación sanitaria en español.
Organiza observaciones, posibles hipótesis orientativas, preguntas para el médico
y signos de alarma, manteniendo prudencia clínica."""),
        HumanMessage(content=f"Consulta: {estado['entrada_usuario']}\n\nReferencias:\n{investigacion}"),
    ]).content)

    print("  ✍️  [REDACTOR] Redactando respuesta final...")
    redaccion = limpiar_pensamiento(crear_llm(temperature=0.4).invoke([
        SystemMessage(content=f"""Eres {NOMBRE_AGENTE}. Redacta una respuesta clara,
comprensible y bien estructurada en español. Incluye este recordatorio al final: {AVISO_MEDICO}"""),
        HumanMessage(content=f"Consulta original: {estado['entrada_usuario']}\n\nAnálisis:\n{analisis}"),
    ]).content)

    return {"respuesta_final": redaccion}


def nodo_reporte(estado: EstadoAgente) -> dict:
    modelo_estructurado = os.getenv("GROQ_MODEL_ESTRUCTURADO", "openai/gpt-oss-120b")
    llm_estructurado = crear_llm(temperature=0.3, modelo=modelo_estructurado).with_structured_output(ReporteEjecutivo)

    prompt = ChatPromptTemplate.from_messages([
        ("system", f"""Genera un resumen estructurado en español para orientación médica
y preparación de consulta. Sé claro, prudente y accionable.
Incluye siempre: {AVISO_MEDICO}"""),
        ("human", "Solicitud: {solicitud}"),
    ])
    chain = prompt | llm_estructurado
    reporte: ReporteEjecutivo = chain.invoke({"solicitud": estado["entrada_usuario"]})

    salida = f"📋 RESUMEN ORIENTATIVO — {NOMBRE_AGENTE}\n\n{reporte.resumen_ejecutivo}\n"
    if reporte.alertas:
        salida += "\nSIGNOS DE ALARMA / CONSIDERACIONES:\n"
        for a in reporte.alertas:
            salida += f"  • [{a.area}] {a.descripcion}\n    → {a.accion_recomendada}\n"
    if reporte.oportunidades:
        salida += "\nPUNTOS A REVISAR:\n" + "\n".join(f"  • {o}" for o in reporte.oportunidades) + "\n"
    if reporte.recomendaciones:
        salida += "\nRECOMENDACIONES PARA CONSULTA:\n" + "\n".join(f"  • {r}" for r in reporte.recomendaciones)

    return {"respuesta_final": salida}


def construir_grafo():
    grafo = StateGraph(EstadoAgente)

    grafo.add_node("coordinador", nodo_coordinador)
    grafo.add_node("conversacion", nodo_conversacion)
    grafo.add_node("documentos", nodo_documentos)
    grafo.add_node("analisis", nodo_analisis)
    grafo.add_node("reporte", nodo_reporte)

    grafo.add_edge(START, "coordinador")
    grafo.add_conditional_edges("coordinador", router, {
        "conversacion": "conversacion",
        "documentos": "documentos",
        "analisis": "analisis",
        "reporte": "reporte",
    })
    grafo.add_edge("conversacion", END)
    grafo.add_edge("documentos", END)
    grafo.add_edge("analisis", END)
    grafo.add_edge("reporte", END)

    return grafo.compile()