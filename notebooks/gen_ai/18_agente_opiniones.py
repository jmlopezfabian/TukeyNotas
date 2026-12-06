import importlib
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

t = importlib.import_module("14_tools_opiniones")
FUNCIONES = {f.__name__: f for f in (t.hoy, t.contar_opiniones, t.buscar_opiniones, t.contactar_usuario)}
REQUIEREN_PERMISO = {"contactar_usuario"}               # acciones con efecto fuera del programa
MAX_VUELTAS = 6

load_dotenv()
client = genai.Client(api_key=os.getenv("API_KEY_GOOGLE"))
MODEL = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")
config = types.GenerateContentConfig(
    system_instruction=(
        "Eres analista de opiniones de productos. Usa las tools para obtener datos. "
        "Si una tool regresa ERROR, corrige los argumentos o explica el problema."
    ),
    tools=list(FUNCIONES.values()),
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    temperature=0,
)


def ejecutar(llamada):
    """Ejecuta una llamada del modelo y SIEMPRE regresa texto, nunca una excepción."""
    funcion = FUNCIONES.get(llamada.name)
    if funcion is None:
        return f"ERROR: no existe la tool {llamada.name}"
    if llamada.name in REQUIEREN_PERMISO:
        print(f"\n⚠️  El agente quiere ejecutar {llamada.name}({llamada.args})")
        if input("   ¿Autorizas? (s/n): ").strip().lower() != "s":
            return "ERROR: la persona no autorizó esta acción. No la intentes de nuevo."
    try:
        return funcion(**llamada.args)
    except Exception as error:                           # argumentos mal formados, etc.
        return f"ERROR: {type(error).__name__}: {error}"


historial = [types.Content(role="user", parts=[types.Part(text=input("👤: "))])]

for vuelta in range(MAX_VUELTAS):
    respuesta = client.models.generate_content(model=MODEL, contents=historial, config=config)
    if not respuesta.function_calls:                     # contestó con texto: terminó
        print("\n🤖:", respuesta.text)
        break
    historial.append(respuesta.candidates[0].content)
    partes = []
    for llamada in respuesta.function_calls:             # puede pedir varias a la vez
        resultado = ejecutar(llamada)
        print(f"  [{vuelta}] {llamada.name}({llamada.args}) -> {str(resultado)[:60]}")
        partes.append(types.Part(function_response=types.FunctionResponse(
            id=llamada.id, name=llamada.name, response={"result": resultado}
        )))
    historial.append(types.Content(role="user", parts=partes))  # todas las respuestas juntas
else:
    print("Se alcanzó el tope de vueltas sin respuesta final")
