import importlib
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

t = importlib.import_module("14_tools_opiniones")

load_dotenv()
client = genai.Client(api_key=os.getenv("API_KEY_GOOGLE"))
MODEL = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")
config = types.GenerateContentConfig(
    system_instruction="Eres analista de opiniones de productos. Responde con datos de las tools.",
    tools=[t.contar_opiniones, t.buscar_opiniones],      # solo lectura: seguro automatizar
    temperature=0,
)

respuesta = client.models.generate_content(
    model=MODEL,
    contents="¿Qué producto tiene más quejas y de qué se quejan?",
    config=config,
)
print(respuesta.text)

# El SDK hizo el ciclo por nosotros. Aquí está lo que pasó por dentro:
for contenido in respuesta.automatic_function_calling_history or []:
    for parte in contenido.parts:
        if parte.function_call:
            print("  pidió:", parte.function_call.name, parte.function_call.args)
        if parte.function_response:
            print("  recibió:", str(parte.function_response.response)[:70])
