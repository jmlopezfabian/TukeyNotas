import os
from datetime import date
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("API_KEY_GOOGLE"))
MODEL = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")

# Lo fijo arriba; lo que cambia (la fecha), al final
SYSTEM_PROMPT = f"""
Eres especialista en análisis de opiniones de productos y asistes por chat.
Cuando te pidan analizar una opinión, devuelve:
- razonamiento
- sentimiento (POSITIVA, NEGATIVA o NEUTRA)
- requiere_asistencia (SI o NO)
No repitas la opinión analizada.

Fecha de hoy: {date.today().isoformat()}
"""
config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)


def mensaje(rol, texto):
    return types.Content(role=rol, parts=[types.Part(text=texto)])


historial = []
print("🤖 Hola, ¿qué opiniones quieres analizar hoy? (SALIDA para terminar)")

while True:
    texto = input("\n👤: ").strip()
    if texto.upper() == "SALIDA":
        break
    historial.append(mensaje("user", texto))
    respuesta = client.models.generate_content(
        model=MODEL, contents=historial, config=config
    )
    historial.append(mensaje("model", respuesta.text))
    print("\n🤖:", respuesta.text)
    print("   tokens de entrada:", respuesta.usage_metadata.prompt_token_count)
