import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("API_KEY_GOOGLE"))
MODEL = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")

client.models.generate_content(model=MODEL, contents="Hola, me llamo Ana")

# Esta llamada NO sabe nada de la anterior
pregunta = "¿Cuál fue el primer mensaje que mandé?"
r = client.models.generate_content(model=MODEL, contents=pregunta)
print(r.text)
