import os
from dotenv import load_dotenv
from google import genai

load_dotenv()                                  # lee el .env y carga sus variables

API_KEY = os.getenv("API_KEY_GOOGLE")
MODEL = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")

if not API_KEY:
    raise SystemExit("Falta API_KEY_GOOGLE en el archivo .env")

client = genai.Client(api_key=API_KEY)

pregunta = input("Ingresa tu pregunta: ")
respuesta = client.models.generate_content(model=MODEL, contents=pregunta)
print(respuesta.text)
