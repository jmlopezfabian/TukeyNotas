import os
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


class Analisis(BaseModel):
    razonamiento: str = Field(description="Explicación breve, antes de clasificar")
    sentimiento: Literal["POSITIVA", "NEGATIVA", "NEUTRA"]
    requiere_asistencia: bool


load_dotenv()
client = genai.Client(api_key=os.getenv("API_KEY_GOOGLE"))
MODEL = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")

respuesta = client.models.generate_content(
    model=MODEL,
    contents="No está chida, tiene muy poca potencia. Y mi producto llegó roto",
    config=types.GenerateContentConfig(
        system_instruction="Eres especialista en análisis de opiniones de productos.",
        response_mime_type="application/json",
        response_schema=Analisis,
    ),
)

analisis = Analisis.model_validate_json(respuesta.text)   # valida tipos y valores
print(analisis.sentimiento, analisis.requiere_asistencia)
print(analisis.razonamiento)
