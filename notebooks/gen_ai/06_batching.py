import os
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel


class Analisis(BaseModel):
    id: int                                      # para emparejar con la opinión
    razonamiento: str
    sentimiento: Literal["POSITIVA", "NEGATIVA", "NEUTRA"]
    requiere_asistencia: bool


opiniones = [
    "Buenos materiales por el precio, me gustaría que tuviera más potencia.",
    "Pensé que no tenía potencia pero sí la tiene, vale lo que cuesta.",
    "No está chida, tiene muy poca potencia. Y mi producto llegó roto",
]

# Cada opinión va numerada y delimitada dentro de UN solo prompt
lote = "\n".join(
    f'<opinion id="{i}">{texto}</opinion>' for i, texto in enumerate(opiniones)
)

load_dotenv()
client = genai.Client(api_key=os.getenv("API_KEY_GOOGLE"))
respuesta = client.models.generate_content(
    model=os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite"),
    contents=lote,
    config=types.GenerateContentConfig(
        system_instruction="Analiza CADA opinión por separado y conserva su id.",
        response_mime_type="application/json",
        response_schema=list[Analisis],
    ),
)

analisis = {a.id: a for a in respuesta.parsed}
assert set(analisis) == set(range(len(opiniones))), "Faltan o sobran opiniones"
for i, texto in enumerate(opiniones):
    print(analisis[i].sentimiento, "|", texto)
