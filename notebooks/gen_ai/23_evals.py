import os
import re
import shutil
import time
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
import pandas as pd

load_dotenv()

GOOGLE_API_KEY = os.getenv("API_KEY_GOOGLE")

# Son muchas llamadas: si Gemini esta saturado (503) o pasamos el limite del free tier (429),
# el cliente espera y reintenta antes de rendirse.
client = genai.Client(
    api_key=GOOGLE_API_KEY,
    http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=6, initial_delay=10, max_delay=60)),
)

df = pd.read_csv("data/StudentsPerformance.csv")
os.makedirs("images", exist_ok=True)

PETICIONES = [
    "Cual fue el genero que saco mayor nota en matematicas?",
    "Compara las calificaciones de las tres materias segun el nivel educativo de los padres.",
    "El curso de preparacion mejora las calificaciones? Muestralo para las tres materias.",
    "Que tan relacionadas estan las calificaciones de lectura y escritura?",
    "Como cambio el promedio de matematicas año con año?",   # no hay año: que hace el agente?
]

REVISA = """
Esta es la imagen que genero tu codigo. Revisala contra la pregunta del usuario:
- Responde lo que se pidio?
- Se lee bien? Titulo, nombres de ejes, leyenda, textos encimados o cortados.
- El tipo de grafica facilita la comparacion?
Si ya esta bien, responde solo la palabra LISTO.
Si no, responde solo con el codigo completo corregido.
"""


def graficar(peticion_usuario, nombre, max_vueltas):
    """El ciclo de 21_self_reflection.py. Con max_vueltas=1 es el graficador sin reflexion."""
    historial_mensajes = [peticion_usuario]
    namespace = {"df": df.copy()}
    revision = []
    resultado = {"imagen": None, "codigo": "", "vueltas": 0}

    for vuelta in range(1, max_vueltas + 1):
        prompt = f"""
        Eres un experto en visualizacion y analisis de datos, tu tarea es generar
        codigo python que genere la mejor visualización para responder la pregunta del
        usuario. Tienes que generar codigo python utilizando matplotlib.

        Tu codigo debe guardar la visualización en images/grafica.png

        El dataframe ya esta cargado en el entorno, como una variable llamada 'df'

        Reglas:
        - Solo debes de dar el codigo python, tu salida pasara a ejecutarse directamente, no utilices caracteres
        invalidos en la salida
        - No agregues los caracteres ``` al inicio de tu codigo
        - No importes una libreria de visualizacion diferente a matplotlib, no estan instaladas

        Esta es el mensaje actual del usuario:
        {peticion_usuario}

        Aqui tienes una vista de las primeras 5 filas del conjunto de datos que vas a
        visualizar
        {df.head()}

        Aqui tienes el historial de mensajes de la sesion:
        {historial_mensajes}
        """
        respuesta_llm = client.models.generate_content(model="gemini-3.5-flash-lite", contents=[prompt] + revision).text
        if respuesta_llm.strip().startswith("LISTO"):
            break
        historial_mensajes.append(respuesta_llm)

        if os.path.exists("images/grafica.png"):
            os.remove("images/grafica.png")
        try:
            exec(respuesta_llm, namespace)
            if not os.path.exists("images/grafica.png"):
                raise FileNotFoundError("Tu codigo corrio, pero no guardo images/grafica.png")
        except Exception as exc:
            mensaje_validacion = f"Mensaje de error: {exc} Error tipo: {type(exc).__name__}"
            print(f"  [{vuelta}]", mensaje_validacion[:150])
            historial_mensajes.append(mensaje_validacion)
            revision = []
            continue

        imagen_final = f"images/{nombre}_v{vuelta}.png"
        shutil.copy("images/grafica.png", imagen_final)
        open(f"images/{nombre}_v{vuelta}.py", "w").write(respuesta_llm)   # para poder leerlo
        resultado = {"imagen": imagen_final, "codigo": respuesta_llm, "vueltas": vuelta}
        imagen = types.Part.from_bytes(data=open(imagen_final, "rb").read(), mime_type="image/png")
        revision = [imagen, REVISA]

    return resultado


class Veredicto(BaseModel):
    razonamiento: str = Field(description="Compara las dos graficas antes de decidir")
    mejor: Literal["A", "B", "EMPATE"]


def juez(peticion_usuario, imagen_a, imagen_b):
    """Comparacion por pares: cual responde mejor la peticion? Regresa 'A', 'B' o 'EMPATE'."""
    respuesta = client.models.generate_content(
        model="gemini-3.5-flash-lite",   # idealmente, OTRO modelo
        contents=["Grafica A:", types.Part.from_bytes(data=open(imagen_a, "rb").read(), mime_type="image/png"),
                  "Grafica B:", types.Part.from_bytes(data=open(imagen_b, "rb").read(), mime_type="image/png"),
                  f"Peticion: {peticion_usuario}\nCual la responde mejor y se lee mejor?"],
        config=types.GenerateContentConfig(
            system_instruction="Eres juez de visualizaciones de datos. Ignora el tamaño y los colores; "
                               "fijate en si responde la peticion y si se lee sin esfuerzo.",
            response_mime_type="application/json",
            response_schema=Veredicto,
        ),
    )
    return Veredicto.model_validate_json(respuesta.text).mejor


filas = []
for i, peticion_usuario in enumerate(PETICIONES, 1):
    print(f"\n=== {i}. {peticion_usuario}")
    sin = graficar(peticion_usuario, f"eval{i}_sin", max_vueltas=1)
    con = graficar(peticion_usuario, f"eval{i}_con", max_vueltas=4)

    for r in (sin, con):
        r["hay_imagen"] = r["imagen"] is not None                                      # objetivo
        r["inventa"] = bool(re.search(r"random|simul|fake|ficticio|invent", r["codigo"], re.I))   # objetivo

    # Subjetivo: el juez, DOS veces con el orden invertido, por el sesgo de posicion
    ganador = "—"
    if sin["hay_imagen"] and con["hay_imagen"]:
        primera = juez(peticion_usuario, sin["imagen"], con["imagen"])   # A = sin reflexion
        segunda = juez(peticion_usuario, con["imagen"], sin["imagen"])   # A = con reflexion
        if primera == "B" and segunda == "A":
            ganador = "con reflexion"
        elif primera == "A" and segunda == "B":
            ganador = "sin reflexion"
        else:
            ganador = "empate o inconsistente"

    filas.append((i, sin, con, ganador))
    time.sleep(60)   # el free tier de Gemini permite 15 llamadas por minuto

print("\n  #  sin: imagen inventa | con: imagen inventa vueltas | juez")
for i, sin, con, ganador in filas:
    print(f"  {i}        {sin['hay_imagen']:d}       {sin['inventa']:d}  |"
          f"        {con['hay_imagen']:d}       {con['inventa']:d}       {con['vueltas']}  | {ganador}")
