import os
import shutil
from dotenv import load_dotenv
from google import genai
from google.genai import types
import pandas as pd
import traceback

load_dotenv()

GOOGLE_API_KEY = os.getenv("API_KEY_GOOGLE")

client = genai.Client(api_key=GOOGLE_API_KEY)

peticion_usuario = input("Cual es tu pregunta?: ")

df = pd.read_csv("data/StudentsPerformance.csv")

historial_mensajes = [peticion_usuario]

namespace = {
    "df": df.copy()   # una copia: que el codigo del LLM no cambie nuestro df
}

MAX_VUELTAS = 4
imagen_final = None    # la ultima version que SI funciono
revision = []          # cuando hay grafica, aqui va la imagen para que el LLM la vea

os.makedirs("images", exist_ok=True)

for vuelta in range(1, MAX_VUELTAS + 1):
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
        print(f"[{vuelta}] El LLM revisó su gráfica y dice que ya está bien")
        break

    historial_mensajes.append(respuesta_llm)

    if os.path.exists("images/grafica.png"):
        os.remove("images/grafica.png")   # que no cuente una imagen vieja

    try:
        exec(respuesta_llm, namespace)
        if not os.path.exists("images/grafica.png"):
            raise FileNotFoundError("Tu codigo corrio, pero no guardo images/grafica.png")
    except Exception as exc:

        error_tipo = type(exc).__name__
        error_mensaje = str(exc)
        traza_texto = traceback.format_exc()

        mensaje_validacion = f"Mensaje de error: {error_mensaje} Error tipo: {error_tipo} Traza_texto: {traza_texto}"
        print(f"[{vuelta}]", mensaje_validacion)
        historial_mensajes.append(mensaje_validacion)   # feedback externo 1: el error
        revision = []
        continue

    imagen_final = f"images/grafica_v{vuelta}.png"
    shutil.copy("images/grafica.png", imagen_final)    # guardamos cada version para compararlas
    print(f"[{vuelta}] Guardé {imagen_final}")

    imagen = types.Part.from_bytes(data=open("images/grafica.png", "rb").read(), mime_type="image/png")
    revision = [imagen, """
    Esta es la imagen que genero tu codigo. Revisala contra la pregunta del usuario:
    - Responde lo que se pidio?
    - Se lee bien? Titulo, nombres de ejes, leyenda, textos encimados o cortados.
    - El tipo de grafica facilita la comparacion?
    Si ya esta bien, responde solo la palabra LISTO.
    Si no, responde solo con el codigo completo corregido.
    """]                                               # feedback externo 2: la imagen

print("Gráfica final:", imagen_final)
