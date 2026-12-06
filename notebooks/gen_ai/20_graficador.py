import os
from dotenv import load_dotenv
from google import genai
import pandas as pd
import traceback

load_dotenv()

GOOGLE_API_KEY = os.getenv("API_KEY_GOOGLE")

client = genai.Client(api_key=GOOGLE_API_KEY)

peticion_usuario = input("Cual es tu pregunta?: ")

df = pd.read_csv("data/StudentsPerformance.csv")

historial_mensajes = [peticion_usuario]

namespace = {
    "df": df
}

intentos = 0   # sin tope, un error que no sabe arreglar es un ciclo infinito

while peticion_usuario != "SALIDA":
    prompt = f"""
    Eres un experto en visualizacion y analisis de datos, tu tarea es generar
    codigo python que genere la mejor visualización para responder la pregunta del
    usuario. Tienes que generar codigo python utilizando matplotlib.

    Tu codigo debe contemplar guardar la visualización en una carpeta llamada images/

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

    respuesta_llm = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt).text
    historial_mensajes.append(respuesta_llm)

    try:
        exec(respuesta_llm, namespace)   # PELIGRO: corre en nuestro proceso, con nuestros permisos
        intentos = 0
        peticion_usuario = input("")
        historial_mensajes.append(peticion_usuario)
    except Exception as exc:

        error_tipo = type(exc).__name__
        error_mensaje = str(exc)
        traza_texto = traceback.format_exc()

        mensaje_validacion = f"Mensaje de error: {error_mensaje} Error tipo: {error_tipo} Traza_texto: {traza_texto}"
        print(mensaje_validacion)
        historial_mensajes.append(mensaje_validacion)

        intentos = intentos + 1
        if intentos == 3:
            print("No pude arreglarlo en 3 intentos. Haz otra pregunta.")
            intentos = 0
            peticion_usuario = input("")
            historial_mensajes.append(peticion_usuario)
