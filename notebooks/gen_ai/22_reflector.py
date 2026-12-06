import os
import shutil
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
import pandas as pd
import traceback

load_dotenv()

GOOGLE_API_KEY = os.getenv("API_KEY_GOOGLE")

client = genai.Client(api_key=GOOGLE_API_KEY)

PUBLICO = "la directora de la escuela, que no es analista de datos"


class Critica(BaseModel):
    razonamiento: str = Field(description="Que ves en la grafica, antes de calificar")
    responde_peticion: bool = Field(description="Muestra justo lo que se pidio")
    titulo_y_ejes: bool = Field(description="Titulo que dice la conclusion y ejes con nombre")
    legible: bool = Field(description="Sin textos encimados ni cortados; la leyenda no tapa datos")
    para_el_publico: bool = Field(description=f"La entiende {PUBLICO}")
    problemas: list[str] = Field(description="Cambios concretos que harias. Vacia si todo esta bien")


peticion_usuario = input("Cual es tu pregunta?: ")

df = pd.read_csv("data/StudentsPerformance.csv")

historial_mensajes = [peticion_usuario]

namespace = {
    "df": df.copy()
}

MAX_VUELTAS = 4
imagen_final = None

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

    # ---------- GENERADOR ----------
    respuesta_llm = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt).text
    historial_mensajes.append(respuesta_llm)

    if os.path.exists("images/grafica.png"):
        os.remove("images/grafica.png")

    try:
        exec(respuesta_llm, namespace)
        if not os.path.exists("images/grafica.png"):
            raise FileNotFoundError("Tu codigo corrio, pero no guardo images/grafica.png")
    except Exception as exc:
        # Si el codigo truena no gastamos en el reflector: el error ya es el feedback
        error_tipo = type(exc).__name__
        error_mensaje = str(exc)
        traza_texto = traceback.format_exc()

        mensaje_validacion = f"Mensaje de error: {error_mensaje} Error tipo: {error_tipo} Traza_texto: {traza_texto}"
        print(f"[{vuelta}]", mensaje_validacion)
        historial_mensajes.append(mensaje_validacion)
        continue

    imagen_final = f"images/grafica_v{vuelta}.png"
    shutil.copy("images/grafica.png", imagen_final)

    # ---------- REFLECTOR: otra llamada, otro rol, contexto limpio ----------
    # No ve el codigo ni el historial: solo la imagen y la peticion, como la directora.
    imagen = types.Part.from_bytes(data=open("images/grafica.png", "rb").read(), mime_type="image/png")
    respuesta_reflector = client.models.generate_content(
        model="gemini-3.5-flash-lite",   # idealmente, OTRO modelo
        contents=[imagen, f"Peticion original: {peticion_usuario}\nPublico: {PUBLICO}"],
        config=types.GenerateContentConfig(
            system_instruction="Eres revisor de visualizaciones de datos. Eres exigente y concreto. "
                               "No escribes codigo: solo dices que cambiar y por que. "
                               "Critica solo lo que ves en la imagen; si no estas seguro de un valor, no lo afirmes.",
            response_mime_type="application/json",
            response_schema=Critica,
        ),
    )
    critica = Critica.model_validate_json(respuesta_reflector.text)
    print(f"[{vuelta}]", critica.model_dump(exclude={"razonamiento"}))

    if critica.responde_peticion and critica.titulo_y_ejes and critica.legible and critica.para_el_publico:
        print(f"[{vuelta}] Aprobada por el reflector")
        break

    mensaje_reflector = "Un revisor vio tu grafica y pide estos cambios:\n- " + "\n- ".join(critica.problemas)
    mensaje_reflector += f"\nLa peticion sigue siendo: {peticion_usuario}\nSi un cambio la contradice, no lo hagas."
    historial_mensajes.append(mensaje_reflector)

print("Gráfica final:", imagen_final)
