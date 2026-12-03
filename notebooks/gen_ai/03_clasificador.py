import os
import pandas as pd
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("API_KEY_GOOGLE"))
MODEL = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")

opiniones = [
    "Es un excelente producto, sus controles son fáciles y ahorra agua.",
    "1 año con ella, es buena lavando pero se desprograma continuamente.",
    "Super maaaaaal, no aguantó mi cobija de tigre de 50 kg",
]

filas = []
for opinion in opiniones:
    prompt = f"""
Eres un experto en análisis de opiniones de productos.

Desglosa la opinión en:
- Sentimiento: POSITIVO, NEGATIVO o NEUTRO
- Requiere atención al cliente: SI o NO
- Coincide con la descripción: NO cuando la queja pide algo que el producto
  nunca prometió; SI en cualquier otro caso

<descripcion_producto>
Lavadora de carga superior. Capacidad máxima: 22 kg.
</descripcion_producto>

<formato_de_salida>
Responde únicamente SENTIMIENTO,ATENCION,COINCIDE
Ejemplo 1: POSITIVO,NO,SI
Ejemplo 2: NEGATIVO,SI,SI
</formato_de_salida>

<opinion>
{opinion}
</opinion>
"""
    respuesta = client.models.generate_content(model=MODEL, contents=prompt)
    filas.append([campo.strip() for campo in respuesta.text.split(",")])

df = pd.DataFrame(filas, columns=["sentimiento", "atencion", "coincide"])
df.insert(0, "opinion", opiniones)
print(df)
