import importlib
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

query_dataset = importlib.import_module("12_tool_sql").query_dataset
FUNCIONES = {"query_dataset": query_dataset}     # lista blanca

load_dotenv()
client = genai.Client(api_key=os.getenv("API_KEY_GOOGLE"))
MODEL = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")
config = types.GenerateContentConfig(
    system_instruction="Eres analista de ventas. Usa las herramientas.",
    tools=[query_dataset],                       # el SDK lee nombre, tipos y docstring
    automatic_function_calling=types.AutomaticFunctionCallingConfig(
        disable=True                             # queremos ver el ciclo a mano
    ),
)

pregunta = types.Part(text="Dame las ventas por mes de 2023")
historial = [types.Content(role="user", parts=[pregunta])]

for _ in range(5):                               # tope de vueltas: evita ciclos infinitos
    respuesta = client.models.generate_content(
        model=MODEL, contents=historial, config=config
    )
    if not respuesta.function_calls:             # ya no pide tools: terminó
        print(respuesta.text)
        break
    historial.append(respuesta.candidates[0].content)      # lo que pidió el modelo
    partes = []
    for llamada in respuesta.function_calls:
        print("El modelo pide:", llamada.name, llamada.args)
        resultado = FUNCIONES[llamada.name](**llamada.args)  # NUESTRO código
        partes.append(types.Part.from_function_response(
            name=llamada.name, response={"result": resultado}
        ))
    historial.append(types.Content(role="user", parts=partes))  # el resultado
else:
    print("Se alcanzó el tope de vueltas sin respuesta final")
