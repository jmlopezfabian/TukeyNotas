import importlib
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

hoy = importlib.import_module("14_tools_opiniones").hoy

load_dotenv()
client = genai.Client(api_key=os.getenv("API_KEY_GOOGLE"))
MODEL = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")
config = types.GenerateContentConfig(
    tools=[hoy],                                         # paso 1: declarar la tool
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)

historial = [types.Content(role="user", parts=[types.Part(text="¿Cuántos días faltan para Navidad?")])]

# Paso 2: el modelo decide. No contesta: pide una llamada
respuesta = client.models.generate_content(model=MODEL, contents=historial, config=config)
llamada = respuesta.function_calls[0]
print("El modelo pide:", llamada.name, llamada.args, "id:", llamada.id)

# Paso 3: NUESTRO código ejecuta la función
resultado = hoy()
print("Nuestro código regresa:", resultado)

# Paso 4: devolvemos la petición y el resultado, con el mismo id
historial.append(respuesta.candidates[0].content)       # completo, sin reconstruirlo
historial.append(types.Content(role="user", parts=[types.Part(
    function_response=types.FunctionResponse(
        id=llamada.id, name=llamada.name, response={"result": resultado}
    )
)]))
respuesta = client.models.generate_content(model=MODEL, contents=historial, config=config)
print("Respuesta final:", respuesta.text)
