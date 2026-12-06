"""Lo que el modelo ve de una tool. No llama a la API."""
import importlib
import json
from google.genai import types

tools = importlib.import_module("14_tools_opiniones")

# 1) A mano: un diccionario con nombre, descripción y parámetros (JSON Schema)
a_mano = types.FunctionDeclaration(
    name="contar_opiniones",
    description="Cuenta las opiniones con un sentimiento.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "sentimiento": {"type": "string", "enum": ["POSITIVA", "NEGATIVA", "NEUTRA"]},
            "producto": {"type": "string", "description": "Ej. lavadora"},
        },
        "required": ["sentimiento"],
    },
)

# 2) Desde la función: el SDK lee el nombre, los type hints y el docstring
desde_funcion = types.FunctionDeclaration.from_callable_with_api_option(
    callable=tools.contar_opiniones, use_json_schema=True
)

for declaracion in (a_mano, desde_funcion):
    print(json.dumps(declaracion.model_dump(exclude_none=True), indent=2, ensure_ascii=False))
    print("-" * 40)
