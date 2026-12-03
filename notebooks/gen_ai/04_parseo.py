# Respuestas simuladas: así puede contestar el modelo a la MISMA instrucción
respuestas = [
    "POSITIVO,NO,SI",
    " NEGATIVO, SI, SI\n",                       # espacios y salto de línea
    "Claro, aquí está el análisis: NEGATIVO",    # texto extra y faltan campos
]

for r in respuestas:
    campos = [c.strip() for c in r.split(",")]
    if len(campos) == 3 and campos[0] in {"POSITIVO", "NEGATIVO", "NEUTRO"}:
        print("ok      ", campos)
    else:
        print("inválida", campos)
