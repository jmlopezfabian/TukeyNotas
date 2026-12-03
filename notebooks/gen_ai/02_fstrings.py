opinion = "Lava bien, pero se desprograma."

# f-string: se rellena EN ESTA LÍNEA, así que `opinion` ya debe existir
print(f"Analiza esta opinión: {opinion}")

# Plantilla normal (sin f): se rellena después, con .format()
PLANTILLA = "Analiza esta opinión: {opinion}"
for texto in ["Excelente lavadora.", "Llegó rota."]:
    print(PLANTILLA.format(opinion=texto))
