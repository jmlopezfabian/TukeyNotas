# Historial de juguete: 10,000 mensajes
historial = [{"role": "user", "message": f"Opinión {i}: todo bien"} for i in range(10_000)]
historial[4321]["message"] = "Opinión 4321: la lavadora llegó rota"


def leer_ultimos(n: int = 10) -> str:
    """Regresa los últimos n mensajes (tail) y avisa cuántos hay."""
    n = max(1, min(n, 50))                       # tope: nunca regresa todo
    lineas = [m["message"] for m in historial[-n:]]
    aviso = f"[Mostrando los últimos {len(lineas)} de {len(historial)}]"
    return "\n".join(lineas + [aviso])


def buscar_mensajes(palabra: str, desde: int = 0, limite: int = 5) -> str:
    """Busca una palabra desde un índice. Regresa máximo `limite` mensajes."""
    hallados = [(i, m["message"]) for i, m in enumerate(historial)
                if i >= desde and palabra.lower() in m["message"].lower()]
    lineas = [f"{i}: {texto}" for i, texto in hallados[:limite]]
    aviso = f"[{len(lineas)} de {len(hallados)} coincidencias]"
    return "\n".join(lineas + [aviso])


print(leer_ultimos(3))
print(buscar_mensajes("rota"))
