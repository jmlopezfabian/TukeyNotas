"""Tools de juguete sobre opiniones de productos. No usan la API: se prueban solas."""
from datetime import date
from typing import Literal

MAX_FILAS = 5

OPINIONES = [
    {"id": 1, "producto": "lavadora", "sentimiento": "NEGATIVA", "texto": "Se desprograma a la mitad del ciclo"},
    {"id": 2, "producto": "lavadora", "sentimiento": "POSITIVA", "texto": "Lava bien y hace poco ruido"},
    {"id": 3, "producto": "licuadora", "sentimiento": "NEGATIVA", "texto": "Tiene muy poca potencia y llegó rota"},
    {"id": 4, "producto": "lavadora", "sentimiento": "NEGATIVA", "texto": "Fuga de agua desde la primera semana"},
    {"id": 5, "producto": "licuadora", "sentimiento": "POSITIVA", "texto": "Tritura hielo sin problema"},
    {"id": 6, "producto": "lavadora", "sentimiento": "NEUTRA", "texto": "Cumple, aunque tarda mucho"},
    {"id": 7, "producto": "lavadora", "sentimiento": "NEGATIVA", "texto": "El tambor hace un ruido metálico"},
    {"id": 8, "producto": "lavadora", "sentimiento": "NEGATIVA", "texto": "No centrifuga bien"},
    {"id": 9, "producto": "lavadora", "sentimiento": "NEGATIVA", "texto": "La puerta no cierra"},
    {"id": 10, "producto": "lavadora", "sentimiento": "NEGATIVA", "texto": "Marca error E21 cada semana"},
]

Sentimiento = Literal["POSITIVA", "NEGATIVA", "NEUTRA"]


def hoy() -> str:
    """Regresa la fecha de hoy en formato AAAA-MM-DD."""
    return date.today().isoformat()


def contar_opiniones(sentimiento: Sentimiento, producto: str | None = None) -> int:
    """Cuenta las opiniones con un sentimiento.

    Args:
        sentimiento: POSITIVA, NEGATIVA o NEUTRA.
        producto: nombre del producto en minúsculas, por ejemplo "lavadora".
            Si no se da, cuenta todos los productos.
    """
    return sum(
        1 for o in OPINIONES
        if o["sentimiento"] == sentimiento and producto in (None, o["producto"])
    )


def buscar_opiniones(producto: str, sentimiento: Sentimiento | None = None) -> str:
    """Busca opiniones de un producto. Regresa id y texto, como máximo 5.

    Args:
        producto: nombre del producto en minúsculas, por ejemplo "lavadora".
        sentimiento: si se da, filtra por POSITIVA, NEGATIVA o NEUTRA.
    """
    filas = [
        o for o in OPINIONES
        if o["producto"] == producto and sentimiento in (None, o["sentimiento"])
    ]
    if not filas:
        productos = sorted({o["producto"] for o in OPINIONES})
        return f"Sin resultados. Productos válidos: {', '.join(productos)}"
    texto = "\n".join(f"[{o['id']}] {o['texto']}" for o in filas[:MAX_FILAS])
    if len(filas) > MAX_FILAS:
        texto += f"\n[Mostrando {MAX_FILAS} de {len(filas)}. Usa contar_opiniones para el total]"
    return texto


def contactar_usuario(id_opinion: int, mensaje: str) -> str:
    """Envía un mensaje al cliente que escribió una opinión.

    Args:
        id_opinion: id de la opinión, tal como lo regresa buscar_opiniones.
        mensaje: texto breve y amable para el cliente.
    """
    id_opinion = int(id_opinion)            # en JSON el modelo puede mandar 1.0 en vez de 1
    if id_opinion not in {o["id"] for o in OPINIONES}:
        return f"ERROR: no existe la opinión {id_opinion}"
    return f"Mensaje enviado al autor de la opinión {id_opinion}"   # de juguete: no envía nada


if __name__ == "__main__":
    print(hoy())
    print(contar_opiniones("NEGATIVA", "lavadora"))
    print(buscar_opiniones("lavadora", "NEGATIVA"))
    print(buscar_opiniones("refrigerador"))
    print(contactar_usuario(99, "Hola"))
