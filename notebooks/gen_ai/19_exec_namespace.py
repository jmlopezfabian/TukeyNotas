"""exec() ejecuta un string como código de Python. El namespace es un diccionario:
lo que pongas ahí lo ve el código, y lo que el código cree queda ahí."""

codigo = """
print(a)
variable_interna = "adios"
"""

namespace = {"a": "HOLA"}          # entra: el código puede usar `a`
exec(codigo, namespace)            # imprime HOLA

print(namespace["variable_interna"])   # sale: adios
