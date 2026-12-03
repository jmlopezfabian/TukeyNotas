import sqlite3
import pandas as pd

MAX_FILAS = 15

# Base de juguete: una venta por día de 2023
con = sqlite3.connect(":memory:")
fechas = pd.date_range("2023-01-01", "2023-12-31", freq="D").strftime("%Y-%m-%d")
ventas = pd.DataFrame({"fecha": fechas, "monto": range(len(fechas))})
ventas.to_sql("ventas", con, index=False)
con.execute("PRAGMA query_only = ON")            # solo lectura a partir de aquí


def query_dataset(sent_sql: str) -> str:
    """Ejecuta un SELECT (SQLite) sobre ventas(fecha TEXT, monto INTEGER).

    Regresa como máximo 15 filas. Si hay más, lo avisa: agrupa o filtra en el SQL.
    """
    try:
        df = pd.read_sql_query(sent_sql, con)
    except Exception as error:
        return f"ERROR: {error}"                 # el agente puede leerlo y corregir
    texto = df.head(MAX_FILAS).to_string(index=False)
    if df.shape[0] > MAX_FILAS:
        texto += f"\n[Mostrando {MAX_FILAS} de {df.shape[0]} filas. Agrupa o filtra]"
    return texto


if __name__ == "__main__":
    print(query_dataset("SELECT * FROM ventas"))
    print(query_dataset(
        "SELECT substr(fecha, 1, 7) AS mes, SUM(monto) AS total "
        "FROM ventas GROUP BY mes"
    ))
    print(query_dataset("DELETE FROM ventas"))
