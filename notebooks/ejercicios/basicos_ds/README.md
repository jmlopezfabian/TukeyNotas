# Ejercicios básicos — Camino a Ciencia de Datos

Estos 5 ejercicios repasan lo visto hasta ahora: **variables y tipos de datos**,
**entrada/salida**, **operadores aritméticos**, **operadores de comparación**,
**operadores lógicos**, **if/elif/else**, **comandos de terminal** y **acceso a
listas/cadenas por índice y slices**.

Van de menor a mayor dificultad, y el último junta todo lo anterior en un
mini reporte. No necesitas `for` ni funciones propias todavía — ninguno los
requiere.

## Cómo trabajar cada ejercicio

1. Lee el contexto y las tareas.
2. Abre el archivo `.py` correspondiente (ya tiene comentarios guía con los
   pasos, tienes que completar el código debajo de cada uno).
3. Ejecuta el script desde la terminal:
   ```bash
   python3 nombre_del_archivo.py
   ```
4. Compara tu salida con el "resultado esperado" de cada ejercicio.

---

## Ejercicio 1 — Preparar el entorno de trabajo

**Contexto:** antes de analizar cualquier dataset, organizas tu carpeta de
trabajo desde la terminal.

**Tareas (terminal):**
1. Usa `pwd` para confirmar en qué carpeta estás.
2. Crea una carpeta llamada `proyecto_ds` con `mkdir`.
3. Crea el archivo del ejercicio dentro de esa carpeta sin necesidad de
   entrar en ella: `touch proyecto_ds/variables_dataset.py`.
4. Usa `ls proyecto_ds` para confirmar que el archivo se creó.
5. Copia el contenido de `01_variables_dataset.py` (de esta carpeta) dentro
   del archivo que acabas de crear, complétalo y ejecútalo.

**Tareas (Python) — `01_variables_dataset.py`:**
Estás guardando los metadatos de un dataset llamado `ventas.csv`.
- Declara variables para: nombre del dataset (str), número de filas (int),
  número de columnas (int) y tamaño en MB (float).
- Imprime cada una con `print()`, combinando texto y variable.
- Usa `type()` para confirmar el tipo de cada variable.

**Resultado esperado (aprox):**
```
Dataset: ventas.csv
Filas: 1200
Columnas: 8
Tamaño (MB): 3.4
<class 'str'>
<class 'int'>
<class 'int'>
<class 'float'>
```

---

## Ejercicio 2 — Registrar una venta

**Contexto:** simulas la captura de un dato de un dataset de ventas: cada
vez que alguien compra algo, alguien tiene que teclear esa fila.

**Tareas — `02_encuesta_venta.py`:**
- Pide con `input()`: nombre del producto, precio unitario y cantidad
  comprada. Recuerda que `input()` siempre devuelve `str`, así que convierte
  lo necesario con `int()`/`float()`.
- Calcula el `total = precio * cantidad`.
- Calcula el total con impuesto del 16%: `total_con_impuesto = total * 1.16`.
- Imprime un resumen con `print()`, combinando texto y variables separados
  por comas (igual que en el Ejercicio 1).

**Ejemplo de ejecución:**
```
Producto: Teclado
Precio unitario: 350.0
Cantidad: 2
Total: 700.0
Total con impuesto: 812.0
```

---

## Ejercicio 3 — Detector de lecturas sospechosas

**Contexto:** un sensor de temperatura registra datos para un dataset
meteorológico. Antes de guardar cada lectura, un pequeño script decide si el
valor es válido o si huele a error del sensor.

**Tareas — `03_clasificador_sensor.py`:**
- Pide con `input()` una temperatura (conviértela a `float`).
- Clasifícala así, usando `if/elif/else` y al menos un operador lógico
  (`and`, `or` o `not`):
  - Menor a -50 **o** mayor a 60 → `"Valor sospechoso, posible error de sensor"`
  - Entre -50 (incluido) y 0 (sin incluir) → `"Bajo cero"`
  - Entre 0 (incluido) y 35 (incluido) → `"Rango normal"`
  - Mayor a 35 → `"Calor extremo, revisar"`
- Imprime el resultado.

**Prueba tu script con al menos 3 valores distintos** (uno normal, uno
extremo, uno bajo cero) para confirmar que cada rama funciona.

---

## Ejercicio 4 — Explorando una fila de un dataset

**Contexto:** tienes una fila de un dataset de estudiantes, ya cargada como
lista. Todavía no sabemos recorrer listas con `for`, así que la exploramos
accediendo a sus elementos por índice y con slices.

**Tareas — `04_fila_dataset.py`:**
Ya tienes definida en el archivo:
```python
fila = ["Ana García", 23, 8.7, "Ingeniería en Datos", "activo"]
```
- Imprime por separado, con una etiqueta descriptiva, cada campo accediendo
  por su índice (`fila[0]`, `fila[1]`, ...).
- Imprime el último elemento usando índice negativo (`fila[-1]`).
- Usa un slice para obtener e imprimir solo los primeros 3 campos:
  `fila[0:3]`.
- El primer campo es un nombre completo (`"Ana García"`). Usando slicing
  sobre ese string, extrae e imprime solo `"Ana"` (pista: cuenta las letras
  o usa `.find(" ")` si ya lo conoces; si no, cuenta a mano el índice donde
  termina el nombre).
- Usa `type()` sobre dos elementos distintos de `fila` para comprobar que
  una lista puede mezclar tipos de datos.

---

## Ejercicio 5 — Mini reporte de calificaciones (integrador)

**Contexto:** cierras el ciclo: capturas un nombre, tienes una lista fija de
calificaciones, calculas el promedio sin usar `for` (accediendo a cada
posición) y clasificas el resultado.

**Tareas — `05_reporte_calificaciones.py`:**
Ya tienes definida en el archivo:
```python
calificaciones = [8.5, 9.0, 7.5, 10.0, 6.0]
```
- Pide con `input()` el nombre del estudiante.
- Calcula `suma` sumando los 5 elementos accediendo uno por uno con su
  índice (`calificaciones[0] + calificaciones[1] + ...`).
- Calcula `promedio = suma / len(calificaciones)`.

  > **`len()` — nueva función:** `len()` devuelve cuántos elementos tiene
  > una lista (o cuántos caracteres tiene un string). Se usa así:
  > `len(calificaciones)`. Como la lista tiene 5 números, `len(calificaciones)`
  > vale `5` — es lo mismo que escribir `/ 5`, pero así funciona aunque la
  > lista cambie de tamaño más adelante.
- Clasifica el promedio con `if/elif/else`:
  - `>= 9` → `"Excelente"`
  - `>= 7` → `"Bueno"`
  - `>= 6` → `"Regular"`
  - menor a `6` → `"Reprobado"`
- Imprime un reporte final con `print()`, combinando texto y variables
  separados por comas, por ejemplo:
```
Reporte de Ana:
Calificaciones: [8.5, 9.0, 7.5, 10.0, 6.0]
Promedio: 8.3
Resultado: Bueno
```
