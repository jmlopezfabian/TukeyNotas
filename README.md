# Clases DS Tukey

Notas, código y ejercicios del curso de Ciencia de Datos. Cada módulo corresponde a un tema visto en clase e incluye el notebook de trabajo correspondiente.

## Módulos

### Bases de Python

| # | Módulo | Página |
|---|--------|--------|
| B1 | Línea de Comandos | [terminal.html](docs/terminal.html) |
| B2 | Variables y Tipos de Datos | [variables.html](docs/variables.html) |
| B3 | Entrada y Salida de Datos | [entrada-salida.html](docs/entrada-salida.html) |
| B4 | Operadores Aritméticos | [operadores.html](docs/operadores.html) |
| B5 | Git y GitHub | [git-basico.html](docs/git-basico.html) |
| B6 | Condicionales | [condicionales.html](docs/condicionales.html) |
| B7 | Listas y Bucle for | [listas-cadenas.html](docs/listas-cadenas.html) |

### Ciencia de Datos

| # | Módulo | Página | Notebook |
|---|--------|--------|----------|
| 01 | NumPy | [numpy.html](docs/numpy.html) | [numpy.ipynb](notebooks/fundamentos/numpy.ipynb) |
| 02 | Visualización de Datos | [visualizacion.html](docs/visualizacion.html) | [matplotlib.ipynb](notebooks/fundamentos/matplotlib.ipynb) |
| 03 | Análisis Exploratorio (EDA) | [eda.html](docs/eda.html) | [notebook.ipynb](notebooks/eda/notebook.ipynb) |
| 04 | Regresión Lineal Simple | [regresion-simple.html](docs/regresion-simple.html) | [regresion.ipynb](notebooks/regresion/regresion.ipynb) |
| 05 | Gradiente Descendente | [gradiente.html](docs/gradiente.html) | [gradiente.ipynb](notebooks/regresion/gradiente.ipynb) |
| 06 | Regresión con Statsmodels | [regresion-statsmodels.html](docs/regresion-statsmodels.html) | [regresion_lib.ipynb](notebooks/regresion/regresion_lib.ipynb) |
| 07 | Regresión Avanzada | [regresion-avanzada.html](docs/regresion-avanzada.html) | [regresion_final.ipynb](notebooks/regresion/regresion_final.ipynb) |
| 08 | Pruebas de Hipótesis | [pruebas-hipotesis.html](docs/pruebas-hipotesis.html) | [pruebas_hipotesis.ipynb](notebooks/estadistica/pruebas_hipotesis.ipynb) |
| 12 | Regresión Logística | [regresion-logistica.html](docs/regresion-logistica.html) | [regresion_logistica.ipynb](notebooks/regresion_logistica/regresion_logistica.ipynb), [regresion_logistica2.ipynb](notebooks/regresion_logistica/regresion_logistica2.ipynb) |
| 13 | Interpretación de Coeficientes (Logística) | [interpretacion-logistica.html](docs/interpretacion-logistica.html) | [regresion_logistica3.ipynb](notebooks/regresion_logistica/regresion_logistica3.ipynb) |
| — | Ejercicios Prácticos | [ejercicios.html](docs/ejercicios.html) | [ejercicios_practicos.ipynb](notebooks/ejercicios/ejercicios_practicos.ipynb) |

### Gen AI

| # | Módulo | Página | Código |
|---|--------|--------|--------|
| G1 | LLMs, Entorno y Prompts | [genai-fundamentos.html](docs/genai-fundamentos.html) | [gen_ai/](notebooks/gen_ai/) |
| G2 | Batching, Async y Contexto | [genai-contexto.html](docs/genai-contexto.html) | [gen_ai/](notebooks/gen_ai/) |
| G3 | Agentes, Tools y Claude Code | [genai-agentes.html](docs/genai-agentes.html) | [gen_ai/](notebooks/gen_ai/) |
| G4 | Tool Calling con Gemini | [genai-tool-calling.html](docs/genai-tool-calling.html) | [gen_ai/](notebooks/gen_ai/) |
| G5 | Agentic Design Patterns: Reflection | [genai-reflection.html](docs/genai-reflection.html) | [gen_ai/](notebooks/gen_ai/) |

## Instalación

```bash
git clone https://github.com/jmlopezfabian/Clasespavos2026.git
cd Clasespavos2026

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Uso

### Notebooks

```bash
jupyter notebook
```

Abre el notebook del módulo que quieras desde la carpeta `notebooks/`.

### Dashboard Streamlit

```bash
streamlit run app.py
```

## Dependencias

- Python 3.9+
- pandas, numpy, matplotlib, seaborn
- statsmodels, scikit-learn, scipy
- streamlit
- jupyter
- google-genai, python-dotenv (módulos Gen AI; G5 usa además pandas y matplotlib; requieren `API_KEY_GOOGLE` en un `.env`, ver `notebooks/gen_ai/.env.example`)
