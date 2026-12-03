import asyncio
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
MODEL = os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite")
REGLAS = "Responde solo POSITIVA, NEGATIVA o NEUTRA."


async def clasificar(client, semaforo, opinion):
    async with semaforo:
        r = await client.aio.models.generate_content(   # .aio = asíncrono
            model=MODEL,
            contents=f"{REGLAS}\n<opinion>{opinion}</opinion>",
        )
        return r.text.strip()


async def main():
    client = genai.Client(api_key=os.getenv("API_KEY_GOOGLE"))
    opiniones = ["Excelente lavadora.", "Llegó rota.", "Cumple, nada más."]
    semaforo = asyncio.Semaphore(5)                        # ajústalo a TU límite
    # gather regresa los resultados en el mismo orden que las opiniones
    resultados = await asyncio.gather(
        *(clasificar(client, semaforo, o) for o in opiniones)
    )
    for opinion, resultado in zip(opiniones, resultados):
        print(resultado, "|", opinion)


asyncio.run(main())
