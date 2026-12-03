import asyncio
import time

PETICIONES = 40
LATENCIA = 0.05          # segundos que "tarda" el proveedor en contestar
EN_PARALELO = 10         # cuántas dejamos en vuelo a la vez


def sincrono():
    for _ in range(PETICIONES):
        time.sleep(LATENCIA)                 # no hacemos nada más que esperar


async def peticion(semaforo):
    async with semaforo:                     # máximo EN_PARALELO a la vez
        await asyncio.sleep(LATENCIA)        # mientras espera, avanzan otras


async def asincrono():
    semaforo = asyncio.Semaphore(EN_PARALELO)
    await asyncio.gather(*(peticion(semaforo) for _ in range(PETICIONES)))


inicio = time.perf_counter()
sincrono()
print(f"síncrono:  {time.perf_counter() - inicio:.1f} s")

inicio = time.perf_counter()
asyncio.run(asincrono())
print(f"asíncrono: {time.perf_counter() - inicio:.1f} s")
