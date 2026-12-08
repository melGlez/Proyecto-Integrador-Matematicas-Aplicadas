import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ==========================================
# 1. DATOS DEL PROBLEMA
# ==========================================

tau = 0.001
duracion = 0.002
umbral = 0.5

# Instantes de lectura en segundos
lectura1 = 0.0015
lectura2 = 0.0005

# ==========================================
# 2. ECUACION DIFERENCIAL
# ==========================================

# Mientras el pulso esta activo, x(t) = 1
def filtro_activo(t, y):
    return (1 - y) / tau

# Cuando el pulso termina, x(t) = 0
def filtro_inactivo(t, y):
    return -y / tau

# ==========================================
# 3. SIMULACION DEL FILTRO
# ==========================================

# Condicion inicial: y(0) = 0
sol1 = solve_ivp(
    filtro_activo,
    [0, duracion],
    [0],
    dense_output=True,
    rtol=1e-10,
    atol=1e-12
)

# Voltaje al terminar el pulso
voltaje_final = sol1.y[0, -1]

# Simulacion despues de terminar el pulso
sol2 = solve_ivp(
    filtro_inactivo,
    [duracion, 0.006],
    [voltaje_final],
    dense_output=True,
    rtol=1e-10,
    atol=1e-12
)

# ==========================================
# 4. FUNCION DE SALIDA SIMULADA
# ==========================================

def salida_simulada(t):
    if t <= duracion:
        return float(sol1.sol(t)[0])
    else:
        return float(sol2.sol(t)[0])

# ==========================================
# 5. FUNCION DE SALIDA CALCULADA
# ==========================================

def salida_calculada(t):
    if t < 0:
        return 0
    elif t < duracion:
        return 1 - np.exp(-1000 * t)
    else:
        return ((1 - np.exp(-2))
                * np.exp(-1000 * (t - duracion)))

# ==========================================
# 6. CALCULO DE LAS DOS LECTURAS
# ==========================================

print("RESULTADOS DEL RECEPTOR DIGITAL")

for t in [lectura1, lectura2]:

    calculado = salida_calculada(t)
    simulado = salida_simulada(t)

    diferencia = abs(calculado - simulado)

    # Regla de decision del receptor
    if simulado >= umbral:
        bit = 1
    else:
        bit = 0

    print("\nInstante de lectura:", t * 1000, "ms")
    print("Voltaje calculado:", calculado, "V")
    print("Voltaje simulado:", simulado, "V")
    print("Diferencia absoluta:", diferencia, "V")
    print("Bit registrado:", bit)

# ==========================================
# 7. GENERACION DE LOS DATOS
# PARA LAS GRAFICAS
# ==========================================

tiempo = np.linspace(0, 0.006, 1000)

# Senal de entrada: pulso de 1 V
entrada = np.where(
    tiempo < duracion, 1, 0
)

# Salida calculada y simulada
teorica = np.array([
    salida_calculada(t) for t in tiempo
])

simulada = np.array([
    salida_simulada(t) for t in tiempo
])

# Respuesta al impulso
impulso = 1000 * np.exp(-1000 * tiempo)

# Respuesta al escalon
escalon = 1 - np.exp(-1000 * tiempo)

# ==========================================
# 8. GRAFICA DE LA ENTRADA
# ==========================================

plt.figure()
plt.plot(tiempo * 1000, entrada)
plt.title("Senal de entrada")
plt.xlabel("Tiempo (ms)")
plt.ylabel("Voltaje (V)")
plt.grid()
plt.show()

# ==========================================
# 9. GRAFICA DE LA SALIDA SIMULADA
# ==========================================

plt.figure()
plt.plot(tiempo * 1000, simulada)
plt.title("Salida simulada del filtro")
plt.xlabel("Tiempo (ms)")
plt.ylabel("Voltaje (V)")
plt.grid()
plt.show()

# ==========================================
# 10. GRAFICA DE LA RESPUESTA
# AL IMPULSO
# ==========================================

plt.figure()
plt.plot(tiempo * 1000, impulso)
plt.title("Respuesta al impulso")
plt.xlabel("Tiempo (ms)")
plt.ylabel("Amplitud (1/s)")
plt.grid()
plt.show()

# ==========================================
# 11. GRAFICA DE LA RESPUESTA
# AL ESCALON
# ==========================================

plt.figure()
plt.plot(tiempo * 1000, escalon)
plt.title("Respuesta al escalon")
plt.xlabel("Tiempo (ms)")
plt.ylabel("Voltaje (V)")
plt.grid()
plt.show()

# ==========================================
# 12. GRAFICA COMPARATIVA
# ==========================================

plt.figure()

plt.plot(
    tiempo * 1000,
    entrada,
    label="Entrada"
)

plt.plot(
    tiempo * 1000,
    teorica,
    label="Salida calculada"
)

plt.plot(
    tiempo * 1000,
    simulada,
    "--",
    label="Salida simulada"
)

# Umbral de decision
plt.axhline(
    umbral,
    label="Umbral de 0.5 V"
)

# Instantes de lectura
plt.axvline(
    0.5,
    label="Lectura de 0.5 ms"
)

plt.axvline(
    1.5,
    label="Lectura de 1.5 ms"
)

plt.title("Comparacion de las senales")
plt.xlabel("Tiempo (ms)")
plt.ylabel("Voltaje (V)")
plt.legend()
plt.grid()
plt.show()
