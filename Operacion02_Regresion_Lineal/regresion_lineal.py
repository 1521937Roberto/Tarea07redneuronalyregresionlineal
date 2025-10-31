# OPERACIÓN 02: Implementa y gráfica regresión lineal simple
# (Página 58-59 del PDF)

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Datos de ejemplo (ficticios) - Temperatura y Ventas
temperatura = np.array([15, 16, 18, 20, 21, 23, 25, 27, 30, 32])
ventas = np.array([500, 520, 560, 580, 600, 640, 680, 700, 760, 800])

# Dividir en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    temperatura.reshape(-1, 1), ventas, test_size=0.2, random_state=42)

# Crear y entrenar el modelo
model = LinearRegression()
model.fit(X_train, y_train)

# Predicciones
y_pred = model.predict(temperatura.reshape(-1, 1))

# Gráfica
plt.figure(figsize=(10, 6))
plt.scatter(temperatura, ventas, color="blue", label="Datos reales", s=80)
plt.plot(temperatura, y_pred, color="red", linewidth=2, label="Línea de regresión")
plt.xlabel("Temperatura (°C)")
plt.ylabel("Ventas")
plt.title("Regresión Lineal Simple: Temperatura vs Ventas")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("regresion_lineal_temperatura_ventas.png", dpi=200)
plt.show()

# Evaluación
r_sq = model.score(X_test, y_test)
print(f"Coeficiente de determinación (R²): {r_sq:.4f}")
print(f"Ecuación: Ventas ≈ {model.coef_[0]:.2f} × Temp + {model.intercept_:.2f}")