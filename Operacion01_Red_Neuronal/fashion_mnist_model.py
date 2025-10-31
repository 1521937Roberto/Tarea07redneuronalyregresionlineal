# OPERACIÓN 01: Crea y entrena una red neuronal con Python y TensorFlow
# Paso 2: Cargar y Explorar Fashion MNIST

from tensorflow.keras.datasets import fashion_mnist
import matplotlib.pyplot as plt
import numpy as np

print("Cargando Fashion MNIST...")
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

labels = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
          "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# Mostrar 20 imágenes (como en el PDF)
plt.figure(figsize=(14, 8))
for i in range(20):
    plt.subplot(4, 5, i+1)
    plt.imshow(X_train[i], cmap="binary")
    plt.title(labels[y_train[i]], fontsize=9)
    plt.axis("off")
plt.suptitle("Colección de imágenes de ropa - Fashion MNIST", fontsize=14)
plt.tight_layout()
plt.savefig("exploracion_datos.png", dpi=200, bbox_inches='tight')
plt.show()

# Paso 3: Normalización
print("Normalizando datos...")
X_train = X_train / 255.0
X_test = X_test / 255.0

# Paso 4: Arquitectura
from tensorflow import keras
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

# Paso 5: Compilar
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Paso 6: Entrenar
print("Entrenando modelo (10 épocas)...")
history = model.fit(X_train, y_train, epochs=10,
                    validation_data=(X_test, y_test), verbose=1)

# Paso 7: Evaluar
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nPrecisión en el conjunto de prueba: {test_acc:.4f}")

# Guardar modelo
model.save("modelo_entrenado.h5")
print("Modelo guardado como 'modelo_entrenado.h5'")

# Gráficas de entrenamiento
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Validación')
plt.title('Precisión durante el entrenamiento')
plt.xlabel('Época')
plt.ylabel('Precisión')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Entrenamiento')
plt.plot(history.history['val_loss'], label='Validación')
plt.title('Pérdida durante el entrenamiento')
plt.xlabel('Época')
plt.ylabel('Pérdida')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("curvas_entrenamiento.png", dpi=200, bbox_inches='tight')
plt.show()