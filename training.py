import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# KROK 1 - Wczytanie danych
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("Rozmiar danych:", x_train.shape, y_train.shape)

# KROK 2 — Przygotowanie danych

x_train = x_train / 255.0
x_test = x_test / 255.0

# Wizualizacja przykładowych obrazków
plt.figure(figsize=(6,2))
for i in range(6):
    plt.subplot(1,6,i+1)
    plt.imshow(x_train[i], cmap='gray')
    plt.title(y_train[i])
    plt.axis('off')
plt.show()


# KROK 3 — Budowa modelu

model = keras.Sequential([
    layers.Flatten(input_shape=(28, 28)),   # 28x28 → 784
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')  # prawdopodobieństwa klas
])

model.summary()

# KROK 4 — Kompilacja modelu

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',  # dla etykiet liczbowych
    metrics=['accuracy']
)


# KROK 5 — Trenowanie modelu

history = model.fit(
    x_train, y_train,
    epochs=5,
    validation_data=(x_test, y_test)
)



# KROK 6 — Ocena i wizualizacja

test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"\nDokładność na zbiorze testowym: {test_acc*100:.2f}%")

# Wykresy strat i dokładności
plt.figure(figsize=(12,4))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='val')
plt.title('Dokładność')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.title('Strata')
plt.legend()

plt.show()



model.save("mnist_model.h5")