
from tensorflow import keras
import numpy as np

import matplotlib.pyplot as plt

# KROK 1 - Wczytanie danych
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("Rozmiar danych:", x_train.shape, y_train.shape)

print(x_train)





# Liczba obrazków do wyświetlenia
num_images = 25
plt.figure(figsize=(10, 10))

# Wybieramy losowe indeksy obrazów
indices = np.random.choice(x_train.shape[0], num_images, replace=False)

for i, idx in enumerate(indices):
    plt.subplot(5, 5, i + 1)
    plt.imshow(x_train[idx], cmap='gray')
    plt.title(f"Label: {y_train[idx]}")
    plt.axis('off')

plt.tight_layout()
plt.show()