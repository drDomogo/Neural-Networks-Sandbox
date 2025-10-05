import numpy as np
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

# 0. Wczytanie modelu!
from tensorflow import keras
model = keras.models.load_model("mnist_model.h5")

# 1. Wczytanie obrazu w odcieniach szarości i zmiana rozmiaru na 28x28
img_path = "my_digit.png"
img = image.load_img(img_path, color_mode="grayscale", target_size=(28, 28))

# 2. Konwersja obrazu do tablicy NumPy
img_array = image.img_to_array(img)

# 3. Normalizacja wartości pikseli (0–1)
img_array = img_array / 255.0

# 4. Inwersja kolorów (jeśli masz czarną cyfrę na białym tle)
img_array = 1 - img_array

# 5. Dodanie wymiaru batcha (1, 28, 28, 1)
img_array = np.expand_dims(img_array, axis=0)

# 6. Wyświetlenie obrazu po przetworzeniu
plt.imshow(img_array[0, :, :, 0], cmap="gray")
plt.title("Twój obrazek po przetworzeniu")
plt.axis('off')
plt.show()


# 7. Predykcja

predictions = model.predict(img_array)
predicted_label = np.argmax(predictions[0])

print("Model rozpoznaje cyfrę:", predicted_label)