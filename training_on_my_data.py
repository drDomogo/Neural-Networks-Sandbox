import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image_dataset_from_directory
import matplotlib.pyplot as plt

# ------------------------------
# 1. Parametry i ścieżki
# ------------------------------
train_dir = "my_dataset/train"
test_dir = "my_dataset/test"
batch_size = 32
img_height = 28
img_width = 28
num_classes = 10

# ------------------------------
# 2. Wczytanie danych
# ------------------------------
train_ds = image_dataset_from_directory(
    train_dir,
    image_size=(img_height, img_width),
    color_mode="grayscale",
    batch_size=batch_size,
    label_mode="int",
    shuffle=True
)

test_ds = image_dataset_from_directory(
    test_dir,
    image_size=(img_height, img_width),
    color_mode="grayscale",
    batch_size=batch_size,
    label_mode="int"
)

# ------------------------------
# 3. Normalizacja (0-1)
# ------------------------------
normalization_layer = layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

# ------------------------------
# 4. Podgląd kilku obrazów
# ------------------------------
plt.figure(figsize=(10, 10))
for images, labels in train_ds.take(1):  # pierwszy batch
    for i in range(9):
        ax = plt.subplot(3, 3, i+1)
        plt.imshow(tf.squeeze(images[i]), cmap='gray')
        plt.title(f"Label: {labels[i].numpy()}")
        plt.axis('off')
plt.show()

# ------------------------------
# 5. Definicja modelu
# ------------------------------
model = models.Sequential([
    layers.Input(shape=(img_height, img_width, 1)),  # grayscale
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(num_classes, activation='softmax')
])

# ------------------------------
# 6. Kompilacja modelu
# ------------------------------
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# ------------------------------
# 7. Trenowanie modelu
# ------------------------------
history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=10
)

# ------------------------------
# 8. Ocena modelu
# ------------------------------
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test accuracy: {test_acc:.4f}")


model.save("mnist_model.h5")