# Import libraries
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.datasets import mnist

import matplotlib.pyplot as plt
import numpy as np

# Load MNIST dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Visualize 6 sample images
indices = np.random.choice(len(X_train), 6, replace=False)
selected_images = [X_train[i] for i in indices]

fig, axes = plt.subplots(1, 6, figsize=(12, 5))

for ax, img in zip(axes, selected_images):
    ax.imshow(img, cmap='gray')
    ax.axis('off')

plt.tight_layout()
plt.show()

# Data preprocessing
X_train = X_train.reshape(*X_train.shape, 1)
X_test = X_test.reshape(*X_test.shape, 1)

# Normalize pixel values
X_train = X_train / 255.0
X_test = X_test / 255.0

# Define input shape and number of classes
input_shape = X_train.shape[1:]
num_classes = len(np.unique(y_train))

# Build CNN model
model = Sequential()

model.add(Input(shape=input_shape))

model.add(Conv2D(
    filters=32,
    kernel_size=(5, 5),
    strides=(1, 1),
    padding='valid',
    activation='relu'
))

model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

model.add(Flatten())

model.add(Dense(100, activation='relu'))
model.add(Dropout(0.25))

model.add(Dense(100, activation='relu'))
model.add(Dense(num_classes, activation='softmax'))

# Display model architecture
model.summary()

# Compile model
model.compile(
    optimizer='Adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=3,
    batch_size=64,
    verbose=1,
    validation_split=0.2
)