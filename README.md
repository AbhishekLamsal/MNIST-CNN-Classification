# MNIST Handwritten Digit Classification using CNN

## Project Description

This project implements a **Convolutional Neural Network (CNN)** using TensorFlow and Keras to classify handwritten digits from the MNIST dataset.

The MNIST dataset contains 70,000 grayscale images of handwritten digits (0–9), divided into training and testing datasets.

The CNN model learns patterns and features from handwritten images to predict the correct digit.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib

## Project Structure

```text
MNIST-CNN-Classification/
│
├── mnist_cnn.py
├── README.md
└── .gitignore
```

## Project Workflow

1. Load the MNIST dataset.
2. Visualize sample handwritten digit images.
3. Preprocess the images by reshaping and normalizing pixel values.
4. Build a CNN model using convolutional and pooling layers.
5. Compile the model using Adam optimizer and sparse categorical crossentropy loss.
6. Train the model using training data.
7. Validate the model during training.

## CNN Architecture

- Input Layer
- Convolutional Layer (32 filters, 5 × 5 kernel)
- Max Pooling Layer (2 × 2)
- Flatten Layer
- Dense Layer (100 neurons)
- Dropout Layer (25%)
- Dense Layer (100 neurons)
- Output Layer (10 classes with Softmax activation)

## How to Run

Install the required libraries:

```bash
pip install tensorflow numpy matplotlib
```

Run the Python file:

```bash
python mnist_cnn.py
```

## Objective

The objective is to understand how Convolutional Neural Networks work and apply deep learning techniques to handwritten digit classification.

## Dataset

MNIST Handwritten Digit Dataset – available through `tensorflow.keras.datasets`.