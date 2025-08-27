from NeuralNetwork.NeuralNetwork import SequentialModel
from NeuralNetwork.Layers import Input, Dense, Softmax
import numpy as np


model = SequentialModel([
    Input(input_shape=(28,28,1)),
    Dense(n_neurons=128, layer_name="Dense 1"),
    Dense(n_neurons=128, layer_name="Dense 2"),
    Softmax(n_neurons=5)
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# model.display()

train = np.zeros((28,28,1), dtype=np.int32)
print(train.shape)
model.fit(train=train.copy())

