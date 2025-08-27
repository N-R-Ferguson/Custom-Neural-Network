from NeuralNetwork.NeuralNetwork import SequentialModel
from NeuralNetwork.Layers import Input, Dense, Softmax
import numpy as np


model = SequentialModel([
    Input(input_shape=(28,28,1), layer_name="Input Layer"),
    Dense(n_neurons=4, layer_name="Dense 1"),
    Dense(n_neurons=5, layer_name="Dense 2"),
    Softmax(n_neurons=5)
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# model.display()
one = np.random.rand(np.prod((256,256,1)))
two = data = np.random.rand(np.prod((256,256,1)))
data = np.vstack((one,two))
# X_train = np.reshape(data, (28,28,1))
y_train = [1]

model.fit(train=data.copy(), epoch=100)

