import numpy as np
from .Layers import Input, Dense, Softmax

class NeuralNetwork:
    def __init__(self, 
                 optimizer=None,
                 loss=None,
                 metrics=None):
        self._optimizer = optimizer
        self._loss = loss
        self._metrics = metrics

    def compile(self, optimizer=None, loss=None, metrics=None):
            self._optimizer = optimizer
            self._loss = loss
            self._metrics = metrics



class SequentialModel(NeuralNetwork):
    def __init__(self, layers=None):
        super(SequentialModel, self).__init__(optimizer=None, loss=None, metrics=None)
        self._layers = layers
        

    def fit(self, train=None, val=None, batch=None, epoch=None):
        for e in range(epoch):
            for i, t in enumerate(train):
                print(e, i)
                self.forward_propagation(t)
                self.backward_propagation()
            


    def forward_propagation(self, train):
        data = train
        prev_layer=None
        for i, layer in enumerate(self._layers):
            
            layer_type = type(layer)

            if layer_type is Input:
                data = layer.run(data).flatten()
            elif  layer_type is Softmax:
                data = layer.run(data)
                print(data[np.argmax(data)])
            else:
                if layer.weights is None:
                    layer.set_weights(prev_layer.get_layer_size())
                layer_weights = layer.weights
                layer_biases = layer.biases
                data = np.reshape(data, np.prod(data.shape))
                data = np.dot(data, layer_weights) + layer_biases
            
            prev_layer = layer
            

    def backward_propagation(self):
        pass


    def display(self):
        for layer in self.layers:
            layer.display()
    
    