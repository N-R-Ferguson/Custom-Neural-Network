import numpy as np

class Input:
    def __init__(self, input_shape=None, dtype=None, layer_name=None):
        self._shape = input_shape # shape of input
        self.layer_name = layer_name # name of layer
        self._dtype = dtype # type accepted by layer


    def display(self):
        print(
            f'Layer Name: {self._layer_name}\n' +
            f'Neurons: {self._shape}\n' 
        )


    def get_layer_size(self):
        return np.prod(self._shape)


    def run(self, input):
        # forces all inputs to accepted shape

        output = np.resize(input, self._shape)
        return output



class  Layer:
    def __init__(self, n_neurons=1, layer_name=""):
        self.layer_name = layer_name # name of the layer
        self._n_neurons = n_neurons # number of nurones    


    def get_layer_size(self):
        return self._n_neurons



class Dense(Layer):
    def __init__(self, n_neurons, layer_name="Dense"):
        super(Dense, self).__init__(n_neurons=n_neurons, 
                                    layer_name=layer_name)
        self.weights = None # create radnom initial weights
        self.biases = np.random.rand(self._n_neurons) - 0.5 # create random initial biases
        self._parameters = None
    

    def set_weights(self, inputs):
        self.weights = np.random.rand(np.prod(inputs))
    
#     def display(self):
#         print(
#             f'Layer Name: {self._layer_name}\n' +
#             f'Parameters: {self._parameters}\n' 
#         )




class Softmax(Layer):
    def __init__(self, n_neurons, layer_name="softmax"):
        super(Softmax, self).__init__(n_neurons=n_neurons, 
                                      layer_name=layer_name)
        self.results = np.array(self._n_neurons)


    def softmax(self, inputs):
        input_total = np.sum(inputs)


        results = [input/input_total for input in inputs]

        return results

    def run(self, inputs):
        return self.softmax(inputs)
#         results
        

#     def display(self):
#         print(
#             f'Layer Name: {self._layer_name}\n'+
#             f'Number of Neurons: {self._n_neurons}'
#         )