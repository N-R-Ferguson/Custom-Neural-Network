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
        

    def fit(self, train=None, val=None, batch=None):
        self.forward_propagation(train)
            


    def forward_propagation(self, data):
        for i, layer in enumerate(self._layers):
            if i==0 or i==len(self._layers)-1:
                data = layer.run(data)
            else:
                layer_weights = layer.get_weights()
                layer_biases = layer.get_biases()

                for pair in zip(layer_weights, layer_biases):
                    print(pair)

    def display(self):
        for layer in self.layers:
            layer.display()

    
    