import numpy
import json
import re

from ..net_base import Layer

class PosEnc:
    def __init__(self, embedding_dim, model_path, word_index_path, index_to_word_path):
        self.embedding_matrix, self.word_to_index, self.index_to_word = self.__load_word2vec_data(model_path, word_index_path, index_to_word_path)
        self.embedding_dim = embedding_dim


    def __load_word2vec_data(self, model_path: str, word_index_path: str, index_to_word_path: str):
        target_layer = 0

        full_model = None

        word_to_index = None

        index_to_word = None

        with open(model_path, "r") as file:
            full_model = json.load(file)

        model_layer = full_model["model"][target_layer]

        key = list(model_layer.keys())[0]

        layer_info = model_layer[key]

        layer = Layer(layer_info["inputs"], layer_info["outputs"])

        layer.weights = numpy.array(layer_info["weights"])

        layer.bias = numpy.array(layer_info["bias"])

        final_layer = layer

        with open(word_index_path, "r") as file:
            word_to_index = json.load(file)
            
        with open(index_to_word_path, "r") as file:
            index_to_word = json.load(file)
            
            index_to_word = {int(key): value for key, value in index_to_word.items()}
            

        return final_layer.weights, word_to_index, index_to_word

    # Position embedding
    # This process can be calculated in parallel 

    def get_position_encoding(self, sequence_len: int, n: int = 10_000):
        P = numpy.zeros((sequence_len, self.embedding_dim))

        for i in range(sequence_len):
            for j in numpy.arange(int(self.embedding_dim / 2)):
                denominator = numpy.power(n, 2 * j / self.embedding_dim)

                P[i, 2 * j] = numpy.sin(i / denominator)
                P[i, 2 * j + 1] = numpy.cos(i / denominator)

        return P