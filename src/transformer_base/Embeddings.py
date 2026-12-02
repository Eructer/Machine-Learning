import numpy
import time
import re
import math
import json

from net_base import Layer, Network

class Embeddings:
    def __init__(self):
        pass

    def to_one_hot(word, word_to_index, vocab_size):
        vector = numpy.zeros(vocab_size)

        vector[word_to_index[word]] = 1

        return vector

    def generate_skipgram_pairs(tokens: list, window_size: int = 2):
    
        pairs = []

        for i, center in enumerate(tokens):
        
            for j in range(i - window_size, i + window_size + 1):
            
                if j != i and 0 <= j < len(tokens):
                
                    pairs.append((center, tokens[j]))
    
        return pairs

    def fit(
        data_path: str,
        save_model: bool = False,
        save_dst: str = "src/word2vec/model",
        save_name: str = "w2v",
        sample_limit: int = 2000,
        window_size: int = 2,
        embedding_dim: int = 4,
        epochs: int = 20,
        ):
        reading_time = time.time()

        count = 0

        final = ""

        with open(data_path, "r", encoding="utf-8") as file:
        
            for line in file:
            
                if count >= sample_limit:
            
                    break
            
                final += line
            
                count += 1
            
                print(f"Lines read {count}", end="\r")

        # Process input sentence
        training_sentence = final.lower()

        training_sentence = re.sub(r"[^\w\s]", "", training_sentence)

        tokens = training_sentence.split()

        vocab = list(set(tokens))

        print(f"Processed Text : Processing time {time.time() - reading_time}")

        print(f"Estimate loss {math.log(len(vocab))}")

        # Setup input for array

        word_to_index = {word: i for i, word in enumerate(vocab)}

        index_to_word = {i: word for word, i in word_to_index.items()}

        vocab_size = len(vocab)

        # Generate pairs

        pairs = self.generate_skipgram_pairs(tokens)

        # Make final array inputs for network

        X = []
        Y = []

        for center_word, context_word in pairs:
            X.append(self.to_one_hot(center_word, word_to_index, vocab_size))
            Y.append(self.to_one_hot(context_word, word_to_index, vocab_size))

        X = numpy.array(X)
        Y = numpy.array(Y)

        # Setup network

        net = Network()

        net.add_layer(Layer(vocab_size, embedding_dim, activation="none"))
        net.add_layer(Layer(embedding_dim, vocab_size, activation="softmax"))

        # Train

        start_time = time.time()

        losses = net.train(
            X,
            Y,
            epochs=epochs,
            learning_rate=0.01,
            print_loss_every=int(epochs / 8),
        )

        print(f"Final Loss : {losses[len(losses) - 1]}")

        print(f"Train Time : {(time.time() - start_time)/60}")  # Minutes

        # Save model

        if save_model:

            status = net.save_model(
                file_name=file_name,
                destination=destination,
            )
            word_to_index_save_path = f"{destination}/{file_name}_word-to-index.json"
            with open(word_to_index_save_path, "w") as file:
                json.dump(word_to_index, file, indent=4)

            index_to_word_save_path = f"{destination}/{file_name}_index-to-word.json"
            with open(index_to_word_save_path, "w") as file:
                json.dump(index_to_word, file, indent=4)

            if status:
                print(f"Model saved")
            else:
                print(f"Error saving model")
