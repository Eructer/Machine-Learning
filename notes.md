# Q1.1

The general structure is as follows


```
                            Output
                              |
      Encoder -----------> Decoder
        |                     |
Positional Encoding   Positional Encoding
        |                     |
Input embeddings      Output embeddings
        |
      Input
```

## Input embeddings

This is your vocab or your vector representation of what your input is.

## Positional Encoding

Positional encoding is a way to add information about the position of each token in your input. More specifically the token sequence of the input embedding.

This position helps the transformer understand the order of tokens to help capture the structure of your input

## Encoder

An encoder is made up of multiple components. Encodes the input.

- Self attention
- Residual Connections and Normalization
- Feed forward network
- More residual connections and normalization

### multi-head attention

Attention helps the model keep the context and structure of the input together.

There are multiple ways of performing attention but the best is Multi-Head attention.

For multi-head attention, its done as follows:
- Calculate dot-product attention
  - scaled dot-product attention is calculating as follows
    - $Q = W^Q*X$ ; where $W^Q$ is the query weight matrix
    - $K = W^K*X$ ; where $W^K$ is the key weight matrix
    - $V = W^V*X$ ; where $W^V$ is the value weight matrix
    - $E = QK^T$ ; where $E$ is the attention scores between query and keys ; $K^T$ is the keys matrix transposed
    - $A = softmax(E)$ ; Take the softmax to normalize attention scores
    - $Output = AV$
- Repeat for the number of desired heads
- Combining results at the end

### Residual connections

This reminds or adds original context into the next calculation.

After calculating self attention add residual connections
  - Add input embeddings to attention output
  - To normalize you calculate the following for each layer
    - $x = \frac{x - \mu}{\sigma + \epsilon}$
    - $\mu$ = Mean
    - $\sigma$ = Standard Deviation
    - $\epsilon$ = Some constant value

### Feed forward

- Feed forward
  - Create a feed forward ann and pass the previous output into it

### Second residual connections

After the feed forward apply the same residual connections and normalization but with the input that goes into the feed forward

## Decoder

### Masked Multi-head attention

Masked Multi-head attention is the same as regular Multi-head attention but you apply a mask before you normalize the attention scores.

Generally the mask is $-\infty$ above the diagonal, the future values.

### Residual connections

Same as encoder but with values from the input of the Masked Multi-head attention.

### Multi-head-cross attention

This is where the output of the Encoder comes into the Decoder.

Its very similar the regular Multi-head attention but getting K and V from the encoder. And Q from the decoder.


Keys and values

- $h_1,...,h_t$ are output vectors from the encoder
- $K_i = K*h_i$
- $V_i = V*h_i$

Queries

- $z_1,...,z_t$ are output vectors from the decoder
- $q_i = Q*z_i$

### Residual connections

Same as encoder but with values from the input to the Multi-head-cross attention step.

### Feed forward

A feed forward ann similar to encoder step

### Residual connections

Values from the input to the feed forward

### Linear layer

A linear layer to project the embeddings into a much longer vector the size of the vocab. For the final softmax

### Softmax

Apply softmax to the previous linear layer to get probabilities

---

For the encoder and decoder, you can have multiple layers of each.

Layering the encoder, you take the previous layers output and pass it as the input for the next.

Layering the decoder, same idea as encoder but each layer gets its own mask multi-head self attention, cross-attention, and feed forward.

Each layer gets its own Q, K, V matrices.


# Q1.2

## In context learning

In context learning allows a LLM model to learn from examples provided directly from a given prompt. No updating parameters required.

We need it because of a few things
- No need to update parameters
- Just by editing your prompt you can change the task, style, and output
- Don't need multiple models for multiple things, you can just edit prompts to adjust to your task

## RLHF

RLHF or reinforcement learning with human feedback, is when a LLM model is being trained through reinforcement learning but a human is in the loop making sure the output is what people want.

This is needed because not only is the LLM prediction important but the way that it outputs or words its text is important. And the only real way to do that is by having someone asses the output and provide feedback.