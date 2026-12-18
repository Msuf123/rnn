
import numpy as np

from utils.forward_feed import initialise, rnn_forward
from utils.loss import sequence_loss
from utils.back_propogation_activation import rnn_backward


# -------------------------------
# 1. Load your training text
# -------------------------------

# with open("clean_book.txt", "r", encoding="utf-8") as file:
#     text = file.read()

# chars = sorted(set(text))

# vocab_size = len(chars)

# char_to_idx = {ch: i for i, ch in enumerate(chars)}
# idx_to_char = {i: ch for i, ch in enumerate(chars)}

# data = np.array([char_to_idx[ch] for ch in text])
with open("clean_book.txt", "r", encoding="utf-8") as file:
    text = file.read(99_999_00)
chars = sorted(set(text))

vocab_size = len(chars)

char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}
data = np.array([char_to_idx[ch] for ch in text])
# -------------------------------
# 2. Model configuration
# -------------------------------

n = vocab_size
m = 128
k = vocab_size

W_xh, W_hh, W_hy, b_h, b_y = initialise(n, m, k)

learning_rate = 0.05
sequence_length = 50
epochs = 25

# -------------------------------
# 3. One-hot encoding
# -------------------------------

def one_hot(index):
    vector = np.zeros((vocab_size, 1))
    vector[index] = 1
    return vector


# -------------------------------
# 4. Training
# -------------------------------

for epoch in range(epochs):

    total_loss = 0
    steps = 0

    # Start with a fresh hidden state
    h_prev = np.zeros((m, 1))

    for pos in range(0, len(data) - sequence_length, sequence_length):

        inputs = data[pos:pos + sequence_length]
        targets = data[pos + 1:pos + sequence_length + 1]

        X = [one_hot(i) for i in inputs]
        Y = [one_hot(i) for i in targets]

        # Forward propagation
        x_list, a_list, h_list, y_pred_list = rnn_forward(
            X, h_prev,
            W_xh, W_hh, W_hy,
            b_h, b_y
        )

        # Calculate loss
        loss = sequence_loss(y_pred_list, Y)
        total_loss += loss
        steps += 1

        # Backpropagation through time
        gradients = rnn_backward(
            x_list, a_list, h_list, y_pred_list,
            Y, W_xh, W_hy, W_hh, b_h, b_y
        )

        dW_xh, dW_hh, dW_hy, db_h, db_y = gradients

        # Gradient clipping
        for grad in gradients:
            np.clip(grad, -5, 5, out=grad)

        # Gradient descent
        W_xh -= learning_rate * dW_xh
        W_hh -= learning_rate * dW_hh
        W_hy -= learning_rate * dW_hy

        b_h -= learning_rate * db_h
        b_y -= learning_rate * db_y

        # Carry hidden state forward, without carrying its gradient
        h_prev = h_list[-1].copy()

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {total_loss / max(steps, 1):.4f}"
    )


# -------------------------------
# 5. Save trained parameters
# -------------------------------

np.savez(
    "rnn_model.npz",
    W_xh=W_xh,
    W_hh=W_hh,
    W_hy=W_hy,
    b_h=b_h,
    b_y=b_y,
    chars=np.array(chars)
)

print("Training complete. Model saved!")
