
import numpy as np

from utils.forward_feed import rnn_forward


# -------------------------------
# 1. Load trained model
# -------------------------------

model = np.load("rnn_model.npz", allow_pickle=True)

W_xh = model["W_xh"]
W_hh = model["W_hh"]
W_hy = model["W_hy"]
b_h = model["b_h"]
b_y = model["b_y"]

chars = model["chars"].tolist()

vocab_size = len(chars)
m = W_hh.shape[0]

char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}


# -------------------------------
# 2. One-hot encoding
# -------------------------------

def one_hot(index):
    vector = np.zeros((vocab_size, 1))
    vector[index] = 1
    return vector


# -------------------------------
# 3. Generate text
# -------------------------------
def generate_text(start_text, length=500, temperature=0.7):
    h_prev = np.zeros((m, 1))
    generated = start_text

    for ch in start_text[:-1]:
        if ch not in char_to_idx:
            continue
        x = one_hot(char_to_idx[ch])
        _, _, h_list, _ = rnn_forward([x], h_prev, W_xh, W_hh, W_hy, b_h, b_y)
        h_prev = h_list[-1]

    current_char = start_text[-1]

    for _ in range(length):
        x = one_hot(char_to_idx[current_char])
        _, _, h_list, y_pred_list = rnn_forward([x], h_prev, W_xh, W_hh, W_hy, b_h, b_y)
        h_prev = h_list[-1]

        p = np.log(y_pred_list[-1].flatten() + 1e-12) / temperature
        p = np.exp(p - p.max())
        p /= p.sum()

        next_idx = np.random.choice(vocab_size, p=p)
        current_char = idx_to_char[next_idx]
        generated += current_char

    return generated

# -------------------------------
# 4. Generate output
# -------------------------------
start = input("Enter your starting text: ")

output = generate_text(start, length=1000)

print("\nGenerated text:\n")
print(output)
