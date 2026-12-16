
import numpy as np


def loss_t(y_pred_t, y_t):
    eps = 1e-12
    return -np.sum(y_t * np.log(y_pred_t + eps))


def sequence_loss(y_pred_list, Y):
    total_loss = 0

    for y_pred, y in zip(y_pred_list, Y):
        total_loss += loss_t(y_pred, y)

    return total_loss / len(Y)
