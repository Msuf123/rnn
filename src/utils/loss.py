import numpy as np
def loss_t(y_pred_t,y_t):
    return np.sum((y_pred_t-y_t)**2)/2
