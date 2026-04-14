import numpy as np
from .activation import Softmax

class ScaledDotProductAttention:
    """
    Scaled Dot Product Attention
    """ 
    def __init__(self):
        '''
        Initialize the ScaledDotProductAttention class.
        '''
        self.eps = 1e10 # DO NOT MODIFY
        self.softmax = Softmax(dim=-1)
        
    
    def forward(self, Q, K, V, mask=None):
        """
        :param Q: Query matrix of shape (N, ..., H, L, E) where L is target sequence length
        :param K: Key matrix of shape (N, ..., H, S, E) where S is source sequence length
        :param V: Value matrix of shape (N, ..., H, S, Ev) where Ev is value dimension
        :param mask: Boolean mask matrix of shape (N, ..., H, L, S) or broadcastable shape where 1/True indicates a position to ignore
        :return: Output matrix of shape (N, ..., H, L, Ev)
        """
        self.Q = Q
        self.K = K
        self.V = V
        self.mask = mask
        self.scale = np.sqrt(Q.shape[-1])
        scaled_dot_product = np.matmul(Q, np.swapaxes(K, -2, -1)) / self.scale
        if mask is not None:
            scaled_dot_product = np.where(mask, -self.eps, scaled_dot_product)
        self.attention_scores = self.softmax.forward(scaled_dot_product)
        return np.matmul(self.attention_scores, V)
    
    def backward(self, d_output):
        """
        :param d_output: Gradient of loss wrt output of shape (N, ..., H, L, Ev)
        :return: Gradient of loss wrt input Q, K, V
        """
        d_V = np.matmul(np.swapaxes(self.attention_scores, -2, -1), d_output)
        d_attention_scores = np.matmul(d_output, np.swapaxes(self.V, -2, -1))
        d_scaled_dot_product = self.softmax.backward(d_attention_scores)
        d_scaled_dot_product = d_scaled_dot_product / self.scale
        d_Q = np.matmul(d_scaled_dot_product, self.K)
        d_K = np.matmul(np.swapaxes(d_scaled_dot_product, -2, -1), self.Q)
        return d_Q, d_K, d_V
