import torch.nn as nn

class BaseVAE(nn.Module):
    def __init__(self):
        super(BaseVAE, self).__init__()