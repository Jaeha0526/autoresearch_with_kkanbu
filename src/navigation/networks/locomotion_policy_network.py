from flax import linen as nn

class LocomotionPolicyNetwork(nn.Module):
    layer_sizes: list
    dense_layers: list

    @nn.compact
    def __call__(self, x):
        for i, size in enumerate(self.layer_sizes):
            x = nn.Dense(size, name=self.dense_layers[i])(x)
            if i < len(self.layer_sizes) - 1:
                x = nn.swish(x)
        return x