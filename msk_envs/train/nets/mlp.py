from torch import nn


def hidden_layers(input_dim, widths, use_layer_norm=True, norm_after_activation=False, device=None):
    layers = []
    for width in widths:
        layers.append(nn.Linear(input_dim, width, device=device))
        norm = nn.LayerNorm(width, device=device) if use_layer_norm else nn.Identity()
        layers.extend((nn.SiLU(), norm) if norm_after_activation else (norm, nn.SiLU()))
        input_dim = width
    return layers
