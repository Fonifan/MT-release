import torch
import torch.nn as nn

from ..config import N_ACTIONS


class BeliefActor(nn.Module):
    def __init__(
        self,
        in_dim,
        hidden_dim=64,
        belief_scale=1.0,
        hidden_layer_norm=False,
    ):
        super().__init__()
        # belief_scale boosts the (k_max-dim) belief slice against the (x_dim) obs slice
        # so the actor can condition on belief instead of being drowned by x. See
        # config.belief_input_scale.
        self.belief_scale = belief_scale
        layers = [nn.Linear(in_dim, hidden_dim)]
        if hidden_layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.extend((nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)))
        if hidden_layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.extend((nn.ReLU(), nn.Linear(hidden_dim, N_ACTIONS)))
        self.net = nn.Sequential(*layers)
        # Zeroing the final head consumes no randomness and gives every seed the
        # same neutral P(a)=0.5 policy without perturbing critic initialization.
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, x, b):
        return self.net(torch.cat((x, self.belief_scale * b), dim=-1))


class BeliefCritic(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, belief_scale=1.0):
        super().__init__()
        self.belief_scale = belief_scale
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, b):
        return self.net(torch.cat((x, self.belief_scale * b), dim=-1)).squeeze(-1)
