"""Export inference only: PPO logits or Double DQN Q-values from raw float32 observations."""
import argparse
from pathlib import Path
import torch
from torch import nn
from .network import load_model


class Actor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.features = policy.features_extractor
        self.head = policy.action_net

    def forward(self, obs):
        return self.head(self.features(obs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    model = load_model(args.model)
    actor = (model.q_net if getattr(model,"experiment_algorithm","ppo")=="double_dqn" else Actor(model.policy)).eval()
    sample = torch.rand(8, *model.observation_space.shape)
    with torch.no_grad():
        traced = torch.jit.trace(actor, sample)
        torch.testing.assert_close(traced(sample), actor(sample))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(args.output))


if __name__ == "__main__":
    main()
