"""Project a posture update onto raw obs[50] only. Inference-only checkpoint."""
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F


def forward(state, obs, eps):
    x = (obs - state['obs_normalizer._mean']) / (state['obs_normalizer._std'] + eps)
    for i in (0, 2, 4, 6):
        x = F.linear(x, state[f'mlp.{i}.weight'], state[f'mlp.{i}.bias'])
        if i != 6:
            x = F.elu(x)
    return x


def project(folder):
    paired = json.loads((folder / 'all.json').read_text())
    _, parent, candidate = [key for key in paired if key.endswith('.pt')]
    def load(path):
        return torch.load(path, map_location='cpu', weights_only=False)['actor_state_dict']
    base, trained = load(parent), load(candidate)
    for name in ('obs_normalizer._mean', 'obs_normalizer._std'):
        torch.testing.assert_close(base[name], trained[name], rtol=0, atol=0)
    # Confirm the installed normalizer's divisor against the actual exported policy.
    import onnx
    graph = onnx.load(str(folder / 'candidate_sim.onnx')).graph
    divisor = next(n.input[1] for n in graph.node if n.op_type == 'Div')
    scale = next(onnx.numpy_helper.to_array(t).copy() for t in graph.initializer if t.name == divisor)
    eps = .01
    torch.testing.assert_close(torch.from_numpy(scale), base['obs_normalizer._std'] + eps)
    result = {k: v.clone() for k, v in base.items()}
    delta = trained['mlp.0.weight'][:, 50] - base['mlp.0.weight'][:, 50]
    result['mlp.0.weight'][:, 50] += delta
    result['mlp.0.bias'] += delta * base['obs_normalizer._mean'][0, 50] / scale[0, 50]
    obs = torch.randn((4096, 61), generator=torch.Generator().manual_seed(9203)) * .05
    obs[:, 50] = 0.
    obs[:, 57] = torch.linspace(-.025, 0., len(obs))
    error = (forward(base, obs, eps) - forward(result, obs, eps)).abs().max().item()
    if not error < 1e-5:
        raise ValueError(f'Zero-command regression: {error}')
    obs[:, 50] = .6
    effect = (forward(base, obs, eps) - forward(result, obs, eps)).abs().max().item()
    if not effect > error:
        raise ValueError('No detectable steering update')
    torch.save({'actor_state_dict': result}, folder / 'yaw_only_sim.pt')
    report = dict(parent=parent, source=candidate, samples=len(obs), zero_yaw_max_error=error,
                  turn_max_change=effect, hardware_approved=False)
    (folder / 'projection.json').write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == '__main__':
    project(Path(sys.argv[1]))
