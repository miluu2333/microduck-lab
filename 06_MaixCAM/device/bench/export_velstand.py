"""Export the MicroDuck velstand ONNX graph to the board's NumPy runtime."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper


def export(model_path, output_path):
    model_bytes = model_path.read_bytes()
    model = onnx.load_from_string(model_bytes)
    onnx.checker.check_model(model)
    graph = model.graph
    expected_ops = ['Sub', 'Div', 'Gemm', 'Elu', 'Gemm', 'Elu', 'Gemm', 'Elu', 'Gemm']
    if [node.op_type for node in graph.node] != expected_ops:
        raise ValueError('Unsupported policy graph')
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError('Expected one observation tensor and one action tensor')
    values = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    previous = graph.input[0].name
    layers = []
    payload = {}
    for node in graph.node:
        if node.domain or node.input[0] != previous or len(node.output) != 1:
            raise ValueError('Expected an unbranched standard ONNX graph')
        previous = node.output[0]
        attributes = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        if node.op_type in ('Sub', 'Div'):
            if attributes or len(node.input) != 2:
                raise ValueError('Unexpected normalization operator')
            key = 'mean' if node.op_type == 'Sub' else 'divisor'
            payload[key] = values[node.input[1]].reshape(61)
        elif node.op_type == 'Gemm':
            if attributes != {'alpha': 1.0, 'beta': 1.0, 'transB': 1} or len(node.input) != 3:
                raise ValueError('Unexpected Gemm configuration')
            weight, bias = (values[name] for name in node.input[1:])
            layers.append((weight, bias))
        elif attributes != {'alpha': 1.0} or len(node.input) != 1:
            raise ValueError('Unexpected ELU configuration')
    if previous != graph.output[0].name:
        raise ValueError('Graph output differs from the last layer')
    widths = (61, 512, 256, 128, 14)
    for index, (weight, bias) in enumerate(layers):
        if weight.shape != (widths[index + 1], widths[index]) or bias.shape != (widths[index + 1],):
            raise ValueError(f'Invalid layer dimensions at {index}')
        payload[f'w{index}'] = weight
        payload[f'b{index}'] = bias
    if any(x.dtype != np.float32 or not np.isfinite(x).all() for x in payload.values()):
        raise ValueError('Expected finite float32 weights and normalization')
    if np.any(payload['divisor'] == 0):
        raise ValueError('Normalization divisor contains zero')
    rng = np.random.default_rng(61)
    fixtures = (payload['mean'] + rng.uniform(-1.5, 1.5, (64, 61)) * payload['divisor']).astype(np.float32)
    fixtures[0].fill(0)
    fixtures[0, 5] = -1
    fixtures[1] = payload['mean']
    reference = ort.InferenceSession(model_bytes, providers=['CPUExecutionProvider'])
    actions = np.vstack([reference.run(None, {graph.input[0].name: obs[None, :]})[0] for obs in fixtures])
    if not np.isfinite(actions).all():
        raise ValueError('ONNX Runtime returned non-finite actions')
    np.savez(output_path, **payload, fixture_obs=fixtures, fixture_actions=actions,
             onnx_sha256=np.array(hashlib.sha256(model_bytes).hexdigest()))
    print(output_path, actions.shape, hashlib.sha256(model_bytes).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    export(args.model, args.output)
