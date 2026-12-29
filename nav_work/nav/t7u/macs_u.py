"""t7u/macs_u.py: params and MACs of the NanoTrack ONNX models (Conv/ConvTranspose/Gemm/MatMul) at the sizes cv2.TrackerNano uses
(template 127 -> backbone, search 255 -> backbone, head on the two feature maps). Shape inference with onnx."""
import onnx, numpy as np
from onnx import shape_inference, helper, numpy_helper
D = '/Users/samsung-pc/MicroduckLab/vision-sim/models/nanotrack/'
def info(fn, inshapes):
    m = onnx.load(D + fn)
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    params = sum(v.size for v in inits.values())
    for inp in m.graph.input:
        if inp.name in inshapes:
            dims = inp.type.tensor_type.shape.dim
            for d, s in zip(dims, inshapes[inp.name]): d.ClearField('dim_param'); d.dim_value = s
    print(fn, 'inputs', [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input if i.name not in inits])
    del m.graph.value_info[:]
    for o in m.graph.output:
        o.type.tensor_type.shape.ClearField("dim") if inshapes else None
    m = shape_inference.infer_shapes(m)
    sh = {}
    for vi in list(m.graph.value_info) + list(m.graph.output) + list(m.graph.input):
        sh[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    macs = 0
    for nd in m.graph.node:
        if nd.op_type in ('Conv', 'ConvTranspose'):
            w = inits[nd.input[1]]; o = sh.get(nd.output[0])
            if not o or 0 in o: print('noshape', nd.name); continue
            macs += int(np.prod(o)) * int(np.prod(w.shape[1:])) if nd.op_type == 'Conv' else int(np.prod(sh[nd.input[0]])) * int(np.prod(w.shape[1:]))
        elif nd.op_type in ('Gemm', 'MatMul'):
            a = sh.get(nd.input[0]); o = sh.get(nd.output[0]); macs += int(np.prod(o)) * a[-1]
    print(fn, 'params', params, 'MMAC', macs / 1e6, 'outputs', [(o.name, sh[o.name]) for o in m.graph.output])
    return params, macs
import sys
p1, mt = info('nanotrack_backbone_sim.onnx', {'input': [1, 3, 127, 127]})
_, ms = info('nanotrack_backbone_sim.onnx', {'input': [1, 3, 255, 255]})
mh = onnx.load(D + 'nanotrack_head_sim.onnx')
print('head inputs', [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in mh.graph.input])
p2, mhd = info('nanotrack_head_sim.onnx', {})
print(f'SUMMARY params backbone {p1} head {p2}; MMAC template {mt/1e6:.1f} (once at init), per update search {ms/1e6:.1f} + head {mhd/1e6:.1f} = {(ms+mhd)/1e6:.1f}')
