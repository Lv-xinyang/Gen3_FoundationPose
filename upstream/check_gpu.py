"""Check the model-based runtime, optionally executing GPU kernels without weights."""
import argparse
import importlib
import os
from pathlib import Path
import sys


def smoke_test(device):
    import numpy as np
    import torch
    import trimesh
    from omegaconf import OmegaConf
    from Utils import erode_depth, nvdiffrast_render
    from learning.models.refine_network import RefineNet
    from learning.models.score_network import ScoreNetMultiPair

    mesh = trimesh.Trimesh([[-.5, -.5, 1], [.5, -.5, 1], [0, .5, 1]], [[0, 1, 2]], process=False)
    pose = torch.eye(4, device=device)[None]
    k = np.array([[30., 0, 16], [0, 30., 16], [0, 0, 1]], dtype=np.float32)
    rgb, depth, _ = nvdiffrast_render(K=k, H=32, W=32, ob_in_cams=pose, mesh=mesh)
    if not torch.isfinite(depth).all() or not (depth > 0).any():
        raise RuntimeError('Rasterizer returned no valid geometry.')
    filtered = erode_depth(np.ones((16, 16), dtype=np.float32), device=device)
    if not np.allclose(filtered, 1):
        raise RuntimeError('Depth filter failed the constant-plane check.')
    with torch.inference_mode():
        a = torch.rand(2, 6, 160, 160, device=device)
        b = torch.rand_like(a)
        refine = RefineNet(OmegaConf.create({'use_BN': True, 'rot_rep': 'axis_angle'}), c_in=6).to(device).eval()
        refined = refine(a[:1], b[:1])
        score = ScoreNetMultiPair(OmegaConf.create({'use_BN': True}), c_in=6).to(device).eval()
        scores = score(a, b, L=2)['score_logit']
        if not all(torch.isfinite(v).all() for v in (*refined.values(), scores)):
            raise RuntimeError('Network forward returned nonfinite values.')
    if device == 'cuda':
        torch.cuda.synchronize()
        print(f'Peak CUDA memory (smoke test only): {torch.cuda.max_memory_allocated()/2**20:.0f} MiB')
    print('PASS: rasterizer, depth filter, refiner and scorer executed on ' + device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='cuda')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--require-inputs', action='store_true', help='Fail if official weights or demo data are missing.')
    args = parser.parse_args()
    os.environ['FOUNDATIONPOSE_DEVICE'] = args.device
    os.environ.setdefault('FOUNDATIONPOSE_BATCH_SIZE', '8')
    os.environ.setdefault('FOUNDATIONPOSE_RENDER_BATCH_SIZE', '32')
    print(f'Python: {sys.executable}')
    errors = []
    try:
        import torch
        from inference_device import DEVICE
        print(f'PyTorch: {torch.__version__}; runtime CUDA: {torch.version.cuda}; device: {DEVICE}')
        if DEVICE == 'cuda':
            gpu = torch.cuda.get_device_properties(0)
            print(f'GPU: {gpu.name}; VRAM: {gpu.total_memory/2**30:.2f} GiB; capability: {gpu.major}.{gpu.minor}')
        modules = ['cv2', 'numpy', 'trimesh', 'open3d', 'numba', 'kornia', 'omegaconf']
        if DEVICE == 'cuda':
            modules += ['nvdiffrast.torch', 'warp']
        for name in modules:
            try:
                importlib.import_module(name)
                print(f'import {name}: OK')
            except Exception as exc:
                errors.append(f'{name}: {exc}')
        if not errors:
            import estimater
            print('import estimater: OK')
            from Utils import so3_exp_map
            print('Rotation transforms: ' + so3_exp_map.__module__)
            if args.smoke_test:
                smoke_test(DEVICE)
    except Exception as exc:
        errors.append(f'Runtime: {exc}')
    root = Path(__file__).resolve().parent
    required = [root / 'weights' / stamp / filename
                for stamp in ('2023-10-28-18-33-37', '2024-01-11-20-02-45')
                for filename in ('config.yml', 'model_best.pth')]
    required += [root / 'demo_data/mustard0' / name for name in ('cam_K.txt', 'mesh/textured_simple.obj')]
    for path in required:
        if not path.is_file():
            message = f'Missing input: {path.relative_to(root)}'
            print(('ERROR' if args.require_inputs else 'WARNING') + ': ' + message)
            if args.require_inputs:
                errors.append(message)
    for message in errors:
        print('ERROR: ' + message)
    if not args.require_inputs:
        print('Input warnings do not fail this runtime check; use --require-inputs before the demo.')
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
