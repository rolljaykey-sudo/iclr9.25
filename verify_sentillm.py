"""Reproduce the SentiLLM focus and ambient probes on CPU (Tables 4B and 12)."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from typing import Tuple

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

REVISION = "9042843409e165a28c2374ad0148215dd0928e74"
RECEIPT = Path(__file__).resolve().parent / "artifacts/external/sentillm_check.json"
FIXTURE = "CPU float64, seed 777, B=3 T=12 D=256 K=8"
EXACT = ("heads", "focus_out_max_shift", "focus_replacement_state_max_shift",
         "nonzero_grad_tensors", "disconnected_grad_tensors", "parameter_tensors",
         "layernorm_eps")
SHIFTS = ("internal_attention_max_shift", "query_control_state_max_shift",
          "ambient_gate_max_shift", "ambient_state_max_shift")


def verify_source(repo, receipt):
    assert receipt["git_head"] == REVISION, f"Expected a receipt for {REVISION}"
    files = {}
    for name in ("models/utils.py", "models/sentillm.py"):
        path = repo / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing SentiLLM source file: {path}")
        data = path.read_bytes()
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        files[name] = dict(sha256=hashlib.sha256(data).hexdigest(), blob_sha1=blob)
        assert files[name] == receipt["files"][name], f"Source hash mismatch: {name}"

    # An extracted release may sit inside an unrelated checkout.
    cmd = ["git", "--no-optional-locks", "-C", str(repo), "rev-parse"]
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(repo.parent))
    try:
        result = subprocess.run([*cmd, "HEAD"], capture_output=True, text=True, env=env)
    except FileNotFoundError:
        return files, False
    if result.returncode:
        return files, False
    head = result.stdout.strip()
    assert head == receipt["git_head"], f"Expected HEAD {REVISION}, found {head}"
    for name, hashes in files.items():
        blob = subprocess.check_output([*cmd, "HEAD:" + name], text=True, env=env).strip()
        assert blob == hashes["blob_sha1"], f"HEAD blob mismatch: {name}"
    return files, True


def load_classes(repo):
    # Load utilities and only the state block, avoiding the full model's imports.
    env = runpy.run_path(str(repo / "models/utils.py"))
    env["Tuple"] = Tuple
    path = repo / "models/sentillm.py"
    tree = ast.parse(path.read_bytes(), filename=str(path))
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == "SCCAStateAbstraction"]
    assert len(tree.body) == 1, "Expected one SCCAStateAbstraction definition"
    exec(compile(tree, str(path), "exec"), env)
    return env


def shift(a, b):
    return (a.detach() - b.detach()).abs().max().item()


def check(env, heads):
    torch = env["torch"]
    torch.manual_seed(777)
    m = env["SCCAStateAbstraction"](256, K=8, nhead=heads, state_layers=1).double().eval()
    layer = m.cross_attn_focus[0]
    assert isinstance(layer, env["MultiLayerCrossAttnBlock"]) and m.ln1.eps == 1e-5
    x = torch.randn(3, 12, 256, dtype=torch.float64, requires_grad=True)
    q = torch.randn(8, 256, dtype=torch.float64, requires_grad=True)
    traces = {}

    def capture(name):
        def hook(module, args, out):
            result = out[0] if isinstance(out, tuple) else out
            traces[name] = result.detach().clone()
            traces[name + "_context"] = args[-1].detach().clone()
        return hook

    layer.cross_attn.register_forward_hook(capture("inner"))
    layer.register_forward_hook(capture("focus"))
    m.cross_attn_ambient.register_forward_hook(capture("ambient"))
    m.calib_proj.register_forward_hook(capture("logit"))

    def run(query):
        state, _ = m(x, query)
        return dict(traces, state=state, gate=traces["logit"].sigmoid())

    base = run(q)
    assert torch.equal(base["focus"], q.detach().expand(3, -1, -1))
    (base["state"] * torch.randn_like(base["state"])).sum().backward()
    params = list(m.cross_attn_focus.parameters())
    nonzero = sum(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in params)
    disconnected = sum(p.grad is None for p in params)
    assert len(params) == 4 and nonzero == 0 and disconnected == 4

    with torch.no_grad():
        # Derange only the chosen stream across examples after salience gating.
        hook = layer.register_forward_pre_hook(lambda mod, a: (a[0], a[1].roll(1, 0)))
        focus = run(q)
        hook.remove()
        assert torch.equal(focus["ambient_context"], base["ambient_context"])
        assert torch.equal(focus["gate"], base["gate"])
        hook = m.cross_attn_ambient.register_forward_pre_hook(
            lambda mod, a: (a[0], a[1].roll(1, 0), a[2].roll(1, 0)))
        ambient = run(q)
        hook.remove()
        assert torch.equal(ambient["inner_context"], base["inner_context"])
        assert torch.equal(ambient["focus"], base["focus"])
        changed = q.detach().clone()
        changed[:, 0] += 0.3
        positive = run(changed)

    inner = shift(base["inner"], focus["inner"])
    returned = shift(base["focus"], focus["focus"])
    state = shift(base["state"], focus["state"])
    query = shift(base["state"], positive["state"])
    gate = shift(base["gate"], ambient["gate"])
    assert inner > 0 and returned == state == 0.0 and query > 0 and gate > 0
    return dict(heads=heads, internal_attention_max_shift=inner, focus_out_max_shift=returned,
                focus_replacement_state_max_shift=state, nonzero_grad_tensors=nonzero,
                disconnected_grad_tensors=disconnected,
                parameter_tensors=len(params), query_control_state_max_shift=query,
                ambient_gate_max_shift=gate, ambient_state_max_shift=shift(base["state"], ambient["state"]),
                layernorm_eps=m.ln1.eps)


def compare(result, receipt, tolerance):
    maximum = 0.0
    for dataset in ("mosi", "sims"):
        got, ref = result[dataset], receipt[dataset]
        for key in EXACT:
            assert got[key] == ref[key], f"{dataset}.{key}: {got[key]} != {ref[key]}"
        for key in SHIFTS:
            diff = abs(got[key] - ref[key])
            assert diff <= tolerance, (
                f"{dataset}.{key}: {got[key]} vs {ref[key]}, difference {diff} > {tolerance}"
            )
            maximum = max(maximum, diff)
        print(f"{dataset}: heads={got['heads']}, attention shift={got['internal_attention_max_shift']:.6g}, "
              f"focus output shift={got['focus_out_max_shift']}, "
              f"state shift={got['focus_replacement_state_max_shift']}, "
              f"disconnected={got['disconnected_grad_tensors']}/{got['parameter_tensors']}")
    return maximum


def main():
    if not __debug__:
        raise RuntimeError("Checks require Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentillm-repo", required=True, type=Path, metavar="PATH",
                        help=f"Local checkout or extracted release of SentiLLM {REVISION}")
    parser.add_argument("--receipt", type=Path, default=RECEIPT, metavar="PATH",
                        help="Reference probe JSON (default: bundled receipt)")
    parser.add_argument("--write-json", type=Path, metavar="PATH",
                        help="Save the verified probe to this file, replacing it if present")
    parser.add_argument("--strict-receipt", action="store_true",
                        help="Require absolute differences <= 1e-12 even across PyTorch versions")
    args = parser.parse_args()
    repo = args.sentillm_repo.resolve()
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    assert receipt["status"] == "PASS" and receipt["fixture"] == FIXTURE
    files, verified = verify_source(repo, receipt)

    import torch
    torch.set_num_threads(1)
    env = load_classes(repo)
    result = dict(git_head=REVISION, files=files, torch=str(torch.__version__),
                  fixture=FIXTURE, mosi=check(env, 4), sims=check(env, 8), status="PASS")
    tolerance = 1e-12 if args.strict_receipt or result["torch"] == receipt["torch"] else 1e-9
    maximum = compare(result, receipt, tolerance)
    if args.write_json is not None:
        path = args.write_json
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"SentiLLM CPU PASS | git HEAD verified={'yes' if verified else 'no (hashes only)'} "
          f"| torch={result['torch']} | tolerance={tolerance:g} | max_receipt_diff={maximum:.12g}")


if __name__ == "__main__":
    main()
