"""Exercise the v2 loader on real MPS tensors. The separate CPU control never certifies MPS."""

import argparse
import gc
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from collections import Counter
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

# Set before torch is imported. A missing Metal op must surface as an error.
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, GgufConfig
from transformers.integrations.gguf.kernels import get_gguf_kernel
from transformers.integrations.gguf.utils import GgufEmbedding, GgufLinear

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "inputs.json").read_text())
FILES = {x["target"]: x for x in MANIFEST["files"]}
PROMPT = "The first ten numbers are 1, 2, 3, 4, 5,"
SIZES = ("70m", "160m", "410m")
FORMATS = ("Q4_K_M", "Q8_0")


def require(value, message):
    if not value:
        raise RuntimeError(message)


def fetch(key, data):
    entry = FILES[key]
    if data is None:
        path = Path(
            hf_hub_download(
                entry["repo"],
                entry["filename"],
                revision=entry["revision"],
                repo_type=entry["type"],
            )
        )
    else:
        path = data / key
    with path.open("rb") as f:
        require(
            hashlib.file_digest(f, "sha256").hexdigest() == entry["sha256"],
            f"Wrong SHA-256 for {key}",
        )
    return path


def tokens(tok, data):
    import pyarrow.parquet as pq

    text = "".join(
        pq.read_table(fetch("wikitext.parquet", data), columns=["text"])[
            "text"
        ].to_pylist()[:250]
    )
    ids = tok.encode(text, add_special_tokens=False)[:320]
    stream = (" ".join(map(str, ids)) + "\n").encode()
    require(
        len(ids) == 320
        and hashlib.sha256(stream).hexdigest() == MANIFEST["input_sha256"],
        "Token IDs differ from the original CPU benchmark",
    )
    return torch.tensor([ids], dtype=torch.long)


def preflight(report):
    report.update(
        mps_built=torch.backends.mps.is_built(),
        mps_available=torch.backends.mps.is_available(),
    )
    require(
        sys.platform == "darwin" and platform.machine() == "arm64",
        "An arm64 macOS machine is required",
    )
    require(report["mps_built"] and report["mps_available"], "PyTorch MPS unavailable")
    probe = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="mps")
    result = probe @ probe
    torch.mps.synchronize()
    require(
        result.device.type == "mps"
        and result.cpu().tolist() == [[7.0, 10.0], [15.0, 22.0]],
        "MPS matmul failed",
    )
    report["gpu"] = getattr(torch.backends.mps, "get_name", lambda: "MPS")()
    kernel = get_gguf_kernel()
    require(
        kernel is not False,
        "ggml-org/ggml-quantization v1 failed to load. Dense fallback rejected",
    )
    report["gemv_types"] = sorted(int(t) for t in kernel.gemv_types)
    report["kernel_module"] = kernel.mul_mat_vec.__module__
    print("MPS preflight", json.dumps(report), flush=True)
    return kernel


@contextmanager
def count_kernel_calls(kernel):
    """Observe real kernel calls during the correctness pass. Remove counters before timing."""
    originals = {}
    calls = Counter()

    def observed(name, operation):
        def wrapper(*args, **kwargs):
            require(args[0].dtype == torch.uint8, f"{name} did not receive GGUF bytes")
            for x in (*args, *kwargs.values()):
                if torch.is_tensor(x):
                    require(x.device.type == "mps", f"Non-MPS argument to {name}")
            result = operation(*args, **kwargs)
            require(result.device.type == "mps", f"Non-MPS result from {name}")
            calls[name] += 1
            return result

        return wrapper

    try:
        for name in ("mul_mat_vec", "dequantize", "get_rows"):
            originals[name] = getattr(kernel, name)
            setattr(kernel, name, observed(name, originals[name]))
        yield calls
    finally:
        for name, operation in originals.items():
            setattr(kernel, name, operation)


def load(file, device):
    options = {}
    if device == "cpu":
        options.update(
            quantization_config=GgufConfig(gguf_file=file.name, dequantize=True),
            attn_implementation="sdpa",
        )
    model, info = AutoModelForCausalLM.from_pretrained(
        file.parent,
        gguf_file=file.name,
        dtype=torch.float32,
        local_files_only=True,
        device_map=device,
        output_loading_info=True,
        **options,
    )
    require(not any(info.values()), f"Loading discrepancies {info}")
    require(
        all(p.device.type == device for p in model.parameters()),
        f"Parameters outside {device}",
    )
    if device == "cpu":
        require(
            all(p.dtype == torch.float32 for p in model.parameters()),
            "Reference must be dense float32",
        )
    return model.eval()


def check_packing(model):
    n = model.config.num_hidden_layers
    linears = [m for m in model.modules() if isinstance(m, GgufLinear)]
    embeds = [m for m in model.modules() if isinstance(m, GgufEmbedding)]
    require(
        len(linears) == 4 * n + 1 and len(embeds) == 1,
        "Incomplete packed layers or dense fallback",
    )
    require(
        all(
            m.weight.dtype == torch.uint8 and m.weight.device.type == "mps"
            for m in linears + embeds
        ),
        "Not all packed weights are uint8 on MPS",
    )
    require(
        all(
            isinstance(b.attention.query_key_value, GgufLinear)
            for b in model.gpt_neox.layers
        ),
        "QKV did not remain packed",
    )
    return dict(
        packed_linears=len(linears), packed_embeddings=len(embeds), packed_qkv=n
    )


@torch.inference_mode()
def replay(model, ids, keep_logits):
    """Fixed 256-token prefill and 64 single-token decodes. Synchronize both phase boundaries."""
    sync = torch.mps.synchronize if ids.device.type == "mps" else lambda: None
    sync()
    t0 = time.perf_counter()
    out = model(input_ids=ids[:, :256], use_cache=True, logits_to_keep=1)
    outputs = [out.logits[0, -1]]
    predictions = [int(outputs[0].argmax())]
    sync()
    t1 = time.perf_counter()
    for index in range(256, 320):
        out = model(
            input_ids=ids[:, index : index + 1],
            cache=out.cache,
            use_cache=True,
            logits_to_keep=1,
        )
        score = out.logits[0, -1]
        predictions.append(int(score.argmax()))
        if keep_logits:
            outputs.append(score)
    sync()
    t2 = time.perf_counter()
    require(
        out.logits.device.type == ids.device.type and out.cache.get_seq_length() == 320,
        "Device/cache mismatch",
    )
    scores = torch.stack(outputs).float().cpu() if keep_logits else None
    if keep_logits:
        require(
            scores.shape[0] == 65 and torch.isfinite(scores).all().item(),
            "Non-finite or incomplete scores",
        )
    return scores, dict(
        prefill_ms=1000 * (t1 - t0), decode_tokens_s=64 / (t2 - t1), ids=predictions
    )


@torch.inference_mode()
def generate(model, tokenizer):
    ids = tokenizer(PROMPT, return_tensors="pt").input_ids.to(model.device)
    output = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        do_sample=False,
        max_new_tokens=8,
        pad_token_id=tokenizer.pad_token_id,
    )
    require(output.device.type == model.device.type, "Wrong generation device")
    return tokenizer.decode(output[0, ids.shape[1] :].cpu().tolist())


def compare(reference, actual):
    a = reference - reference.mean(dim=1, keepdim=True)
    b = actual - actual.mean(dim=1, keepdim=True)
    cosine = torch.nn.functional.cosine_similarity(a, b, dim=1)
    return dict(
        top1_matches=int((reference.argmax(-1) == actual.argmax(-1)).sum()),
        positions=len(actual),
        min_centered_cosine=float(cosine.min()),
        mean_centered_cosine=float(cosine.mean()),
        max_absolute_delta=float((reference - actual).abs().max()),
    )


def one(size, kind, kernel, args, record):
    key = f"{size}/gguf/pythia-{size}.{kind}.gguf"
    path = fetch(key, args.data)
    record["sha256"] = FILES[key]["sha256"]
    tok = AutoTokenizer.from_pretrained(
        path.parent, gguf_file=path.name, local_files_only=True
    )
    ids = tokens(tok, args.data)
    cpu = load(path, "cpu")
    reference, cpu_run = replay(cpu, ids, True)
    record.update(cpu_predictions=cpu_run["ids"], cpu_completion=generate(cpu, tok))
    del cpu
    gc.collect()
    if args.cpu_control:
        return
    model = load(path, "mps")
    record.update(check_packing(model))
    record["attention"] = str(model.config._attn_implementation)
    ids = ids.to("mps")
    with count_kernel_calls(kernel) as calls:
        actual, warmup = replay(model, ids, True)
    record.update(
        kernel_calls=dict(calls),
        mps_predictions=warmup["ids"],
        **compare(reference, actual),
    )
    require(
        calls["mul_mat_vec"] >= 64 * record["packed_linears"]
        and calls["get_rows"] >= 65
        and calls["dequantize"] > 0,
        "Required packed MPS operations were not observed",
    )
    record["mps_completion"] = generate(model, tok)
    torch.mps.synchronize()
    record["mps_allocated_bytes"] = torch.mps.current_allocated_memory()
    require(record["mps_allocated_bytes"] > 0, "MPS allocator is empty")
    if size == "70m":
        require(
            record["mps_completion"].startswith(" 6, 7, 8"),
            "Pythia-70M integration prompt mismatch",
        )
    require(
        record["min_centered_cosine"] >= 0.99 and record["top1_matches"] >= 59,
        "Logit comparison needs review",
    )
    times = []
    for _ in range(args.trials):
        _, sample = replay(model, ids, False)
        sample["matches_warmup"] = sum(
            x == y for x, y in zip(sample.pop("ids"), warmup["ids"])
        )
        times.append(sample)
    record.update(
        trials=times,
        median_prefill_ms=statistics.median(t["prefill_ms"] for t in times),
        median_decode_tokens_s=statistics.median(t["decode_tokens_s"] for t in times),
    )
    check_packing(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu-control",
        action="store_true",
        help="Run the CPU reference only, saving a different report",
    )
    parser.add_argument(
        "--data",
        type=Path,
        help="Existing evaluation data/ folder instead of downloading files",
    )
    parser.add_argument("--trials", type=int, choices=range(1, 11), default=5)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    path = Path("cpu-control.json" if args.cpu_control else "mps-results.json")
    report = dict(
        status="INCOMPLETE",
        native_mps_validated=False,
        base=MANIFEST["base"],
        patch_sha256=MANIFEST["patch_sha256"],
        input_sha256=MANIFEST["input_sha256"],
        platform=platform.system(),
        macos=platform.mac_ver()[0],
        architecture=platform.machine(),
        python=platform.python_version(),
        torch=torch.__version__,
        packages={
            k: version(k)
            for k in (
                "transformers",
                "kernels",
                "accelerate",
                "gguf",
                "huggingface-hub",
            )
        },
        fallback=os.environ["PYTORCH_ENABLE_MPS_FALLBACK"],
        cases=[],
    )

    def save():
        path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    save()
    try:
        kernel = None if args.cpu_control else preflight(report)
        for size in SIZES:
            for kind in FORMATS:
                row = dict(size=size, format=kind, status="RUNNING")
                report["cases"].append(row)
                save()
                try:
                    one(size, kind, kernel, args, row)
                    row["status"] = "CPU_CONTROL" if args.cpu_control else "PASS"
                except Exception as error:
                    row.update(
                        status="FAILED", error=f"{type(error).__name__}: {error}"
                    )
                save()
                print(
                    json.dumps(
                        {
                            k: v
                            for k, v in row.items()
                            if k not in ("cpu_predictions", "mps_predictions", "trials")
                        }
                    ),
                    flush=True,
                )
                gc.collect()
                if not args.cpu_control:
                    torch.mps.empty_cache()
        require(
            len(report["cases"]) == 6
            and all(
                r["status"] == ("CPU_CONTROL" if args.cpu_control else "PASS")
                for r in report["cases"]
            ),
            "At least one checkpoint failed. Inspect the JSON report.",
        )
        report.update(
            status="CPU_CONTROL_ONLY" if args.cpu_control else "PASS",
            native_mps_validated=not args.cpu_control,
        )
    except Exception as error:
        report.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save()
        print(report["status"], path, flush=True)


if __name__ == "__main__":
    main()
