"""
Quantum-Inspired Reservoir + Grover Adapter for LLM Fine-Tuning
---------------------------------------------------------------
Standalone Google Colab / GPU script (T4-safe fp16 + complex64).

Architecture:
  1. Complex-valued Echo-State Reservoir for constructive & destructive interference.
  2. Differentiable Grover-style soft phase oracle + diffusion operator
     D = 2|psi><psi| - I on K = 2^n amplitude modes.
  3. Residual readout projected back into the frozen LLM hidden states.
"""

import gc
import json
import math
import os
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from datasets import load_dataset
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


# %% [1] Quantum-Inspired Reservoir + Grover Adapter
class QuantumReservoirGroverAdapter(nn.Module):
    """
    GPU-tuned quantum-inspired reservoir adapter:
      - Preserves complex64 buffers across .to(...) calls.
      - Runs complex amplitude math in fp32/complex64 outside autocast.
    """

    def __init__(
        self,
        hidden_size: int,
        reservoir_size: int = 128,
        num_grover_qubits: int = 4,  # K = 16 modes
        grover_iters: int = 1,
        leak_rate: float = 0.7,
        spectral_radius: float = 0.9,
        alpha_init: float = 0.15,
        seed: int = 42,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.reservoir_size = reservoir_size
        self.num_modes = 2**num_grover_qubits
        self.grover_iters = grover_iters
        self.leak_rate = leak_rate

        # Real & imaginary input projections into the complex reservoir
        self.in_real = nn.Linear(hidden_size, reservoir_size, bias=False)
        self.in_imag = nn.Linear(hidden_size, reservoir_size, bias=False)

        # Fixed unitary-like complex reservoir matrix (non-trainable buffer)
        rng = torch.Generator().manual_seed(seed)
        rand_mat = torch.randn(reservoir_size, reservoir_size, generator=rng, dtype=torch.cfloat)
        q, _ = torch.linalg.qr(rand_mat)
        phases = torch.exp(1j * 2 * math.pi * torch.rand(reservoir_size, generator=rng))
        reservoir_w = ((q * phases.unsqueeze(0)) * spectral_radius).to(torch.complex64)
        self.register_buffer("reservoir_w", reservoir_w)

        # Trainable phase rotation for controllable constructive/destructive interference
        self.phase_bias = nn.Parameter(torch.zeros(reservoir_size, dtype=torch.float32))

        # Project reservoir state to K = 2^n Grover amplitude modes
        self.to_modes_real = nn.Linear(reservoir_size, self.num_modes, bias=False)
        self.to_modes_imag = nn.Linear(reservoir_size, self.num_modes, bias=False)

        # Learned soft phase oracle
        self.oracle_scorer = nn.Sequential(
            nn.Linear(self.num_modes * 2, self.num_modes),
            nn.SiLU(),
            nn.Linear(self.num_modes, self.num_modes),
        )

        # Zero-initialized readout for a clean residual start
        self.out_proj = nn.Linear(self.num_modes * 2, hidden_size, bias=False)
        nn.init.zeros_(self.out_proj.weight)

        self.alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))
        self.last_mark_prob: torch.Tensor | None = None

    def _apply(self, fn):
        """Prevent .to(float32) from casting the complex64 reservoir buffer to real."""
        super()._apply(fn)
        if hasattr(self, "reservoir_w") and self.reservoir_w is not None:
            if not self.reservoir_w.is_complex():
                self.reservoir_w = self.reservoir_w.to(torch.complex64)
        return self

    def evolve_reservoir(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, H] fp32 -> complex reservoir states [B, T, R]"""
        bsz, seq_len, _ = x.shape
        drive = torch.complex(self.in_real(x), self.in_imag(x)).to(torch.complex64)
        state = torch.zeros(bsz, self.reservoir_size, dtype=torch.complex64, device=x.device)
        phase_rot = torch.exp(1j * self.phase_bias.to(torch.float32)).to(torch.complex64)
        w_t = self.reservoir_w.to(device=x.device, dtype=torch.complex64).T

        states = []
        one_minus_leak = 1.0 - self.leak_rate
        leak = self.leak_rate

        for t in range(seq_len):
            u_t = drive[:, t, :]
            z = torch.matmul(state, w_t) * phase_rot + u_t
            mag = torch.tanh(torch.abs(z))
            angle = torch.angle(z + 1e-8)
            next_state = (mag * torch.exp(1j * angle)).to(torch.complex64)
            state = ((one_minus_leak * state) + (leak * next_state)).to(torch.complex64)
            states.append(state)

        return torch.stack(states, dim=1)

    def grover_amplify(self, psi: torch.Tensor) -> torch.Tensor:
        """Applies differentiable phase oracle and Grover diffusion D = 2|psi><psi| - I."""
        psi = psi.to(torch.complex64)
        norm = torch.linalg.vector_norm(psi, dim=-1, keepdim=True).clamp_min(1e-8)
        psi = psi / norm

        feat = torch.cat([psi.real, psi.imag], dim=-1)
        mark_prob = torch.sigmoid(self.oracle_scorer(feat))
        self.last_mark_prob = mark_prob

        oracle_phase = torch.exp(1j * math.pi * mark_prob).to(torch.complex64)
        current = psi

        for _ in range(self.grover_iters):
            # 1. Soft phase flip on marked modes
            current = current * oracle_phase
            # 2. Grover diffusion operator
            inner = torch.sum(torch.conj(psi) * current, dim=-1, keepdim=True)
            current = (2.0 * inner * psi - current).to(torch.complex64)
            c_norm = torch.linalg.vector_norm(current, dim=-1, keepdim=True).clamp_min(1e-8)
            current = current / c_norm

        return current

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        with torch.amp.autocast("cuda", enabled=False):
            x = hidden_states.to(torch.float32)
            res_state = self.evolve_reservoir(x)
            modes = torch.complex(
                self.to_modes_real(res_state.real),
                self.to_modes_imag(res_state.imag),
            )
            amplified = self.grover_amplify(modes)
            feat = torch.cat([amplified.real, amplified.imag], dim=-1)
            delta = self.alpha * self.out_proj(feat)
        return delta.to(orig_dtype)


def attach_adapters(
    model: nn.Module,
    layer_indices: List[int],
    reservoir_size: int = 128,
    num_grover_qubits: int = 4,
    grover_iters: int = 1,
    alpha_init: float = 0.15,
) -> Tuple[nn.ModuleList, List]:
    """Freeze base LLM and hook QuantumReservoirGroverAdapter onto selected decoder layers."""
    for p in model.parameters():
        p.requires_grad = False

    hidden_size = model.config.hidden_size
    adapters = nn.ModuleList()
    hooks = []
    layers = model.model.layers

    for i, idx in enumerate(layer_indices):
        layer_device = next(layers[idx].parameters()).device
        adapter = QuantumReservoirGroverAdapter(
            hidden_size=hidden_size,
            reservoir_size=reservoir_size,
            num_grover_qubits=num_grover_qubits,
            grover_iters=grover_iters,
            alpha_init=alpha_init,
            seed=42 + i,
        ).to(device=layer_device)
        adapters.append(adapter)

        def make_hook(adp: QuantumReservoirGroverAdapter):
            def hook_fn(module, inputs, output):
                if isinstance(output, tuple):
                    h = output[0]
                    return (h + adp(h),) + output[1:]
                return output + adp(output)

            return hook_fn

        hooks.append(layers[idx].register_forward_hook(make_hook(adapter)))

    return adapters, hooks


def oracle_sparsity_loss(adapters: nn.ModuleList) -> torch.Tensor:
    """Binary entropy penalty that nudges soft oracle probabilities toward 0 or 1."""
    losses = []
    for adp in adapters:
        p = adp.last_mark_prob
        if p is None:
            continue
        p_c = p.clamp(1e-4, 1.0 - 1e-4)
        ent = -(p_c * torch.log(p_c) + (1.0 - p_c) * torch.log(1.0 - p_c))
        losses.append(ent.mean())
    if not losses:
        return torch.tensor(0.0)
    return torch.stack(losses).mean()


# %% [2] Dataset Loading & Pre-Tokenization
def format_alpaca_example(row: Dict) -> Tuple[str, str]:
    instruction = (row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    output = (row.get("output") or "").strip()
    if inp:
        prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{inp}\n\n### Response:\n"
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    return prompt, output


def load_public_splits(train_samples: int = 1000, val_samples: int = 200, seed: int = 42):
    try:
        ds = load_dataset("yahma/alpaca-cleaned", split="train")
    except Exception:
        ds = load_dataset("databricks/databricks-dolly-15k", split="train")
        ds = ds.map(
            lambda r: {
                "instruction": r.get("instruction", ""),
                "input": r.get("context", ""),
                "output": r.get("response", ""),
            }
        )

    ds = ds.shuffle(seed=seed)
    total_needed = min(len(ds), train_samples + val_samples)
    ds = ds.select(range(total_needed))
    val_ds = ds.select(range(min(val_samples, total_needed // 5)))
    train_ds = ds.select(range(len(val_ds), total_needed))
    return train_ds, val_ds


def pretokenize_split(ds, tokenizer, max_len: int = 160):
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_token = tokenizer.eos_token or ""
    items = []
    for row in ds:
        prompt, answer = format_alpaca_example(row)
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        full_ids = tokenizer(prompt + answer + eos_token, add_special_tokens=False).input_ids[:max_len]
        if len(full_ids) < 2:
            continue
        labels = list(full_ids)
        prompt_len = min(len(prompt_ids), len(labels) - 1)
        for i in range(prompt_len):
            labels[i] = -100
        items.append((full_ids, labels))

    def collate(batch: List[Tuple[List[int], List[int]]]):
        max_t = max(len(x[0]) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
        labels = torch.full((bsz, max_t), -100, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_t), dtype=torch.long)
        for i, (ids, lbl) in enumerate(batch):
            t = len(ids)
            input_ids[i, :t] = torch.tensor(ids, dtype=torch.long)
            labels[i, :t] = torch.tensor(lbl, dtype=torch.long)
            attention_mask[i, :t] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    return items, collate


# %% [3] Evaluation & Inference Helpers
def measure_forward_flops(model: nn.Module, sample_batch: Dict[str, torch.Tensor]) -> int:
    model.eval()
    flop_counter = FlopCounterMode(display=False)
    with torch.inference_mode(), flop_counter:
        _ = model(
            input_ids=sample_batch["input_ids"],
            attention_mask=sample_batch["attention_mask"],
        )
    return int(flop_counter.get_total_flops())


@torch.inference_mode()
def evaluate_loss_ppl(
    model: nn.Module, val_loader: DataLoader, device: torch.device, model_dtype: torch.dtype
) -> Dict:
    model.eval()
    total_loss, steps = 0.0, 0
    for batch in val_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=model_dtype):
            out = model(**batch)
        total_loss += float(out.loss.detach().cpu())
        steps += 1
    mean_loss = total_loss / max(steps, 1)
    return {"val_loss": round(mean_loss, 4), "val_ppl": round(math.exp(min(mean_loss, 20.0)), 4)}


@torch.inference_mode()
def generate_response(model, tokenizer, instruction: str, inp: str = "", max_new_tokens: int = 96) -> str:
    prompt, _ = format_alpaca_example({"instruction": instruction, "input": inp, "output": ""})
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# %% [4] Main Training, Saving & Inference Run
def main():
    # --- Configuration ---
    MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
    TRAIN_SAMPLES = 1000
    VAL_SAMPLES = 200
    MAX_LEN = 160
    BATCH_SIZE = 4
    GRAD_ACCUM_STEPS = 4
    EPOCHS = 1
    LR = 1e-3
    ORACLE_REG_WEIGHT = 0.02
    RESERVOIR_SIZE = 64
    NUM_GROVER_QUBITS = 4
    GROVER_ITERS = 1
    CKPT_PATH = "q_reservoir_grover_adapters.pt"
    METRICS_PATH = "grover_run_metrics.json"

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(0)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        is_t4_or_older = any(k in gpu_name.upper() for k in ("T4", "V100", "P100", "GTX", "RTX 20"))
        model_dtype = torch.float16 if is_t4_or_older else torch.bfloat16
    else:
        device = torch.device("cpu")
        gpu_name = "CPU"
        model_dtype = torch.float32

    print(f"Device: {gpu_name} | dtype: {model_dtype} | model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_ds, val_ds = load_public_splits(train_samples=TRAIN_SAMPLES, val_samples=VAL_SAMPLES, seed=42)
    train_items, collate_fn = pretokenize_split(train_ds, tokenizer, max_len=MAX_LEN)
    val_items, _ = pretokenize_split(val_ds, tokenizer, max_len=MAX_LEN)

    train_loader = DataLoader(train_items, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_items, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, pin_memory=torch.cuda.is_available())

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=model_dtype,
        device_map={"": device} if device.type == "cuda" else None,
    )
    if device.type == "cpu":
        model = model.to(device)

    # Hook upper layers for a strong yet fast residual signal
    n_layers = model.config.num_hidden_layers
    target_layers = [n_layers - 1, n_layers - 5, n_layers - 9]
    target_layers = sorted(i for i in target_layers if i >= 0)

    adapters, hooks = attach_adapters(
        model,
        layer_indices=target_layers,
        reservoir_size=RESERVOIR_SIZE,
        num_grover_qubits=NUM_GROVER_QUBITS,
        grover_iters=GROVER_ITERS,
    )

    trainable_params = sum(p.numel() for p in adapters.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters()) + trainable_params
    print(f"Layers: {target_layers} | Trainable: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.4f}%)")

    sample_batch = {k: v.to(device) for k, v in next(iter(val_loader)).items()}
    fwd_flops = measure_forward_flops(model, sample_batch)

    demo_prompts = [
        "Explain constructive and destructive interference in two sentences.",
        "What is Grover's algorithm used for?",
    ]
    print("\n--- BEFORE Fine-Tuning ---")
    for p in demo_prompts:
        print(f"Q: {p}\nA: {generate_response(model, tokenizer, p)}\n")

    optimizer = torch.optim.AdamW(adapters.parameters(), lr=LR, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and model_dtype == torch.float16))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    adapters.train()
    t0 = time.perf_counter()
    running_loss, steps = 0.0, 0

    for epoch in range(1, EPOCHS + 1):
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(enumerate(train_loader, start=1), total=len(train_loader), desc=f"Grover E{epoch}")
        for step, batch in pbar:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=model_dtype):
                out = model(**batch)
                reg = ORACLE_REG_WEIGHT * oracle_sparsity_loss(adapters).to(out.loss.dtype)
                loss = (out.loss + reg) / GRAD_ACCUM_STEPS

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(out.loss.detach().cpu())
            steps += 1

            if step % GRAD_ACCUM_STEPS == 0 or step == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(adapters.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(adapters.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 25 == 0 or step == len(train_loader):
                pbar.set_postfix(loss=f"{running_loss / steps:.4f}")

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0

    eval_metrics = evaluate_loss_ppl(model, val_loader, device, model_dtype)

    # Save lightweight adapter checkpoint + metrics JSON
    torch.save(
        {
            "model_name": MODEL_NAME,
            "layer_indices": target_layers,
            "reservoir_size": RESERVOIR_SIZE,
            "num_grover_qubits": NUM_GROVER_QUBITS,
            "grover_iters": GROVER_ITERS,
            "state_dict": adapters.state_dict(),
        },
        CKPT_PATH,
    )

    metrics = {
        "device": gpu_name,
        "dtype": str(model_dtype),
        "model_name": MODEL_NAME,
        "layer_indices": target_layers,
        "reservoir_size": RESERVOIR_SIZE,
        "num_grover_qubits": NUM_GROVER_QUBITS,
        "grover_iters": GROVER_ITERS,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / total_params, 4),
        "fwd_flops_per_batch": fwd_flops,
        "train_time_sec": train_time_sec,
        "peak_vram_gb": peak_vram_gb,
        "train_loss": round(running_loss / max(steps, 1), 4),
        **eval_metrics,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== METRICS ===")
    print(json.dumps(metrics, indent=2))

    print("\n--- AFTER Fine-Tuning ---")
    for p in demo_prompts:
        print(f"Q: {p}\nA: {generate_response(model, tokenizer, p)}\n")

    for h in hooks:
        h.remove()
    del adapters, model, optimizer, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()