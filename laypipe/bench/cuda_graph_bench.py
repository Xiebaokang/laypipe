"""3-seed shuffled interleaved CUDA Graph benchmark harness with Bootstrap 95% CI & cold-L2 flush."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class VariantTimingSummary:
    """Statistical summary of a single kernel variant across all seeds & trials."""

    name: str
    median_us: float
    mean_us: float
    std_us: float
    ci95_low_us: float
    ci95_high_us: float
    per_seed_medians_us: tuple[float, ...]
    num_samples: int
    used_cuda_graph: bool
    graph_iters: int
    flushed_l2: bool


@dataclass(frozen=True, slots=True)
class PairedSpeedupSummary:
    """Paired bootstrap 95% CI of (baseline_us / candidate_us) across interleaved trials."""

    baseline_name: str
    candidate_name: str
    ratio_median: float
    ratio_ci95_low: float
    ratio_ci95_high: float
    significant_faster: bool
    significant_slower: bool


@dataclass(frozen=True, slots=True)
class InterleavedBenchReport:
    """Complete multi-seed interleaved benchmark report with paired 95% CIs."""

    bench_name: str
    device_name: str
    seeds: tuple[int, ...]
    trials_per_seed: int
    n_bootstrap: int
    variants: dict[str, VariantTimingSummary]
    paired_vs_baseline: dict[str, PairedSpeedupSummary]

    def to_dict(self) -> dict:
        return {
            "bench_name": self.bench_name,
            "device_name": self.device_name,
            "seeds": list(self.seeds),
            "trials_per_seed": self.trials_per_seed,
            "n_bootstrap": self.n_bootstrap,
            "variants": {k: asdict(v) for k, v in self.variants.items()},
            "paired_vs_baseline": {k: asdict(v) for k, v in self.paired_vs_baseline.items()},
        }


def bootstrap_median_ci(
    samples: Sequence[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Return (median, ci95_low, ci95_high) via vectorized bootstrap resampling."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("samples must be non-empty")
    med = float(np.median(arr))
    if arr.size == 1:
        return med, med, med
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_bootstrap, arr.size))
    boot_meds = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(boot_meds, [2.5, 97.5])
    return med, float(lo), float(hi)


def bootstrap_paired_ratio_ci(
    baseline_samples: Sequence[float],
    candidate_samples: Sequence[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Return (median_ratio, ci95_low, ci95_high) of paired (baseline / candidate)."""
    base = np.asarray(baseline_samples, dtype=np.float64)
    cand = np.asarray(candidate_samples, dtype=np.float64)
    if base.shape != cand.shape or base.size == 0:
        raise ValueError("Paired baseline & candidate samples must share non-empty shape")
    ratios = base / np.maximum(1e-12, cand)
    med = float(np.median(ratios))
    if ratios.size == 1:
        return med, med, med
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, ratios.size, size=(n_bootstrap, ratios.size))
    boot_meds = np.median(ratios[idx], axis=1)
    lo, hi = np.percentile(boot_meds, [2.5, 97.5])
    return med, float(lo), float(hi)


class L2Flusher:
    """Allocates a buffer exceeding H100's 50 MiB L2 cache to force cold-L2 reads."""

    def __init__(self, size_mib: int = 128, device: str = "cuda") -> None:
        num_elems = (size_mib * 1024 * 1024) // 4
        self._buf = torch.empty(num_elems, dtype=torch.int32, device=device)

    def flush(self, stream: torch.cuda.Stream | None = None) -> None:
        if stream is not None:
            with torch.cuda.stream(stream):
                self._buf.zero_()
        else:
            self._buf.zero_()


def _build_replay_runner(
    fn: Callable[[], object],
    *,
    use_cuda_graph: bool,
    graph_iters: int,
    warmup_iters: int,
    stream: torch.cuda.Stream,
) -> tuple[Callable[[], None], bool, int]:
    """Capture a CUDA Graph of `graph_iters` calls when supported; else return direct runner."""
    with torch.cuda.stream(stream):
        for _ in range(max(1, warmup_iters)):
            fn()
    stream.synchronize()

    if not use_cuda_graph:
        iters = max(1, graph_iters)

        def _direct_run() -> None:
            for _ in range(iters):
                fn()

        return _direct_run, False, iters

    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(max(1, graph_iters)):
                fn()
        stream.synchronize()
        # Verify one replay cleanly before timing
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        return graph.replay, True, max(1, graph_iters)
    except Exception:
        iters = max(1, graph_iters)

        def _fallback_run() -> None:
            for _ in range(iters):
                fn()

        return _fallback_run, False, iters


def run_interleaved_cuda_graph_benchmark(
    bench_name: str,
    variants: Mapping[str, Callable[[], object]],
    *,
    baseline_name: str | None = None,
    seeds: tuple[int, ...] = (101, 202, 303),
    trials_per_seed: int = 12,
    graph_iters: int = 5,
    warmup_iters: int = 5,
    use_cuda_graph: bool = True,
    flush_l2: bool = True,
    l2_flush_mib: int = 128,
    n_bootstrap: int = 1000,
) -> InterleavedBenchReport:
    """Benchmark multiple kernel variants via 3-seed shuffled interleaved CUDA Graph replay.

    Args:
        bench_name: Human-readable benchmark name.
        variants: Mapping from variant label to a zero-arg callable launching the kernel
            (ideally pre-allocated buffers so CUDA Graph capture succeeds cleanly).
        baseline_name: Variant label for paired speedup ratios (defaults to first key).
        seeds: Independent random seeds governing trial shuffling order.
        trials_per_seed: Number of interleaved timed trials per seed.
        graph_iters: Kernel launches captured inside each CUDA Graph replay (1 when flush_l2=True
            for strict cold-L2 per launch, or >1 for amortized steady-state kernel timing).
        flush_l2: If True, flushes L2 cache before each timed trial.
    """
    if not variants:
        raise ValueError("variants must be non-empty")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for CUDA Graph benchmarking")

    device_name = torch.cuda.get_device_name(torch.cuda.current_device())
    stream = torch.cuda.Stream()
    flusher = L2Flusher(size_mib=l2_flush_mib) if flush_l2 else None

    runners: dict[str, tuple[Callable[[], None], bool, int]] = {}
    effective_iters = 1 if (flush_l2 and graph_iters == 1) else max(1, graph_iters)
    for name, fn in variants.items():
        runners[name] = _build_replay_runner(
            fn,
            use_cuda_graph=use_cuda_graph,
            graph_iters=effective_iters,
            warmup_iters=warmup_iters,
            stream=stream,
        )

    names = list(variants.keys())
    per_variant_all: dict[str, list[float]] = {k: [] for k in names}
    per_variant_by_seed: dict[str, list[list[float]]] = {k: [] for k in names}

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    for seed in seeds:
        rng = np.random.default_rng(seed)
        seed_bucket: dict[str, list[float]] = {k: [] for k in names}
        for _ in range(trials_per_seed):
            order = list(names)
            rng.shuffle(order)
            for name in order:
                run_fn, _, n_it = runners[name]
                if flusher is not None:
                    flusher.flush(stream=stream)
                with torch.cuda.stream(stream):
                    start_ev.record(stream)
                    run_fn()
                    end_ev.record(stream)
                end_ev.synchronize()
                elapsed_us = (start_ev.elapsed_time(end_ev) * 1000.0) / float(n_it)
                seed_bucket[name].append(elapsed_us)
                per_variant_all[name].append(elapsed_us)
        for name in names:
            per_variant_by_seed[name].append(seed_bucket[name])

    summaries: dict[str, VariantTimingSummary] = {}
    for name in names:
        samples = per_variant_all[name]
        med, lo, hi = bootstrap_median_ci(samples, n_bootstrap=n_bootstrap, seed=2026)
        seed_meds = tuple(float(np.median(sb)) for sb in per_variant_by_seed[name])
        _, used_graph, n_it = runners[name]
        summaries[name] = VariantTimingSummary(
            name=name,
            median_us=med,
            mean_us=float(np.mean(samples)),
            std_us=float(np.std(samples)),
            ci95_low_us=lo,
            ci95_high_us=hi,
            per_seed_medians_us=seed_meds,
            num_samples=len(samples),
            used_cuda_graph=used_graph,
            graph_iters=n_it,
            flushed_l2=flush_l2,
        )

    base_key = baseline_name if (baseline_name is not None and baseline_name in variants) else names[0]
    paired: dict[str, PairedSpeedupSummary] = {}
    for name in names:
        if name == base_key:
            paired[name] = PairedSpeedupSummary(
                baseline_name=base_key,
                candidate_name=name,
                ratio_median=1.0,
                ratio_ci95_low=1.0,
                ratio_ci95_high=1.0,
                significant_faster=False,
                significant_slower=False,
            )
            continue
        rmed, rlo, rhi = bootstrap_paired_ratio_ci(
            per_variant_all[base_key],
            per_variant_all[name],
            n_bootstrap=n_bootstrap,
            seed=2026,
        )
        paired[name] = PairedSpeedupSummary(
            baseline_name=base_key,
            candidate_name=name,
            ratio_median=rmed,
            ratio_ci95_low=rlo,
            ratio_ci95_high=rhi,
            significant_faster=(rlo > 1.0),
            significant_slower=(rhi < 1.0),
        )

    return InterleavedBenchReport(
        bench_name=bench_name,
        device_name=device_name,
        seeds=tuple(seeds),
        trials_per_seed=trials_per_seed,
        n_bootstrap=n_bootstrap,
        variants=summaries,
        paired_vs_baseline=paired,
    )
