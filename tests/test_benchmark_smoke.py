import json

import torch

from zgng.benchmarks import BenchmarkConfig, train_single


def test_short_zgng_joint_benchmark_run(tmp_path):
    config = BenchmarkConfig(
        task="xor",
        hidden_sizes=[3],
        num_primes=3,
        epochs=2,
        eval_every=1,
        seeds=[0],
        methods=["zgng_joint"],
        fisher_method="exact",
        checkpoint=False,
        permutation_tests=False,
        weight_lr=0.02,
        meta_lr=0.01,
    )
    result = train_single("zgng_joint", 0, config, tmp_path)
    assert result["final_metrics"]["train_accuracy"] >= 0
    assert result["parameter_count"] > 0
    assert len(result["history"]) == 3
    assert "gates" in result["analysis"]
    gates = torch.tensor(result["analysis"]["gates"][0])
    assert torch.isfinite(gates).all()
    assert (tmp_path / result["run_id"] / "result.json").exists()
    with (tmp_path / result["run_id"] / "metrics.jsonl").open() as handle:
        assert len(handle.readlines()) == 3


def test_short_adam_benchmark_run(tmp_path):
    config = BenchmarkConfig(
        task="xor",
        hidden_sizes=[3],
        epochs=1,
        eval_every=1,
        seeds=[0],
        methods=["adam"],
        checkpoint=False,
    )
    result = train_single("adam", 0, config, tmp_path)
    assert result["trainable_meta_parameter_count"] == 0
    assert json.loads((tmp_path / result["run_id"] / "result.json").read_text())["method"] == "adam"


def test_ngd_uses_zero_gate_lambda_and_top_eigenvalues(tmp_path):
    from zgng.benchmarks import build_optimizers
    from zgng.models import PlainMLP

    config = BenchmarkConfig(
        task="prime_factor_features",
        probe_target="xor23",
        hidden_sizes=[10],
        epochs=2,
        eval_every=2,
        seeds=[0],
        methods=["ngd"],
        lambda_gate=0.25,
        eps=1e-3,
        checkpoint=False,
    )
    model = PlainMLP(7, [10], 2)
    main_opt, _, _, _ = build_optimizers(model, "ngd", config)
    assert main_opt.param_groups[0]["lambda_gate"] == 0.0

    result = train_single("ngd", 0, config, tmp_path)
    eigs = result["analysis"]["fisher_eigenvalues"]
    largest = result["analysis"]["fisher_summary"]["largest_eigenvalue"]
    assert len(eigs) == 64
    assert abs(eigs[-1] - largest) < 1e-5


def test_sequential_benchmark_smoke(tmp_path):
    from zgng.benchmarks import run_sequential_benchmarks

    config = BenchmarkConfig(
        task="sequential_boolean",
        hidden_sizes=[4],
        num_primes=3,
        epochs=2,
        seeds=[0],
        methods=["adam", "ngd", "zgng_normalized"],
        checkpoint=False,
    )
    out = run_sequential_benchmarks(config, tmp_path)
    assert set(out["summary"].keys()) == {"adam", "ngd", "zgng_normalized"}
    for entry in out["summary"].values():
        assert -1.0 <= entry["forgetting_mean"] <= 1.0
