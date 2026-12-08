from zgng.benchmarks import BenchmarkConfig, train_single
from zgng.visualization import generate_dashboard, write_all_static_figures


def test_dashboard_generation(tmp_path):
    config = BenchmarkConfig(
        task="xor",
        hidden_sizes=[3],
        num_primes=3,
        epochs=1,
        eval_every=1,
        seeds=[0],
        methods=["zgng_joint"],
        checkpoint=False,
    )
    train_single("zgng_joint", 0, config, tmp_path)
    figures = write_all_static_figures(tmp_path, tmp_path / "figures")
    assert figures
    dashboard = generate_dashboard(tmp_path, tmp_path / "dashboard.html")
    text = dashboard.read_text()
    assert "ZGNG research dashboard" in text
    assert "zgng_joint" in text
