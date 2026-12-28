import subprocess
import sys

from mars_multivariate.cli.train_encoder import build_parser


def test_training_cli_help_is_final_path_only():
    help_text = build_parser().format_help().lower()
    assert "consistency-weight" in help_text
    assert "contrastive-temperature" in help_text
    assert "lambda" not in help_text
    assert "listwise" not in help_text
    assert "loss-type" not in help_text
    assert "list-size" not in help_text


def test_module_help_exits_without_loading_model_weights():
    completed = subprocess.run(
        [sys.executable, "-m", "mars_multivariate.cli.train_encoder", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Qwen/Qwen3.5-0.8B-Base" in completed.stdout
