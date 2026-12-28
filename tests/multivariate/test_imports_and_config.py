from dataclasses import fields

import mars_multivariate
from mars_multivariate.config import EncoderConfig, TrainingConfig


def test_public_imports_and_final_defaults():
    assert mars_multivariate.__version__ == "0.1.0"
    encoder = EncoderConfig()
    assert encoder.temporal_model == "timesnet"
    assert encoder.text_model == "Qwen/Qwen3.5-0.8B-Base"
    assert (encoder.temporal_dim, encoder.text_dim, encoder.projection_dim) == (128, 128, 256)
    assert (encoder.lora_r, encoder.lora_alpha) == (16, 32)

    training = TrainingConfig(data_dir="data", output_dir="out")
    names = {item.name for item in fields(training)}
    assert training.consistency_weight == 0.1
    assert training.contrastive_temperature == 0.07
    assert not ({"loss_type", "list_size"} & names)
    assert not any("lambda" in name or "listwise" in name for name in names)
