"""Write config.json for the run mixed_v1. Usage: python write_config.py NUM_TRAIN START_CHECKPOINT"""
import json
import sys
from pathlib import Path

P = Path(__file__).resolve().parents[3]
config = {
    "alpaca_dataset_path": str(P / "data/datasets/mixed_v1"),
    "model_name": sys.argv[2],
    "load_in_4bit": True,
    "num_train": int(sys.argv[1]),
    "num_val": 8,
    "num_test": 8,
    "num_epochs": 2,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 2,
    "learning_rate": 0.0001,
    "gen_batch_size": 8,
    "warmup_steps": 100,
    "lora_rank": 16,
    "lora_alpha": 16,
    "optim": "adamw_8bit",
    "lr_scheduler_type": "linear",
    "seed_val": 676767,
    "logging_steps": 25,
    "save_strategy": "steps",
    "save_steps": 500,
    "resume_from_checkpoint": True,
    "alpaca_prompt": "### Instruction:\n{}\n### Input:\n{}\n### Output:\n{}",
    "early_stopping": True,
    "early_stopping_strategy": "steps",
    "early_stopping_steps": 500,
    "early_stopping_patience": 6,
    "early_stopping_min_delta": 0.0,
    "early_stopping_min_valid_fraction": 0.8,
    "output_dir": str(P / "data/runs/mixed_v1/outputs"),
    "model_save_path": str(P / "data/runs/mixed_v1/lora_model"),
    "csv_out": "trainer_test_structures.csv",
    "weight_decay": 0.0,
    "report_to": "none",
    "finetune_vision_layers": False,
    "finetune_language_layers": True,
    "finetune_attention_modules": True,
    "finetune_mlp_modules": True,
}
(Path(__file__).parent / "config.json").write_text(json.dumps(config, indent=4))
(Path(__file__).parent / "start_checkpoint.txt").write_text(sys.argv[2] + "\n")
print("wrote config.json with num_train", config["num_train"], "starting from", sys.argv[2])
