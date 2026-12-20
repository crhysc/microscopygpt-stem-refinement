"""Write config_K.json for the first-proposal adapter of half K (strategy B). Usage: python write_config.py K NUM_TRAIN"""
import json
import sys
from pathlib import Path

P = Path(__file__).resolve().parents[3]
k = sys.argv[1]
config = {
    "alpaca_dataset_path": str(P / f"data/datasets/half_{k}"),
    "model_name": "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    "load_in_4bit": True,
    "num_train": int(sys.argv[2]),
    "num_val": 8,
    "num_test": 8,
    "num_epochs": 2,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 1,
    "learning_rate": 0.0001,
    "gen_batch_size": 8,
    "warmup_steps": 70,
    "lora_rank": 16,
    "lora_alpha": 16,
    "optim": "adamw_8bit",
    "lr_scheduler_type": "linear",
    "seed_val": 676767,
    "logging_steps": 25,
    "save_strategy": "epoch",
    "resume_from_checkpoint": True,
    "alpaca_prompt": "### Instruction:\n{}\n### Input:\n{}\n### Output:\n{}",
    "early_stopping": False,
    "output_dir": str(P / f"data/runs/halves/half_{k}/outputs"),
    "model_save_path": str(P / f"data/runs/halves/half_{k}/lora_model"),
    "csv_out": f"trainer_test_structures_{k}.csv",
    "weight_decay": 0.0,
    "report_to": "none",
    "finetune_vision_layers": False,
    "finetune_language_layers": True,
    "finetune_attention_modules": True,
    "finetune_mlp_modules": True,
}
(Path(__file__).parent / f"config_{k}.json").write_text(json.dumps(config, indent=4))
print("wrote", f"config_{k}.json", "with num_train", config["num_train"])
