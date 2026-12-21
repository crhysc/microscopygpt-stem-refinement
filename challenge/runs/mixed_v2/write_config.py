"""Write config.json for the run mixed_v2. Usage: python write_config.py NUM_TRAIN START_ADAPTER [BATCH_SIZE] [EPOCHS]

With the environment variable STEM_RUN_NAME=NAME the dataset data/datasets/NAME is used, the run folder is
data/runs/NAME, and the file config_NAME.json is written (for example the run mixed_measured, which has the lattice
measured from the image alone in its texts but no correction examples made from the model's own proposals).

The run continues from the best weights so far (START_ADAPTER) on the dataset mixed_v2: first-proposal examples with the
lattice measured from the image alone in the input (strategy C), the correction examples made from wrong copies of the
labels with the measured lattice in the report, and correction examples made from the first proposals of adapters that
did not train on the same records (strategy B). There is no check inside the training process: every saved checkpoint
gets a fresh inference job (challenge/runs/mixed_v2/watch_checkpoints.sh).
"""
import json
import os
import sys
from pathlib import Path

P = Path(__file__).resolve().parents[3]
batch = int(sys.argv[3]) if len(sys.argv) > 3 else 8
name = os.environ.get("STEM_RUN_NAME", "mixed_v2")
config = {
    "alpaca_dataset_path": str(P / "data/datasets" / name),
    "model_name": sys.argv[2],
    "load_in_4bit": True,
    "num_train": int(sys.argv[1]),
    "num_val": 8,
    "num_test": 8,
    "num_epochs": int(sys.argv[4]) if len(sys.argv) > 4 else 1,
    "per_device_train_batch_size": batch,
    "gradient_accumulation_steps": 1,
    "learning_rate": 0.0001,
    "gen_batch_size": 8,
    "warmup_steps": 50,
    "lora_rank": 16,
    "lora_alpha": 16,
    "optim": "adamw_8bit",
    "lr_scheduler_type": "linear",
    "seed_val": 676767,
    "logging_steps": 25,
    "save_strategy": "steps",
    "save_steps": int(os.environ.get("STEM_SAVE_STEPS", "250")),
    "resume_from_checkpoint": True,
    # with STEM_EXACT_INPUT=1 the text is the dataset question (and what is appended to it), a line break, and the answer
    "alpaca_prompt": "{}{}\n{}" if os.environ.get("STEM_EXACT_INPUT") == "1" else "### Instruction:\n{}\n### Input:\n{}\n### Output:\n{}",
    "early_stopping": False,
    "output_dir": str(P / "data/runs" / name / "outputs"),
    "model_save_path": str(P / "data/runs" / name / "lora_model"),
    "csv_out": "trainer_test_structures.csv",
    "weight_decay": 0.0,
    "report_to": "none",
    "finetune_vision_layers": False,
    "finetune_language_layers": True,
    "finetune_attention_modules": True,
    "finetune_mlp_modules": True,
}
target = "config.json" if name == "mixed_v2" else f"config_{name}.json"
(Path(__file__).parent / target).write_text(json.dumps(config, indent=4))
print("wrote", target, "with num_train", config["num_train"], "batch size", batch, "starting from", sys.argv[2])
