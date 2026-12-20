"""Load the fine-tuned vision-language model and generate raw answers, with the trainer's prompt format.

The prompt is built exactly as prompt_text in atomgpt/inverse_models/inverse_vision.py builds it, and the
generation is greedy with left padding as in generate_structures there. The raw text is returned.
"""
import re

import torch

from prompts import ALPACA_PROMPT

QWEN_IMAGE_MARKER = "<|vision_start|><|image_pad|><|vision_end|>"


def make_deterministic():
    """Ask the GPU libraries for algorithms that give the same numbers in every run (STEM_DETERMINISTIC=1).

    Without this, two runs of the same greedy generation differ in more than half of the answers, because the libraries
    may choose among algorithms that round differently. CUBLAS_WORKSPACE_CONFIG must be set before the GPU is first used.
    """
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def load(adapter_path):
    import os
    if os.environ.get("STEM_DETERMINISTIC") == "1":
        make_deterministic()
    from atomgpt.inverse_models.loader import FastVisionModel
    model, processor = FastVisionModel.from_pretrained(adapter_path, load_in_4bit=True)
    FastVisionModel.for_inference(model)
    model.eval()
    if os.environ.get("STEM_DETERMINISTIC") == "1":
        make_deterministic()  # again, in case loading the model changed the settings
    print("cudnn benchmark", torch.backends.cudnn.benchmark, "cudnn deterministic", torch.backends.cudnn.deterministic,
          "deterministic algorithms", torch.are_deterministic_algorithms_enabled(), flush=True)
    return model, processor


def image_marker(processor):
    if processor.image_token == "<|image_pad|>":
        return QWEN_IMAGE_MARKER
    return processor.image_token


def prompt_text(processor, record):
    return image_marker(processor) + "\n" + ALPACA_PROMPT.format(record["instruction"], record["input"], "")


def atoms_named(text):
    """A number that grows with the length of the answer to expect: the atoms of the previous structure, or of the formula."""
    if "Previous structure:" in text:  # a correction: the answer has about as many atoms as the previous structure
        return text.split("Previous structure:")[1].split("Forward simulation report:")[0].strip().count("\n") - 1
    words = [word.strip(".,") for word in text.split("\n")[0].split()]
    formulas = [word for word in words if re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", word)]
    if not formulas:
        return 0
    return sum(int(n or 1) for _, n in re.findall(r"([A-Z][a-z]?)(\d*)", max(formulas, key=len)))


def generate(records, model, processor, max_new_tokens, batch_size=8, progress=True, temperature=None, top_p=0.95, seed=0):
    """One raw answer per record (dicts with instruction, input and image), in the order given.

    Without a temperature the generation is greedy. With a temperature the answers are sampled (nucleus sampling with
    top_p, no top_k limit); the random number generator is set from `seed` and the number of the batch before each
    batch, so that the same records, batch size and seed give the same answers.
    """
    # Records with long answers (many atoms) share batches, because a batch runs until its longest answer ends.
    order = sorted(range(len(records)), key=lambda i: (-atoms_named(records[i]["input"]), -len(records[i]["input"])))
    answers = [None] * len(records)
    dtype = model.get_input_embeddings().weight.dtype
    for start in range(0, len(order), batch_size):
        chunk = [records[i] for i in order[start:start + batch_size]]
        texts = [prompt_text(processor, record) for record in chunk]
        side = processor.tokenizer.padding_side
        processor.tokenizer.padding_side = "left"
        inputs = processor(text=texts, images=[[record["image"]] for record in chunk], padding=True, return_tensors="pt")
        processor.tokenizer.padding_side = side
        inputs.pop("token_type_ids", None)
        inputs = inputs.to(model.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
        with torch.no_grad():
            if temperature is None:
                outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
            else:
                torch.manual_seed(1000003 * int(seed) + start // batch_size)
                outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=float(temperature),
                                         top_p=float(top_p), top_k=0, use_cache=True)
        decoded = processor.tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, answer in zip(order[start:start + batch_size], decoded):
            answers[i] = answer
        if progress:
            print(f"generated {min(start + batch_size, len(order))} of {len(order)}", flush=True)
    return answers


def max_new_tokens_from(processor, outputs, margin=25):
    ids = processor.tokenizer(list(outputs), add_special_tokens=False)["input_ids"]
    return margin + max(len(x) for x in ids)
