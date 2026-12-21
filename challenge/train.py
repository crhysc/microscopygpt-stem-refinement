"""Run the existing trainer (atomgpt.inverse_models.inverse_vision) with two changes.

Usage: python train.py --config_name config.json     (the same options as the trainer)

1. The loss is taken on the answer only. The trainer's collator takes the loss on all of the text. A correction example
   has a long prompt (the previous structure and the tool's report), so here the prompt tokens are left out of the loss.
   If the tokens of a prompt do not line up with the start of the full text, that record keeps the trainer's behavior.

2. Early stopping watches the mean absolute error on lattice parameter a on the test split of the challenge. The
   trainer's CcrmsdEarlyStopping (atomgpt/inverse_models/callbacks.py) is reused: only its check is replaced. At a check
   the model writes first proposals for the test pictures and, when STEM_CHECK_ROUNDS is above 0, that many rounds of
   correction with the forward modeling tool follow; the error after the last round is the score. The patience, the
   saving of the best adapter, and state.json work as in the trainer (in state.json the score is stored under the
   trainer's name "ccrmsd"; the errors per round are stored next to it). The test answers are used for this score only.

Environment variables: STEM_CHECK_ROUNDS (default 0), STEM_CHECK_BATCH (default 16), STEM_CHECK_PROCESSES (default 16),
STEM_CHECK_SPLIT (default test).

3. With STEM_DETERMINISTIC=1 the GPU libraries are asked for deterministic algorithms (vlm.make_deterministic), before the
   model is loaded and again after it, so that two training runs with the same configuration take the same steps.
"""
import os
import time
from multiprocessing import Pool

import atomgpt.inverse_models.callbacks as callbacks
import atomgpt.inverse_models.inverse_vision as iv

POOL = None


class AnswerOnlyCollator(iv.AlpacaImageCollator):
    seen = 0
    unaligned = 0

    def __call__(self, records):
        batch = super().__call__(records)
        try:
            self.mask_prompts(batch, records)
        except Exception as error:  # the trainer's behavior (loss on all of the text) is kept for this batch
            AnswerOnlyCollator.unaligned += len(records)
            if AnswerOnlyCollator.unaligned <= 20:
                print("the prompt could not be left out of the loss:", repr(error), flush=True)
        return batch

    def mask_prompts(self, batch, records):
        prompts = [iv.prompt_text(self.processor, self.config, record) for record in records]
        prompt_ids = self.processor(text=prompts, images=[[record["image"]] for record in records], padding=False)["input_ids"]
        for row, ids in enumerate(prompt_ids):
            ids = [int(x) for x in ids]
            start = int(batch["attention_mask"][row].argmax())
            AnswerOnlyCollator.seen += 1
            if batch["input_ids"][row, start:start + len(ids)].tolist() == ids:
                batch["labels"][row, :start + len(ids)] = -100
            else:
                AnswerOnlyCollator.unaligned += 1
                if AnswerOnlyCollator.unaligned <= 5:
                    print("prompt tokens do not line up for record", records[row].get("id"), flush=True)
        if AnswerOnlyCollator.seen <= len(records):
            kept = (batch["labels"] != -100).sum(dim=1).tolist()
            print("first batch: tokens per record", batch["input_ids"].shape[1], "tokens in the loss", kept, flush=True)
            print("text in the loss of the first record:",
                  repr(self.processor.tokenizer.decode(batch["input_ids"][0][batch["labels"][0] != -100])), flush=True)


class TestMaeEarlyStopping(callbacks.CcrmsdEarlyStopping):
    """The trainer's early stopping with the test error on lattice parameter a as the score."""

    def check(self, model, state, control):
        import refine
        import vlm
        step = state.global_step
        if self.checks and step <= self.checks[-1]["step"]:
            return
        t_start = time.time()
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        iv.FastVisionModel.for_inference(model)
        try:
            if not hasattr(self, "split"):
                limit = os.environ.get("STEM_CHECK_LIMIT")
                self.split = refine.load_split(os.environ.get("STEM_CHECK_SPLIT", "test"), int(limit) if limit else None)
                self.limit = vlm.max_new_tokens_from(self.tokenizer, refine.training_outputs())
            meta, images, pictures = self.split
            rounds = int(os.environ.get("STEM_CHECK_ROUNDS", "0"))
            scores = refine.run_loop(model, self.tokenizer, meta, images, pictures, POOL, self.limit, rounds,
                                     int(os.environ.get("STEM_CHECK_BATCH", "16")),
                                     out_dir=os.path.join(self.folder, f"step_{step:07d}"))
        except Exception:
            import traceback
            print("THE EARLY STOPPING CHECK FAILED; training goes on without it at this step.", flush=True)
            traceback.print_exc()
            self.record_check(step, None, None, check_start=t_start, check_stop=time.time())
            self.save_state()
            return
        finally:
            iv.FastVisionModel.for_training(model)
            gc.collect()
            torch.cuda.empty_cache()
        last = scores[-1]
        valid_fraction = 1 - last["unreadable"] / last["n"]
        value = last["a"] if valid_fraction >= self.config.early_stopping_min_valid_fraction else None
        result = self.record_check(step, value, valid_fraction, check_start=t_start, check_stop=time.time())
        self.checks[-1]["mae_a_per_round"] = [s["a"] for s in scores]
        self.checks[-1]["epoch"] = state.epoch
        if result == "improved":
            model.save_pretrained(self.best_model_dir)
        self.save_state()
        print(f"Early stopping check at step {step} (epoch {state.epoch:.2f}): test MAE on a per round "
              f"{[round(s['a'], 4) for s in scores]} ({result}); best so far {self.best_ccrmsd} at step {self.best_step}; "
              f"checks without improvement {self.checks_without_improvement} of {self.config.early_stopping_patience}", flush=True)
        if self.out_of_patience():
            print("Early stopping: out of patience, training stops here.", flush=True)
            control.should_training_stop = True


iv.AlpacaImageCollator = AnswerOnlyCollator
iv.CcrmsdEarlyStopping = TestMaeEarlyStopping

if __name__ == "__main__":
    # the tool's worker processes are started before the model is loaded, so that they stay small
    POOL = Pool(int(os.environ.get("STEM_CHECK_PROCESSES", "16")))
    if os.environ.get("STEM_DETERMINISTIC") == "1":
        import torch
        import vlm
        vlm.make_deterministic()
        load_model = iv.get_model

        def get_model_deterministic(*args, **kwargs):
            result = load_model(*args, **kwargs)
            vlm.make_deterministic()  # again, in case loading the model changed the settings
            print("training with deterministic GPU algorithms: cudnn benchmark", torch.backends.cudnn.benchmark,
                  "cudnn deterministic", torch.backends.cudnn.deterministic,
                  "deterministic algorithms", torch.are_deterministic_algorithms_enabled(), flush=True)
            return result

        iv.get_model = get_model_deterministic
    iv.main()
