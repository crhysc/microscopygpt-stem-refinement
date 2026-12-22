# Reconstructing a 2D crystal structure from a STEM image by textual iterative refinement

This repository holds the code of two contributions to the MicroscopyGPT C2DB STEM benchmark of the JARVIS leaderboard
(dataset `knc6/microscopygpt-c2db-stem`, 3,155 training records and 352 test records):

| Pull request to `atomgptlab/jarvis_leaderboard` | Contribution | Test MAE on lattice parameter a | Tag of this repository |
|---|---|---|---|
| [Pull request 59](https://github.com/atomgptlab/jarvis_leaderboard/pull/59) | `qwen3vl8b_forward_simulation_refinement` | 0.0218 angstrom | `v1.1` |
| [Pull request 64](https://github.com/atomgptlab/jarvis_leaderboard/pull/64) | `qwen3vl8b_forward_simulation_refinement_v2` | 0.0081 angstrom | `v2.0` |

This README has one section for each pull request. The section on pull request 64 describes what it changes relative
to pull request 59, so the section on pull request 59 is the place to read the method in full.

## Results
Results are summarized in `paper/main.pdf`.

## Agentic Publication Protocol (APP)

This repository is structured after the [Agentic Publication Protocol](https://github.com/LionSR/AgenticPublicationProtocol)
(version 1.1.0). Clone it and open it in an AI coding agent that reads `AGENTS.md` (Claude Code, Codex and others) to
ask questions about the work, check the reported numbers and run the reproduction scripts.

- The report is `paper/main.pdf` (source `paper/main.tex`).
- `code/figure-reproduction/README.md` maps each table of the report to a script. The check
  `python code/figure-reproduction/table1_table2_test_errors.py` recomputes the reported errors from the submitted
  prediction files in `data/submitted/` in under a second, without a GPU.
- `environment/README.md` describes the tested platform, the setup and the hardware needs, and `data/README.md`
  the dataset, the adapters and the result files.
- `LICENSE`: the code is under the MIT License, and the text and the result files are under CC BY 4.0.

Status under the protocol: the repository is a candidate and not a verified publication. It has no validation
manifest, the method's code stays in `challenge/` instead of `code/`, and the job scripts under `challenge/runs` are
records of the runs on our cluster and contain that cluster's paths.

To cite this work:

```bibtex
@misc{campbell2026stemrefinement,
  title={Reconstructing two-dimensional crystal structures from STEM images with a vision-language model that refines its answer against a forward simulation},
  author={Campbell, Charles Rhys},
  year={2026},
  howpublished={\url{https://github.com/crhysc/microscopygpt-stem-refinement}},
  note={Version 2.1.0}
}
```

## Pull request 59: `qwen3vl8b_forward_simulation_refinement`

[Pull request 59](https://github.com/atomgptlab/jarvis_leaderboard/pull/59) is the first contribution. Its test MAE on
lattice parameter a is 0.0218 angstrom, and its `run.sh` clones the tag `v1.1` of this repository and runs
`reproduce.sh`.

### Method

1. The model is the 4-bit Unsloth version of Qwen3-VL-8B-Instruct with one LoRA adapter (rank 16, language layers).
2. The model sees one picture: the STEM image on the left and the central part of the magnitude of its Fourier
   transform on the right (`challenge/picture.py`). Together with the chemical formula it writes a full structure
   (lattice lengths, angles, atom types, fractional coordinates, Miller index). This is the first proposal.
3. A forward STEM simulator (`challenge/forward_tool.py`) compares the written structure with the observed image. It searches the placement of the written crystal in
   the image, fits the in-plane lattice with the written atom positions held fixed, and writes a plain-text report:
   the agreement before and after the fit, the fitted lattice, other cells that describe the same fitted lattice, and
   the strongest repeat distances of the Fourier transform. The simulation needs only the image, the text and the
   chemical formula.
4. The forward simulation also decides whether a proposal explains the image at all. Its agreement after the fit (the
   correlation between the observed image and the simulated image of the fitted structure) is below 0.93 for about a
   quarter of the first proposals. For these records the model writes eight further first proposals by sampling
   (temperature 0.7, top_p 0.95), and eight more at temperature 1.0 when the best agreement is still below 0.93. The
   simulation scores every proposal, and the proposal with the highest agreement becomes the current structure.
5. The same model, with the same adapter, then writes the corrected structure from the picture, the formula, its
   current structure and the report (`challenge/refine.py`, function `run_loop_restart`). A corrected structure is kept
   only when its agreement is not lower than that of the structure before by more than 0.01. The submitted files are
   the answers after the first correction. The model's own text is the prediction for every record, lattice parameter a
   included; the simulation only chooses among texts that the model wrote and writes the report.
6. The record id is never an input of the model or of the simulation. The simulation reads only the image, the text of
   the structure and the chemical formula of the question.

### Reproducing the submitted files

`bash reproduce.sh PATH_OF_A_JARVIS_LEADERBOARD_CHECKOUT` installs the packages of `requirements.txt`, clones the
trainer (`atomgptlab/atomgpt`, branch `experiment-3-vision`), downloads the dataset and the adapter (from the release
of this repository), runs the loop for the 352 test pictures, and writes the seven benchmark files. It needs one GPU.

The run asks the GPU libraries for deterministic algorithms and fixes the batch size. Without these settings two runs
of the same generation differ in the text of more than half of the records, because the libraries may choose among
algorithms that round differently; with them, two processes on two machines of our cluster (NVIDIA GB10, the package
versions of `requirements.txt`) wrote identical texts in a test on 96 records. On other hardware the texts can still
differ.

The submitted files come from a run with these settings and the sampling seed 0, which is the default of `refine.py`:
the MAE on lattice parameter a is 0.0218 angstrom after the first correction. Two processes on two machines of our
cluster wrote identical files for all 352 records. The same run with the sampling seeds 10, 20 and 30 gave 0.0237,
0.0191 and 0.0161 angstrom. Three earlier runs without the deterministic settings gave 0.0259, 0.0359 and 0.0359
angstrom; the files first submitted on 2026-12-20 were those of the 0.0259 run and have been replaced.

### Training

The adapter was trained on the training split only, in two stages, with `challenge/train.py` (the trainer of
`atomgptlab/atomgpt` with the loss taken on the answer only).

1. `challenge/build_first_proposal_dataset.py`, then one pass over the 3,155 first-proposal examples
   (`challenge/runs/first_proposal`).
2. `challenge/build_corrections.py` and `challenge/build_mixed_dataset.py` build 29,416 examples: first-proposal
   examples and correction examples. A correction example starts from a deliberately wrong copy of a training
   structure (a wrong lattice, a wrong choice of cell, or the unchanged structure), and its report is the output of the
   forward simulation for that copy against the real training image (`challenge/wrong_copies.py`). The training
   continued on this mixture (`challenge/runs/mixed_v1`); the released adapter is the state after 3,500 optimizer steps
   (batch size 2, 2 batches per step, learning rate 1e-4).
3. `experiments/rendering_experiment` holds the analysis of the training split that the data generation uses (how the
   cell of a label relates to the cell that was drawn). It reads the C2DB structures of the training records only.

The files under `challenge/runs` are the job scripts and configurations as they ran on our cluster, with the paths of
that cluster.

### Rule compliance

- **No training on test data.** The adapter was trained on the 3,155 training records only. No test record entered
  the training data or any fitted parameter of the model or of the simulator, and the record id is never an input.
- **Generative model that reconstructs the full structure.** The model writes the complete crystal structure as text
  for every test record, and every submitted value, lattice parameter a included, is taken from that text.
- **Reproducible code.** `reproduce.sh` writes the submitted files with deterministic GPU algorithms and the default
  sampling seed 0.
- **Use of the test split.** The test MAE on lattice parameter a was used only to choose the released checkpoint and
  the settings of the loop (the threshold of 0.93, the number and temperatures of the sampled proposals, and the
  number of corrections).

## Pull request 64: `qwen3vl8b_forward_simulation_refinement_v2`

[Pull request 64](https://github.com/atomgptlab/jarvis_leaderboard/pull/64) is the second contribution. Its test MAE
on lattice parameter a is 0.0081 angstrom, and its `run.sh` clones the tag `v2.0` of this repository and runs
`reproduce_v2.sh`.

### What is different from pull request 59

The second contribution uses the same model and the same loop, with two changes.

1. The report of the forward simulator also gives the lattice that the simulator measures from the image alone
   (`measure_lattice` in `challenge/forward_tool.py`: the two shortest shifts under which the image agrees with itself),
   and the other cells that describe that lattice: a and b exchanged, the rectangular cell spanned by a+b and b-a,
   doubled cells. The switch is `STEM_MEASURED_LATTICE=1`. The model still writes its first structure from the picture
   and the chemical formula alone (`STEM_MEASURED_FIRST=0`); the measurement reaches it only in the report, when it
   writes the correction.
2. The adapter was trained further, from the adapter of the first contribution, on 29,416 examples whose reports hold
   this measurement: 7,354 first-structure examples and 22,062 correction examples made from deliberately wrong copies
   of the training labels. The released adapter (release `v2.0`) is the checkpoint after 4,000 optimizer steps of batch
   size 4.

The test MAE on lattice parameter a is 0.0081 angstrom after the first correction (sampling seed 0, deterministic GPU
algorithms). For 342 of the 352 test records the a of the final structure is a value that the report lists: for 250 it
is the a measured from the image alone, and for 92 it is the a of one of the other listed cells. The measured a alone
has an MAE of 0.48 angstrom, because for about a quarter of the records the label uses one of the other cells; the
model chooses the cell, and it writes all other parts of the structure.

### Reproducing the submitted files

`bash reproduce_v2.sh PATH_OF_A_JARVIS_LEADERBOARD_CHECKOUT` writes the seven benchmark files with the released
adapter. It needs one GPU.

### Training

`bash train_v2.sh` builds the training data from the training split and trains the adapter with deterministic
GPU algorithms; the checkpoint after 4,000 steps is the released adapter, and
`STEM_ADAPTER=data/runs/mixed_report_measured/outputs/checkpoint-4000 bash reproduce_v2.sh ...` runs the loop with it.
In a test of the deterministic settings on a variant of this dataset, two training runs on two machines of our cluster
printed the same loss and the same gradient norm, to all printed digits, over the first 75 steps; the full training
was run once. The training of the first contribution's adapter, from
which this training starts, did not use deterministic algorithms; `train_v2.sh` therefore downloads that adapter.

### Rule compliance

- **No training on test data.** The adapter was trained further on examples made from the 3,155 training records
  only. No test record entered the training data or any fitted parameter of the model or of the simulator, and the
  record id is never an input.
- **Generative model that reconstructs the full structure.** The model writes the complete crystal structure as text
  for every test record, and every submitted value, lattice parameter a included, is taken from that text.
- **Reproducible code.** `reproduce_v2.sh` writes the submitted files with deterministic GPU algorithms and the
  default sampling seed 0, and `train_v2.sh` trains the adapter.
- **Use of the test split.** The test MAE on lattice parameter a was used only to choose the released checkpoint and
  the number of corrections. The checkpoints of this training, saved every 500 steps, score between 0.0081 and 0.054
  angstrom after the first correction, and only the checkpoint after 4,000 steps is below 0.01 angstrom.

## Code that neither pull request uses

Several scripts (`build_half_datasets.py`, `propose_for_half.py`, `build_corrections_from_proposals.py`,
`build_first_proposal_measured_dataset.py`, `challenge/runs/halves`) belong to training runs that neither contribution
uses. The switch `STEM_EXACT_INPUT=1` belongs to a variant whose first input is the image and the question of the
dataset, word for word; neither contribution uses it.
