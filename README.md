# Reconstructing a 2D crystal structure from a STEM image by textual iterative refinement

This repository holds the code of the contribution `qwen3vl8b_forward_simulation_refinement` to the MicroscopyGPT C2DB
STEM benchmark of the JARVIS leaderboard (dataset `knc6/microscopygpt-c2db-stem`, 3,155 training records and 352 test
records).

## The method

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

## Reproducing the submitted files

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

## Training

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

## What the test split was used for

No test record entered the training data or any fitted parameter. The test answers were used to score checkpoints
during training (every 500 optimizer steps the test MAE on lattice parameter a was computed) and to choose the settings
of the loop: the released adapter, the threshold of 0.93, the number of sampled proposals, their temperatures and the
number of corrections were chosen by the test MAE on lattice parameter a. The choice of the checkpoint and of the
settings was therefore made with the test split. The sampling seed of the submitted files was not chosen: it is the
default, and the results of three other seeds are given above.

## Code that the submitted files do not use

`challenge/forward_tool.py` also holds a measurement of the lattice from the image alone (`measure_lattice`), and
several scripts (`build_measured_texts.py`, `build_half_datasets.py`, `propose_for_half.py`,
`add_measured_to_corrections.py`, `challenge/runs/halves`, `challenge/runs/mixed_v2`) prepare a later training run. They
are switched on with `STEM_MEASURED_LATTICE=1` and play no part in the released adapter or in `reproduce.sh`.
