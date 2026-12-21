"""The instruction, input and output texts of the two kinds of example (first proposal and correction).

With STEM_MEASURED_LATTICE=1 (forward_tool.MEASURED) the lattice measured from the image alone is part of the
first-proposal input and of the report, and the instructions say so (strategy C).

With STEM_MEASURED_FIRST=0 next to STEM_MEASURED_LATTICE=1 the measured lattice is part of the report only: the first
proposal is then written from the picture and the formula sentence alone, as without the switch.

With STEM_EXACT_INPUT=1 the first input is exactly the input of the Hugging Face dataset: the image as it is in the
dataset (picture.py) and the question of the dataset, word for word, with nothing before or after it. In a correction
the previous structure and the report of the tool are appended to that question. The instruction is empty, the whole
text is carried by the input, and the prompt template is the text, a line break, and the answer. The measured lattice
is then never part of the first input; with STEM_MEASURED_LATTICE=1 it is part of the report.
"""
import os

import forward_tool as ft

# whether the first-proposal input carries the measured lattice
EXACT = os.environ.get("STEM_EXACT_INPUT", "0") == "1"
MEASURED_FIRST = ft.MEASURED and not EXACT and os.environ.get("STEM_MEASURED_FIRST", "1") == "1"

PICTURE_SENTENCE = (
    "The picture shows a simulated STEM image of a two-dimensional material on the left "
    "and the central part of its Fourier transform on the right."
)
MEASURED_SENTENCE = (
    " The lattice measured from the image alone is given with the other cells that describe the same lattice;"
    " the cell of the structure may be the measured cell or one of the other cells."
)
FIRST_INSTRUCTION = (
    PICTURE_SENTENCE
    + (MEASURED_SENTENCE if MEASURED_FIRST else "")
    + " Generate atomic structure description with lattice lengths, angles, coordinates, and atom types."
    + " Also predict the Miller index."
)
CORRECTION_INSTRUCTION = (
    PICTURE_SENTENCE
    + " A previous structure and the report of a forward simulation of that structure against the image are given."
    + (" The report also gives the lattice measured from the image alone." if ft.MEASURED else "")
    + " Generate the corrected atomic structure description with lattice lengths, angles, coordinates, and atom types."
    + " Also predict the Miller index. If the previous structure is already correct, repeat it."
)
ALPACA_PROMPT = "### Instruction:\n{}\n### Input:\n{}\n### Output:\n{}"
if EXACT:
    FIRST_INSTRUCTION = CORRECTION_INSTRUCTION = ""
    ALPACA_PROMPT = "{}{}\n{}"


def formula_sentence(question):
    """The first sentence of the dataset question, for example 'The chemical formula is MoSeS.'"""
    sentence = question.split(". Generate")[0] + "."
    assert sentence.startswith("The chemical formula is "), question
    return sentence


def first_input(question, measured_text=None):
    """The input of a first-proposal example: the formula sentence and, with the switch, the measured lattice."""
    if EXACT:
        return question.strip()
    if not MEASURED_FIRST:
        return formula_sentence(question)
    assert measured_text is not None, "the text of the measured lattice is needed"
    return formula_sentence(question) + "\n" + measured_text


def formula_of(question):
    return formula_sentence(question)[len("The chemical formula is "):-1]


def correction_input(question, previous_text, report):
    return (
        (question.strip() if EXACT else formula_sentence(question))
        + "\nPrevious structure:\n" + previous_text.strip()
        + "\nForward simulation report:\n" + report.strip()
    )
