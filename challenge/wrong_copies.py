"""Deliberately wrong copies of a correct structure text, for the correction examples (HANDOFF.md section 8, item 4).

Kinds:
  lattice   the lattice is wrong (error in a between 0.01 and 0.5 angstrom, spread evenly on a logarithmic scale)
  cell      the cell is the wrong one for the label (a and b exchanged, the cell spanned by a+b and b-a, a doubled cell,
            or the smaller cell when the label's atoms repeat within the label's cell), with a small lattice error
  label     the copy is the label itself
"""
import math

import numpy as np

import forward_tool as ft

MILLER = ". The miller index is (0 0 1)."


def format_structure(lengths, angles, elements, frac):
    lines = ["{:.2f} {:.2f} {:.2f}".format(*lengths), "{} {} {}".format(*[int(x) for x in angles])]
    lines += [f"{e} {x:.3f} {y:.3f} {z:.3f}" for e, (x, y, z) in zip(elements, frac)]
    return "\n".join(lines) + MILLER


def written_angle(gamma, rng):
    """The whole number a label would show for a true angle (the labels cut off with int(); 120 often appears as 119)."""
    nearest = round(gamma)
    if abs(gamma - nearest) < 0.02:
        if nearest == 120 and rng.random() < 0.35:
            return 119
        if nearest == 60 and rng.random() < 0.1:
            return 59
        return int(nearest)
    return int(gamma)


def wrap(frac):
    out = frac.copy()
    out[:, :2] -= np.floor(out[:, :2] + 1e-6)
    return out


def exchanged(s, rng):
    a, b, c = s["lengths"]
    al, be, ga = s["angles"]
    return {"lengths": [b, a, c], "angles": [be, al, ga], "elements": list(s["elements"]), "frac": s["frac"][:, [1, 0, 2]].copy()}


def diagonal(s, gamma, rng):
    a, b, c = s["lengths"]
    u, v = ft.cell_vectors(a, b, gamma)
    la, lb, g = ft.cell_of(u + v, v - u)
    x, y, z = s["frac"].T
    first = np.stack([(x + y) / 2, (y - x) / 2, z], axis=1)
    second = first + np.array([0.5, 0.5, 0.0])
    return {"lengths": [la, lb, c], "angles": [s["angles"][0], s["angles"][1], written_angle(g, rng)],
            "elements": list(s["elements"]) * 2, "frac": wrap(np.vstack([first, second]))}


def doubled(s, along, rng):
    a, b, c = s["lengths"]
    na, nb = (2 if along in ("a", "ab") else 1), (2 if along in ("b", "ab") else 1)
    blocks = []
    for i in range(na):
        for j in range(nb):
            f = s["frac"].copy()
            f[:, 0] = (f[:, 0] + i) / na
            f[:, 1] = (f[:, 1] + j) / nb
            blocks.append(f)
    return {"lengths": [a * na, b * nb, c], "angles": list(s["angles"]), "elements": list(s["elements"]) * (na * nb),
            "frac": np.vstack(blocks)}


def unique_atoms(elements, frac, lengths, tolerance=0.2):
    kept_e, kept_f = [], []
    scale = np.array(lengths)
    for e, f in zip(elements, frac):
        duplicate = False
        for e2, f2 in zip(kept_e, kept_f):
            if e2 == e:
                d = f - f2
                d[:2] -= np.round(d[:2])
                if np.abs(d * scale).max() < tolerance:
                    duplicate = True
                    break
        if not duplicate:
            kept_e.append(e)
            kept_f.append(f)
    return kept_e, np.array(kept_f)


def smaller(s, gamma, rng):
    """The smaller cell when the atoms repeat within the cell, else None."""
    crystal = ft.Crystal(s)
    a, b, c = s["lengths"]
    x, y, z = s["frac"].T
    half_a = ft.repeats_within_cell(crystal, (0.5, 0.0))
    half_b = ft.repeats_within_cell(crystal, (0.0, 0.5))
    centred = ft.repeats_within_cell(crystal, (0.5, 0.5))
    if half_a and half_b:
        lengths, g, frac, share = [a / 2, b / 2, c], None, np.stack([2 * x, 2 * y, z], axis=1), 4
    elif half_a:
        lengths, g, frac, share = [a / 2, b, c], None, np.stack([2 * x, y, z], axis=1), 2
    elif half_b:
        lengths, g, frac, share = [a, b / 2, c], None, np.stack([x, 2 * y, z], axis=1), 2
    elif centred:
        u, v = ft.cell_vectors(a, b, gamma)
        la, lb, g = ft.cell_of((u + v) / 2, (v - u) / 2)
        lengths, frac, share = [la, lb, c], np.stack([x + y, y - x, z], axis=1), 2
    else:
        return None
    frac = wrap(frac)
    elements, frac = unique_atoms(s["elements"], frac, lengths)
    if len(elements) * share != len(s["elements"]):
        return None
    angle = s["angles"][2] if g is None else written_angle(g, rng)
    return {"lengths": lengths, "angles": [s["angles"][0], s["angles"][1], angle], "elements": elements, "frac": frac}


def error_in_a(rng, low, high):
    return float(np.exp(rng.uniform(math.log(low), math.log(high))) * rng.choice([-1.0, 1.0]))


def with_lattice_error(s, rng, low=0.01, high=0.5):
    """Scale a and b so that the error in a lies between low and high angstrom; sometimes change gamma, c and the atoms."""
    a, b, c = s["lengths"]
    gamma_true, kind = ft.restore_gamma(a, b, s["angles"][2])
    out = {"lengths": [a, b, c], "angles": list(s["angles"]), "elements": list(s["elements"]), "frac": s["frac"].copy()}
    delta = error_in_a(rng, low, high)
    while a + delta < 0.75 * a:
        delta = error_in_a(rng, low, high)
    new_a = a + delta
    if kind in ("hexagonal", "square"):
        new_b = b + delta if rng.random() < 0.85 else b + error_in_a(rng, low, high)
    elif rng.random() < 0.7:
        new_b = b * (new_a / a) * (1 + rng.uniform(-0.03, 0.03))
    else:
        new_b = b + error_in_a(rng, low, high)
    out["lengths"][0], out["lengths"][1] = new_a, max(new_b, 0.75 * b)
    if kind == "oblique" and rng.random() < 0.5:
        out["angles"][2] = int(gamma_true + rng.uniform(-3, 3))
    return out


def with_noise(s, rng):
    """Small random shifts of the atoms and of c."""
    out = dict(s)
    sigma = rng.uniform(0.005, 0.03)
    frac = s["frac"].copy()
    frac[:, :2] += rng.normal(0, sigma, frac[:, :2].shape)
    frac[:, 2] += rng.normal(0, 0.004, len(frac))
    out["frac"] = frac
    out["lengths"] = [s["lengths"][0], s["lengths"][1], s["lengths"][2] + rng.normal(0, 0.3)]
    return out


def make_wrong_copy(label_text, rng, kind=None):
    """Returns (kind, text). `kind` None draws it: label 0.2, lattice 0.45, cell 0.35."""
    s = ft.parse_structure(label_text)
    a, b = s["lengths"][:2]
    gamma, lattice_kind = ft.restore_gamma(a, b, s["angles"][2])
    if kind is None:
        kind = rng.choice(["label", "lattice", "cell"], p=[0.2, 0.45, 0.35])
    if kind == "label":
        return "label", label_text.strip()
    if kind == "lattice":
        out = with_lattice_error(s, rng)
        if rng.random() < 0.5:
            out = with_noise(out, rng)
            return "lattice with shifted atoms", format_structure(**out)
        return "lattice", format_structure(**out)
    one_length = lattice_kind in ("hexagonal", "square")
    options = {"exchanged": 0.15 if one_length else 0.5, "diagonal": 0.35 if one_length else 0.15,
               "doubled a": 0.1 if one_length else 0.06, "doubled b": 0.1 if one_length else 0.06,
               "doubled ab": 0.05 if one_length else 0.03}
    small = smaller(s, gamma, rng)
    if small is not None:
        options["smaller"] = 0.45
    names = list(options)
    weights = np.array([options[n] for n in names])
    choice = rng.choice(names, p=weights / weights.sum())
    if choice == "exchanged":
        out = exchanged(s, rng)
    elif choice == "diagonal":
        out = diagonal(s, gamma, rng)
    elif choice == "smaller":
        out = small
    else:
        out = doubled(s, choice.split()[1], rng)
    if rng.random() < 0.7:
        # a small lattice error on top, common to a and b
        factor = 1 + error_in_a(rng, 0.005, 0.08) / out["lengths"][0]
        out["lengths"] = [out["lengths"][0] * factor, out["lengths"][1] * factor, out["lengths"][2]]
    return "cell " + choice, format_structure(**out)
