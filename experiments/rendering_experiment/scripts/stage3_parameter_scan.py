"""Stage 3: one-at-a-time scan of simulator parameters on a subset of the sample, scored by zero-shift NCC against the dataset image.

Usage: python stage3_parameter_scan.py SCRIPTS_DIR OUT_DIR N_SAMPLE SEED N_SUBSET
"""
import sys, json, time, pickle
import numpy as np
sys.path.insert(0, sys.argv[1])
import fast_chain as fc

out = sys.argv[2]; n_sample = int(sys.argv[3]); seed = int(sys.argv[4]); n_subset = int(sys.argv[5])
meta = json.load(open(f"{out}/train_meta.json"))
images = np.load(f"{out}/train_images.npy", mmap_mode="r")
slabs = pickle.load(open(f"{out}/slabs.pkl", "rb"))
stage1 = {r["index"]: r for r in json.load(open(f"{out}/stage1.json"))}
sample = sorted(np.random.default_rng(seed).choice(len(meta), n_sample, replace=False).tolist())
subset = [i for i in sample if stage1[i].get("ncc0", 0) > 0.9][:n_subset]
print("subset size", len(subset))


def deposit_accumulate(atom_px, numbers, m, power_factor):
    """Variant in which atoms that fall in the same pixel all add up (np.add.at), unlike the original code."""
    array = np.zeros((m, m))
    for number in np.unique(numbers):
        p = atom_px[numbers == number]
        r = np.floor(p).astype(np.int32); rows, cols = r[:, 0], r[:, 1]; fx = p[:, 0] - rows; fy = p[:, 1] - cols
        temp = np.zeros((m, m))
        np.add.at(temp, (rows, cols), (1 - fx) * (1 - fy)); np.add.at(temp, ((rows + 1) % m, cols), fx * (1 - fy))
        np.add.at(temp, (rows, (cols + 1) % m), (1 - fx) * fy); np.add.at(temp, ((rows + 1) % m, (cols + 1) % m), fx * fy)
        array += temp * float(number) ** power_factor
    return array


scans = {
    "power_factor": [1.0, 1.3, 1.5, 1.6, 1.65, 1.7, 1.75, 1.8, 1.9, 2.1, 2.5],
    "px_scale": [0.049, 0.0495, 0.0498, 0.0499, 0.05, 0.0501, 0.0502, 0.0505, 0.051],
    "gaussian_width": [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7],
    "lorentzian_width": [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7],
    "intensity_ratio": [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0],
    "blur_sigma": [0.0, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0],
    "edge_eps": [0.3, 0.6, 1.0, 2.5],
    "same_pixel_atoms": ["last_one_wins_as_in_code", "accumulate"],
}
res = {k: {str(v): [] for v in vals} for k, vals in scans.items()}
noise = {"data": [], **{f"control_var_{v}": [] for v in (0.01, 0.015, 0.02, 0.025, 0.03)}, "control_var_0.02_noise_after_blur": []}
ncc_ctrl = {f"control_var_{v}": [] for v in (0.01, 0.015, 0.02, 0.025, 0.03)}; ncc_ctrl["data"] = []
orig_deposit = fc.deposit
t0 = time.time()
for i in subset:
    lat, cart, num = slabs[i]; d = np.array(images[i]).astype(float)
    xy, z = fc.cropped_positions(lat, cart, num)
    for name, vals in scans.items():
        for v in vals:
            kw = {}; sigma = 1.0
            if name in ("power_factor", "px_scale", "gaussian_width", "lorentzian_width", "intensity_ratio"):
                kw[name] = v
            if name == "blur_sigma":
                sigma = v
            if name == "edge_eps":
                kw["eps"] = v
            fc.deposit = deposit_accumulate if v == "accumulate" else orig_deposit
            raw = fc.render_raw(xy, z, **kw)
            fc.deposit = orig_deposit
            exp = fc.expected_noisy(fc.normalize_uint8(raw), sigma=sigma if sigma > 0 else None)
            res[name][str(v)].append(fc.ncc(exp, d))
    raw = fc.render_raw(xy, z); u8 = fc.normalize_uint8(raw); exp = fc.expected_noisy(u8)
    noise["data"].append(float(np.sqrt(((d - exp) ** 2).mean()))); ncc_ctrl["data"].append(fc.ncc(fc.finish(raw), d))
    for v in (0.01, 0.015, 0.02, 0.025, 0.03):
        c = fc.finish(raw, noise_var=v, rng=np.random.default_rng([seed, i, int(v * 1000)])).astype(float)
        e = fc.expected_noisy(u8, var=v)
        noise[f"control_var_{v}"].append(float(np.sqrt(((c - e) ** 2).mean()))); ncc_ctrl[f"control_var_{v}"].append(fc.ncc(fc.finish(raw), c))
    c = fc.add_noise(fc.gaussian_filter(u8, 1), 0.02, np.random.default_rng([seed, i, 99])).astype(float)
    noise["control_var_0.02_noise_after_blur"].append(float(np.sqrt(((c - fc.gaussian_filter(u8, 1)) ** 2).mean())))
summary = {"subset_size": len(subset), "subset_indices": subset,
           "mean_ncc_expected_template": {k: {v: float(np.mean(x)) for v, x in d_.items()} for k, d_ in res.items()},
           "fraction_of_records_where_value_is_best": {k: {v: float(np.mean([max(d_, key=lambda q: d_[q][j]) == v for j in range(len(subset))])) for v in d_} for k, d_ in res.items()},
           "mean_residual_rms_gray_levels": {k: float(np.mean(v)) for k, v in noise.items()},
           "mean_ncc_noise_free_render_vs_image": {k: float(np.mean(v)) for k, v in ncc_ctrl.items()}}
json.dump(summary, open(f"{out}/stage3_parameter_scan.json", "w"), indent=1)
print(json.dumps(summary, indent=1)); print("seconds", round(time.time() - t0))
