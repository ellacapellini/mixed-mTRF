# Adds --c2_mode to the recovery simulation. "all" (default) = old behaviour: c2_strength scales the size, the lag-scale
# shrinkage (delta) and the amplitude growth (gamma) of the surprisal-by-shape interaction. "size" = c2_strength scales only
# the SIZE of the interaction (sdu), so a stronger effect stays as smooth as at 1x.  Run from the repo root.
import re, sys
def sub(path, old, new, count=1):
    s = open(path).read()
    if old not in s:
        sys.exit(f"not found in {path}: {old[:60]!r}")
    open(path, "w").write(s.replace(old, new, count))
G = "src/mixed_trf/recovery/generators.py"
sub(G, "kappa=0.35, delta=-0.35, gamma=0.25, c2_strength=1.0):", "kappa=0.35, delta=-0.35, gamma=0.25, c2_strength=1.0, c2_mode=\"all\"):")
sub(G, "        sdu, delta, gamma = sdu * c2_strength, delta * c2_strength, gamma * c2_strength",
       "        if c2_mode == \"size\":\n            sdu = sdu * c2_strength\n        else:\n            sdu, delta, gamma = sdu * c2_strength, delta * c2_strength, gamma * c2_strength")
sub(G, "electrode_shift_sd=0.0, c2_strength=1.0, patient_scale=1.0):", "electrode_shift_sd=0.0, c2_strength=1.0, patient_scale=1.0, c2_mode=\"all\"):")
sub(G, "seed if surface_seed is None else surface_seed, c2_strength=c2_strength)", "seed if surface_seed is None else surface_seed, c2_strength=c2_strength, c2_mode=c2_mode)")
R = "src/mixed_trf/recovery/run.py"
sub(R, "c2_strength=a.c2_strength, patient_scale=a.patient_scale)", "c2_strength=a.c2_strength, patient_scale=a.patient_scale, c2_mode=getattr(a, \"c2_mode\", \"all\"))")
sub(R, "\"c2_strength\": a.c2_strength, ", "\"c2_strength\": a.c2_strength, \"c2_mode\": getattr(a, \"c2_mode\", \"all\"), ")
sub(R, "    ap.add_argument(\"--c2_strength\"", "    ap.add_argument(\"--c2_mode\", choices=(\"all\", \"size\"), default=\"all\", help=\"all: strength scales size, lag shrinkage and amplitude growth; size: only the size\")\n    ap.add_argument(\"--c2_strength\"")
F = "src/mixed_trf/recovery/figures.py"
sub(F, "r.get(\"c2_strength\", 1.0), r.get(\"sim_max_times\")", "r.get(\"c2_strength\", 1.0), r.get(\"c2_mode\", \"all\"), r.get(\"sim_max_times\")")
print("ok: --c2_mode added")