# FB-001 | Day 05 — Quantum transport regimes (V6.2)

**One superlattice, three quantum transport regimes.**

A reproducible numerical demonstration of coherent wave-packet transmission through a planar periodic effective-mass potential. This is an idealized model, not experimental device data.

## Reference results

| Barriers | Allowed band | Stop band | Sub-barrier resonance condition |
|---:|---:|---:|---:|
| 1 | 98.2197% | 92.6311% | 1.3187% |
| 10 | 97.9522% | 3.5435% | 10.1278% |
| 20 | 98.0577% | 0.8261% | 10.1280% |
| 50 | 98.0583% | 0.7978% | 10.1284% |
| 100 | 98.0583% | 0.7978% | 10.1287% |

These are asymptotic packet transmission probabilities, not finite-time movie measurements. The movie covers N=1, 10, 20 only.

## Run locally

```bash
python -m pip install -r requirements.txt
python FB001_Day05_V6_2.py
```

Alternatively open the notebook in Jupyter and execute cells in order. FFmpeg is detected before calculation; the imageio-ffmpeg package provides a fallback. Generated arrays, plots and videos go into `results/`; the generated HTML is written in the working directory. Full execution may be computationally expensive. To resume rendering, retain the complete calculation outputs in `results/`.

## Reference artifacts

- [Standalone HTML report](reference/FB001_Day05_V6_2_report.html): embedded video and plots; download and open locally.
- [Transmission CSV](reference/packet_transmission.csv): dimensionless probabilities (0–1).
- [Validation JSON](reference/validation.json): numerical checks extracted from the supplied report.

## Validation and limitations

- Stationary scattering vs independent analytic identity: maximum absolute difference 2.98e-7.
- CN vs FFT / Chebyshev split propagation: separate 18 fs single-barrier tests, not full 6 ps validation.
- Maximum sampled field refinement error 0.001461; fine density vs integrated current error 0.0001181.
- Planar separable Hamiltonian with periodic transverse cell (320 nm, 625 Fourier components); not a general nonseparable 3D solver or finite disk.
- At 6 ps, N=20 sub-barrier case retains 2.39% probability inside the stack. The decay is incomplete.
- The reference report was supplied by the project author. Packaging did not independently rerun the simulation. Raw NPZ fields are not included; regenerate them using the source.

## License

See the parent repository license, if present. No new license is assigned by this release package. The repository owner should confirm an open-source license before public distribution.
