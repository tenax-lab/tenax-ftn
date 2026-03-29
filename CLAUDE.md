# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Tests

Run `pytest` for all tests, `pytest tests/test_fork_dmrg.py -v` for a single file, `pytest -k "noninteracting"` by keyword. No linter or build step. Package installed editable (`pip install -e .`).

## Architecture

Two pipelines share `bath.py` (equal-weight discretization) and `esprit.py` (Hankel SVD analytic continuation):

- **Single-orbital** (`solver.py` → `hamiltonian.py` → `greens_function.py`): MPS site ordering `[bath_up_0…n, imp_up, imp_dn, bath_dn_n…0]`. Uses Tenax `dmrg()` + complex-time `tdvp_step()`.
- **Multi-orbital** (`ftps.py` → `fork_hamiltonian.py` → `fork_env.py` → `fork_dmrg.py`): Fork tensor product state — 2M spine sites with bath chains. Custom 1-site DMRG with Lanczos eigensolver. `H = H_spine (Kanamori) + Σ_α H_chain_α (per-channel)`.

## Coding Rules

- **Environment convention**: `update_chain_left/right_env` uses `env[first_B(d_ket), w, second_B(d_bra)]`. `compute_spine_chain_env` outputs the **transposed** convention. When combining these (e.g. building chain left envs from the spine-chain interface), be aware of the mismatch. `_build_impurity_envs` in `fork_dmrg.py` handles this by transposing `R_bath` before embedding in the combined right env.
- **Impurity tensor shapes**: Left endpoint `(d, spine_r, bath)`, right endpoint `(spine_l, d, bath)`, interior `(spine_l, d, spine_r, bath)`. Bath bond is always the last axis.
- **Fork DMRG sweep order**: Right sweep visits channels 0→N (chain inward, then impurity, QR right). Left sweep visits N→0 (impurity first, then chain outward, pull center back, QR left). Center must be at the optimization site — use `_push_center_to_chain_tail` / `_pull_center_to_impurity` helpers.
