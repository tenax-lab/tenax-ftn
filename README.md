# tenax-ftn

Multi-orbital Anderson Impurity Model solver using fork tensor networks, built on [Tenax](https://github.com/tenax-lab/tenax).

## Install

```bash
pip install -e ".[dev]"
```

Requires Python >= 3.13 and [Tenax](https://github.com/tenax-lab/tenax) >= 0.1.0.

## Overview

tenax-ftn implements two solver pipelines:

- **Single-orbital**: MPS ground state (DMRG) + complex-time TDVP + ESPRIT analytic continuation
- **Multi-orbital**: Fork Tensor Product State (FTPS) with custom fork DMRG on a tree geometry (spine + bath chains), supporting Kanamori interactions

```python
from ftn import AIMSolver

solver = AIMSolver(n_bath=10, epsilon_0=-1.0, U=4.0)
result = solver.solve(bath_spectral_fn, half_bandwidth=2.0)
```

## Tests

```bash
pytest                                    # all tests
pytest tests/test_fork_dmrg.py -v         # single file
pytest -k "noninteracting" -v             # by keyword
```
