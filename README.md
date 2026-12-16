# SynTurb

SynTurb (for synthetic turbulence) is a simple Python package to generate and analyze synthetic random fields that aim to reproduce the statistical properties of turbulent fields.

This work is done under the supervision of Laurent Chevillard and Wandrille Ruffenach.

## Installation

To install the package:

- Download the project with 
```bash
git clone https://github.com/Julien-R-Besombes/synturb.git
```
- Then, in the project directory, run:
```bash
conda env create -f environment.yml
conda activate synturb
pip install -e . --group dev --group docs
```

## References 

The model implemented in the code is described in the following references:

- Chatelain M, Domingues Lemos J, Ruffenach W, et al. A spatio-temporal random synthetic turbulent velocity field: The underlying Gaussian structure. Journal of Fluid Mechanics. 2026;1030:A23. doi:10.1017/jfm.2026.11261. [JFM](https://doi.org/10.1017/jfm.2026.11261), [arXiv](https://arxiv.org/abs/2509.12567)
- Matthieu Chatelain. Spatio-Temporal Stochastic Modelling of Turbulence: An Underlying Gaussian Structure and Its Lagrangian Properties.. Fluid mechanics [physics.class-ph]. Ecole normale supérieure de Lyon, 2026. English. ⟨NNT : 2026ENSL0031⟩. [hal](https://hal.science/tel-05791580/)

## License

MIT, see `LICENSE`.