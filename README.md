# SynTurb

SynTurb (for synthetic turbulence) is a simple Python package to generate and analyze synthetic random fields that aim to reproduce the statistical properties of turbulent fields. The package provide tools that simulate the model established by Chatelain et al. (see References).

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

## A first example

In order to simulate a simple 2D field and make it evolve with time, you first need to import the package:

```python
import synturb as st
```

Then use the function `simulate()` to start the simulation. You can set different parameters defined in the paper like $\eta$ (`eta`) or $L$ (`integral_scale`). You can look at the function documentation to see which other parameters can be changed.

```python
st.simulate("out/test", n=256, dt=0.01, n_steps=200, integral_scale=0.5,
         eta=0.01) # Generate 201 timesteps of 2D field (256x256) 
```
This will create a folder (here `out/test`), and two files: `field.npy` (a .npy file containing the raw data as a matrix) and `params.json` which contains the parameters of the simulation. You can now start to analyse these fields with `load_evolution()`:

```python
fields, params = st.load_evolution("out/test")
print(fields.shape)  # (201, 256, 256): time, x, y
print(params["n"])   # 256
```

## References 

The model implemented in the code is described in the following references:

- Chatelain M, Domingues Lemos J, Ruffenach W, et al. A spatio-temporal random synthetic turbulent velocity field: The underlying Gaussian structure. Journal of Fluid Mechanics. 2026;1030:A23. doi:10.1017/jfm.2026.11261. [JFM](https://doi.org/10.1017/jfm.2026.11261), [arXiv](https://arxiv.org/abs/2509.12567)
- Matthieu Chatelain. Spatio-Temporal Stochastic Modelling of Turbulence: An Underlying Gaussian Structure and Its Lagrangian Properties.. Fluid mechanics [physics.class-ph]. Ecole normale supérieure de Lyon, 2026. English. ⟨NNT : 2026ENSL0031⟩. [hal](https://hal.science/tel-05791580/)

## License

MIT, see `LICENSE`.