# nbNODE

Modeling microbial community dynamics typically relies on absolute abundance measurements over time.
However, longitudinal microbiome studies provide sequencing counts reflecting only relative abundances, and the biomass measurements needed to convert these proportions to absolute abundances are rarely available.
To address this challenge, we present nbNODE, a neural ordinary differential equation (NeuralODE) framework that augments dynamical models with a neural network that estimates unobserved total biomass.
We establish a sufficient condition for local biomass recoverability given the dynamical parameters, providing a theoretical basis for the framework.
The neural network and dynamical model parameters are jointly estimated from longitudinal sequencing counts without requiring biomass measurements.
We specialize nbNODE to the generalized Lotka–Volterra model to estimate pairwise interaction coefficients and introduce a sparsity-based post-estimation adjustment to reduce ambiguity in these estimates.
Simulation studies show that nbNODE captures temporal trends in total biomass and recovers microbial interactions more accurately than competing methods that do not use biomass measurements.
Across five real datasets (three for benchmarking biomass estimation and two for benchmarking interaction inference), nbNODE retains these advantages, and the sparsity adjustment improves recovery of experimentally supported interactions.
In a separate Crohn's disease dataset, nbNODE identifies stable microbial subcommunities as candidates for future intervention studies.

![Overview of the nbNODE framework and its gLV specialization](method_plot.png)

## Installation

From the repository root, create and activate a Conda environment with Python 3.10, then install nbNODE.

```bash
conda create -n nbnode-env python=3.10 pip
conda activate nbnode-env
python -m pip install ./nbNODE_package
```

## Real datasets

| Analysis | Data |
| --- | --- |
| Biomass estimation benchmark | [Tettamanti Boshier et al. (2020)](project/biomass_benchmark/Tettamanti_Boshier/data_input), [Bucci et al. (2016)](project/biomass_benchmark/Bucci/data_input), [Marotz et al. (2021)](project/biomass_benchmark/Marotz/data_input) |
| Interaction inference benchmark | [Baranwal et al. (2022)](project/interaction_benchmark/Baranwal/data_input), [Sulaiman et al. (2024)](project/interaction_benchmark/Sulaiman/data_input) |
| Crohn’s disease application | [Vázquez-Baeza et al. (2018)](project/application/Vazquez_Baeza/data_input) |

## Tutorial

The [Jupyter notebook](project/simulation/simulation_tutorial.ipynb) shows how to fit nbNODE.
