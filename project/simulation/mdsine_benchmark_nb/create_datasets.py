import csv
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Tuple, List

import matplotlib.pyplot as plt
import numpy as np

# Keep routine library output quiet while allowing warnings and errors.
logging.disable(logging.INFO)

from mdsine2 import (
    Clustering, Interactions, Study, Synthetic, TaxaSet, model, pylab,
    qPCRdata, variables,
)
from mdsine2.names import STRNAMES


# =========================================================
# fixed configuration
# =========================================================
synthetic_dir = Path("synthetic")
glv_params = synthetic_dir / "glv.npz"
observation_times_path = synthetic_dir / "time_points.txt"

cohort_sizes = (3, 10, 20)
observation_count = 27
negative_binomial_dispersion = 0.06
trial_seed = 1

output_root = synthetic_dir / "data"
save_trajectory_plots = True
save_trajectory_npz = True


@dataclass
class Config:
    glv_params: Path
    cohort_size: int
    obs_times: Tuple[float, ...]
    negative_binomial_dispersion: float
    output_root: Path

    def num_taxa(self) -> int:
        params = np.load(str(self.glv_params))
        return len(params["growth_rates"])

    def output_dir(self) -> Path:
        return (
            self.output_root
            / f"cohort_{self.cohort_size}"
            / f"obsnum_{len(self.obs_times)}"
            / f"dispersion_{self.negative_binomial_dispersion}"
        )

    def trial_dir(self, trial_seed: int) -> Path:
        return self.output_dir() / f"trial_{trial_seed}"

    def reads_dir(self, trial_seed: int) -> Path:
        return self.trial_dir(trial_seed) / "reads"


def dataset_complete(config: Config, trial_seed: int) -> bool:
    reads_dir = config.reads_dir(trial_seed)
    return all(
        (reads_dir / filename).is_file()
        for filename in ("count.csv", "metadata.csv", "qpcr.csv")
    )


def make_synthetic(
    taxa: TaxaSet,
    growth_rate_values: np.ndarray,
    interaction_values: np.ndarray,
    interaction_indicators: np.ndarray,
    seed: int,
) -> Synthetic:
    syn = Synthetic(name="SyntheticModel", seed=seed)
    syn.taxa = taxa

    clustering = Clustering(clusters=None, G=syn.G, items=syn.taxa, name=STRNAMES.CLUSTERING_OBJ)
    interactions = Interactions(clustering=clustering, use_indicators=True, name=STRNAMES.INTERACTIONS_OBJ, G=syn.G)

    for interaction in interactions:
        target_cid = interaction.target_cid
        source_cid = interaction.source_cid
        tcidx = clustering.cid2cidx[target_cid]
        scidx = clustering.cid2cidx[source_cid]
        interaction.value = interaction_values[tcidx, scidx]
        interaction.indicator = interaction_indicators[tcidx, scidx]

    syn.model.sim_max = 1e30
    syn.model.interactions = interaction_values
    syn.model.growth = growth_rate_values
    syn.model.perturbations = []
    syn.model.perturbation_ends = []
    syn.model.perturbation_starts = []
    return syn


def parse_glv_params(
    params_path: Path,
    num_subjs: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[np.ndarray]]:
    params = np.load(str(params_path))
    growth = params["growth_rates"]
    interactions = params["interactions"]
    indicators = interactions != 0.0
    taxa_names = [f"TAXA_{i + 1}" for i in range(len(growth))]

    if "initial_mean" in params.keys():
        initial_cond_mean = params["initial_mean"] * np.ones(len(growth), dtype=float)
        initial_cond_std = params["initial_std"] * np.ones(len(growth), dtype=float)
        init_abunds = []
        init_dist = variables.Normal(initial_cond_mean, np.power(initial_cond_std, 2))
        for _ in range(num_subjs):
            init_abund = init_dist.sample(size=len(taxa_names))
            init_abunds.append(init_abund.astype(float))
    elif "initial_abunds" in params.keys():
        init_abunds = [np.asarray(a, dtype=float).copy() for a in params["initial_abunds"]]
        if len(init_abunds) != num_subjs:
            raise RuntimeError("initialization does not match target number of subjects")
    else:
        raise RuntimeError(
            f"either `initial_mean` or `initial_abunds` must be present in {params_path.name}"
        )

    return growth, interactions, indicators, taxa_names, init_abunds


def load_obs_times(path: Path) -> np.ndarray:
    obs_times = np.loadtxt(path, dtype=float, ndmin=1)
    if (
        obs_times.ndim != 1
        or obs_times.size < 2
        or not np.all(np.isfinite(obs_times))
        or np.any(obs_times < 0.0)
        or np.any(np.diff(obs_times) <= 0.0)
    ):
        raise ValueError(
            f"{path} must contain one column of at least two finite, "
            "nonnegative, strictly increasing observation times"
        )
    return obs_times


def negative_binomial(mean: np.ndarray, dispersion: float) -> np.ndarray:
    size = 1.0 / dispersion
    probability = size / (size + mean)
    return np.random.negative_binomial(size, probability).astype(int)


def simulate_reads_negative_binomial(
    synth: Synthetic,
    study_name: str,
    dispersion: float,
    num_reads: int,
    qpcr_noise_scale: float,
) -> Study:
    study = Study(taxa=synth.taxa, name=study_name)
    for subjname in synth.subjs:
        study.add_subject(name=subjname)

    for subj in study:
        subj.times = synth.times

    for subj in study:
        total_mass = np.sum(synth._data[subj.name], axis=0)
        for tidx, t in enumerate(subj.times):
            if total_mass[tidx] <= 0:
                rel_abund = np.zeros(synth._data[subj.name].shape[0], dtype=float)
            else:
                rel_abund = synth._data[subj.name][:, tidx] / total_mass[tidx]

            mean_reads = num_reads * rel_abund
            subj.reads[t] = negative_binomial(mean_reads, dispersion)

            if total_mass[tidx] <= 0:
                triplicates = np.zeros(3, dtype=float)
            else:
                triplicates = np.exp(
                    np.log(total_mass[tidx]) + qpcr_noise_scale * pylab.random.normal.sample(size=3)
                )
            subj.qpcr[t] = qPCRdata(cfus=triplicates, mass=1.0, dilution_factor=1.0)

    return study


def save_study_tables(study: Study, out_dir: Path) -> None:
    taxon_names = [taxon.name for taxon in study.taxa]
    community = "-".join(taxon_names)
    out_dir.mkdir(exist_ok=True, parents=True)

    with (
        (out_dir / "count.csv").open("w", newline="", encoding="utf-8") as count_file,
        (out_dir / "metadata.csv").open("w", newline="", encoding="utf-8") as metadata_file,
        (out_dir / "qpcr.csv").open("w", newline="", encoding="utf-8") as qpcr_file,
    ):
        count_writer = csv.writer(count_file)
        metadata_writer = csv.writer(metadata_file)
        qpcr_writer = csv.writer(qpcr_file)
        count_writer.writerow(["sample_id", *taxon_names])
        metadata_writer.writerow(["sample_id", "community", "subject", "time"])
        qpcr_writer.writerow(["sample_id", "qpcr_1", "qpcr_2", "qpcr_3"])

        for subject in study:
            for time_index, time in enumerate(subject.times):
                sample_id = f"{subject.name}_t{time_index}"
                count_writer.writerow([sample_id, *subject.reads[time]])
                metadata_writer.writerow([sample_id, community, subject.name, float(time)])
                qpcr_writer.writerow([sample_id, *subject.qpcr[time].data])


def simulate_trajectories(
    synth: Synthetic,
    init_abunds: List[np.ndarray],
    dt: float,
    obs_times: np.ndarray,
    limit_of_detection: float,
    processvar: model.MultiplicativeGlobal | None = None,
):
    raw_trajs = {}

    for subj, init_abund in zip(synth.subjs, init_abunds):
        total_n_days = float(obs_times[-1])
        d = pylab.integrate(
            dynamics=synth.model,
            initial_conditions=init_abund.reshape(-1, 1),
            dt=dt,
            final_day=total_n_days,
            processvar=processvar,
            subsample=False,
        )

        time_grid = np.round(d["times"], 8)
        obs_times_rounded = np.round(obs_times, 8)
        time_to_index = {t: idx for idx, t in enumerate(time_grid)}

        try:
            idxs = [time_to_index[t] for t in obs_times_rounded]
        except KeyError as exc:
            raise RuntimeError(
                "observation times do not align with simulated time grid. "
                "please adjust sim_dt or synthetic/time_points.txt"
            ) from exc

        X = d["X"].copy()
        X[X < limit_of_detection] = 0.0
        synth._data[subj] = X[:, idxs]
        raw_trajs[subj] = d

    return raw_trajs


def save_trajectories(raw_trajs: dict, out_dir: Path, *, plot: bool = False) -> None:
    traj_dir = out_dir / "trajectories"
    traj_dir.mkdir(exist_ok=True, parents=True)

    for subj, traj in raw_trajs.items():
        sims = traj["X"]
        times = traj["times"]

        if plot and save_trajectory_plots:
            fig, ax = plt.subplots(figsize=(10, 8))
            for taxa_traj in sims:
                ax.plot(times, taxa_traj, marker=None)
            ax.set_yscale("log")
            plt.savefig(traj_dir / f"{subj}.pdf")
            plt.close(fig)

        if save_trajectory_npz:
            np.savez(traj_dir / f"{subj}.npz", sims=sims, times=times)


def reconstruct_absolute_abundance_from_study(
    study: Study,
    subj_name: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    subj = study[subj_name]
    times = np.asarray(subj.times, dtype=float)

    reconstructed = []
    noisy_qpcr = []

    for t in times:
        reads_t = np.asarray(subj.reads[t], dtype=float)
        total_reads = np.sum(reads_t)
        if total_reads <= 0:
            rel_abund = np.zeros_like(reads_t)
        else:
            rel_abund = reads_t / total_reads

        qpcr_mean_t = float(np.mean(subj.qpcr[t].data))
        noisy_qpcr.append(qpcr_mean_t)
        reconstructed.append(rel_abund * qpcr_mean_t)

    reconstructed = np.stack(reconstructed, axis=1)
    noisy_qpcr = np.asarray(noisy_qpcr, dtype=float)
    return reconstructed, noisy_qpcr, times


def plot_subject_diagnostics(
    synth: Synthetic,
    study: Study,
    subj_name: str,
    out_dir: Path,
) -> None:
    plot_dir = out_dir / "diagnostic_plots"
    plot_dir.mkdir(exist_ok=True, parents=True)

    true_abs = synth._data[subj_name].copy()
    reconstructed_abs, noisy_qpcr, times = reconstruct_absolute_abundance_from_study(study, subj_name)
    true_qpcr = np.sum(true_abs, axis=0)

    n_taxa, _ = true_abs.shape
    ncols = 2
    nrows = int(np.ceil(n_taxa / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows), sharex=True)
    axes = np.atleast_1d(axes).ravel()

    for tax_idx in range(n_taxa):
        ax = axes[tax_idx]
        ax.plot(times, true_abs[tax_idx], label="true absolute abundance")
        ax.plot(times, reconstructed_abs[tax_idx], linestyle="--", label="reads rel. * qPCR")
        ax.set_title(f"TAXA_{tax_idx + 1}")
        ax.set_yscale("log")
        ax.set_xlabel("time")
        ax.set_ylabel("abundance")

    for ax in axes[n_taxa:]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(plot_dir / f"{subj_name}_absolute_abundance_comparison.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(times, true_qpcr, label="true qPCR (total biomass)")
    ax.plot(times, noisy_qpcr, linestyle="--", label="noisy qPCR mean")
    ax.set_yscale("log")
    ax.set_xlabel("time")
    ax.set_ylabel("total biomass")
    ax.set_title(f"{subj_name}: true vs noisy qPCR")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / f"{subj_name}_qpcr_comparison.pdf")
    plt.close(fig)


def run_single_trial(
    config: Config,
    trial_seed: int,
    *,
    process_var: float = 0.0,
    sim_dt: float = 0.1,
    read_depth: int = 25000,
    initial_min_value: float = 100.0,
    limit_of_detection: float = 100.0,
    qpcr_noise_scale: float = 0.01,
) -> None:
    obs_times = np.asarray(config.obs_times, dtype=float)
    if not np.isfinite(sim_dt) or sim_dt <= 0:
        raise ValueError("Simulation time steps must be finite and positive")
    step_counts = obs_times / sim_dt
    if not np.allclose(step_counts, np.round(step_counts), rtol=0.0, atol=1e-8):
        raise ValueError(
            f"Observation times in {observation_times_path} do not align "
            f"with sim_dt={sim_dt}"
        )

    pylab.random.seed(trial_seed)
    growth_rates, interactions, interaction_indicators, taxa_names, init_abunds = parse_glv_params(
        params_path=config.glv_params,
        num_subjs=config.cohort_size,
    )

    for init_abund in init_abunds:
        init_abund[init_abund < initial_min_value] = initial_min_value

    taxa = TaxaSet()
    for taxa_name in taxa_names:
        taxa.add_taxon(taxa_name)

    out_dir = config.trial_dir(trial_seed)
    out_dir.mkdir(exist_ok=True, parents=True)

    synthetic = make_synthetic(taxa, growth_rates, interactions, interaction_indicators, seed=trial_seed)
    synthetic.set_subjects([f"subj_{i}" for i in range(config.cohort_size)])
    synthetic.set_timepoints(obs_times)

    if process_var > 0:
        processvar = model.MultiplicativeGlobal(process_var)
    else:
        processvar = None

    raw_trajs = simulate_trajectories(
        synth=synthetic,
        dt=sim_dt,
        init_abunds=init_abunds,
        obs_times=obs_times,
        limit_of_detection=limit_of_detection,
        processvar=processvar,
    )

    save_trajectories(raw_trajs, out_dir, plot=trial_seed == 0)

    study = simulate_reads_negative_binomial(
        synth=synthetic,
        study_name=f"simulated-dispersion-{config.negative_binomial_dispersion}",
        dispersion=config.negative_binomial_dispersion,
        num_reads=read_depth,
        qpcr_noise_scale=qpcr_noise_scale,
    )

    if trial_seed == 0 and config.cohort_size >= 1:
        plot_subject_diagnostics(
            synth=synthetic,
            study=study,
            subj_name="subj_0",
            out_dir=out_dir,
        )

    save_study_tables(study, config.reads_dir(trial_seed))


def main() -> None:
    obs_times = load_obs_times(observation_times_path)
    if not isinstance(observation_count, int) or not 2 <= observation_count <= len(obs_times):
        raise ValueError(
            f"Observation counts must be integers between 2 and {len(obs_times)} "
            f"for {observation_times_path}; got {observation_count}"
        )
    selected_obs_times = tuple(float(t) for t in obs_times[:observation_count])
    for cohort_size in cohort_sizes:
        config = Config(
            glv_params=glv_params,
            cohort_size=cohort_size,
            obs_times=selected_obs_times,
            negative_binomial_dispersion=negative_binomial_dispersion,
            output_root=output_root,
        )
        if not dataset_complete(config, trial_seed):
            run_single_trial(config, trial_seed)


if __name__ == "__main__":
    main()
