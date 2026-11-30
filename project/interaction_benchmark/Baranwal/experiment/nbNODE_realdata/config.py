"""User-adjustable settings for the Baranwal nbNODE experiment."""

from nbNODE import BootstrapConfig, ExperimentConfig


# ==================== Shared numerical configuration ====================
count_pseudocount = 0.5
biomass_log_mse_eps = 1e-12
simplex_eps = 1e-8
underflow_error_token = "underflow"

# ==================== Learned phi configuration ====================
phi_initial_value = 0.01
phi_lower_bound = 0.001
phi_upper_bound = 0.5

# ==================== Runtime and cross-validation ====================
force_cpu = True
epochs = 1000
learning_rate = 0.01
cv_folds = 3
cv_parallel_jobs = 4

# ==================== Training control ====================
training_seed = 66
early_stop_patience = 30
early_stop_min_delta = 1e-8
log_every = 1
max_training_attempts = 5

# ==================== Model configuration ====================
lambda_ridge = 1e-3
bnn_layers = 2
bnn_hidden_dim = None

# ==================== Cross-validation candidates ====================
dynamics_loss_weights = [1e4, 1e5, 1e6]
biomass_dynamics_weights = [1.0, 10.0, 100.0]
dynamics_loss_type = "dirichlet"

# ==================== Bootstrap configuration ====================
bootstrap_parallel_jobs = 16
bootstrap_count = 100
bootstrap_seed_start = 0
minimum_successful_bootstrap_count = 98
bootstrap_alpha = 0.01
max_sampling_redraws_per_row = 10_000


experiment_config = ExperimentConfig(
    count_pseudocount=count_pseudocount,
    biomass_log_mse_eps=biomass_log_mse_eps,
    simplex_eps=simplex_eps,
    underflow_error_token=underflow_error_token,
    phi_initial_value=phi_initial_value,
    phi_lower_bound=phi_lower_bound,
    phi_upper_bound=phi_upper_bound,
    force_cpu=force_cpu,
    epochs=epochs,
    learning_rate=learning_rate,
    cv_folds=cv_folds,
    cv_parallel_jobs=cv_parallel_jobs,
    training_seed=training_seed,
    early_stop_patience=early_stop_patience,
    early_stop_min_delta=early_stop_min_delta,
    log_every=log_every,
    max_training_attempts=max_training_attempts,
    lambda_ridge=lambda_ridge,
    bnn_layers=bnn_layers,
    bnn_hidden_dim=bnn_hidden_dim,
    dynamics_loss_weights=dynamics_loss_weights,
    biomass_dynamics_weights=biomass_dynamics_weights,
    dynamics_loss_type=dynamics_loss_type,
)

bootstrap_config = BootstrapConfig(
    bootstrap_parallel_jobs=bootstrap_parallel_jobs,
    bootstrap_count=bootstrap_count,
    bootstrap_seed_start=bootstrap_seed_start,
    minimum_successful_bootstrap_count=minimum_successful_bootstrap_count,
    bootstrap_alpha=bootstrap_alpha,
    max_sampling_redraws_per_row=max_sampling_redraws_per_row,
)
