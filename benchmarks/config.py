from dataclasses import dataclass, field, asdict
import re
from .common import digest

EXPERIMENTS = ['E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8', 'E9', 'E10', 'E11']
METHODS = ['M0', 'M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M12', 'M14', 'M16']


@dataclass
class BenchmarkConfig:
    profile: str = 'smoke'
    experiments: list = field(default_factory=lambda: EXPERIMENTS.copy())
    strategies: list = field(default_factory=lambda: ['M0', 'M1'])
    curriculum: list = field(default_factory=lambda: [False])
    # Explicit per-strategy schedule; empty preserves the legacy CLI expansion.
    method_curriculum: dict = field(default_factory=dict)
    method_masking: dict = field(default_factory=dict)
    seeds: list = field(default_factory=lambda: [42])
    task: str = 'mis'
    backend: str = 'real'
    inference_policy: str = 'python_maskco'
    inference_masks: list = field(default_factory=lambda: ['original'])
    output: str = '.artifacts/benchmark-smoke'
    manifest: str | None = None
    dataset_sources: dict = field(default_factory=dict)
    checkpoint: str | None = None
    checkpoint_run_id: str | None = None
    checkpoint_selection: str = 'last'
    resume: bool = True
    skip_completed: bool = True
    fail_fast: bool = False
    full_training: bool = False
    source_size: int = 8
    source_family: str = 'er'
    expected_degree: float = 3.
    edge_probability: float = .3
    train_graphs: int = 6
    validation_graphs: int = 2
    test_graphs: int = 2
    confirmation_graphs: int = 2
    data_seed: int = 1234
    train_steps: int = 2
    batch_size: int = 2
    validation_every: int = 1
    checkpoint_every_epochs: float | None = None
    checkpoint_retention: str = 'latest'
    learning_rate: float = 1e-3
    optimizer_type: str = 'adamw'
    weight_decay: float = 1e-4
    warmup_steps: int = 0
    end_lr: float = 1e-6
    clip_norm: float | None = None
    model: dict = field(default_factory=lambda: dict(num_layers=[1, 1], embed_dim=8, num_heads=2, dtype='float32'))
    masking: dict = field(default_factory=dict)
    nfe_budgets: list = field(default_factory=lambda: [2, 3])
    time_budgets: list = field(default_factory=list)
    keep_rate: float = .5
    warmup_calls: int = 1
    target_gap: float = 5.
    target_source: str = 'predeclared_validation_protocol'
    data_fractions: list = field(default_factory=lambda: [.5, 1.])
    data_budget: str = 'updates'
    test_sizes: list = field(default_factory=lambda: [8, 10])
    families: list = field(default_factory=lambda: ['er', 'ba', 'ws'])
    degree_tolerance: float = 2.
    perturbation_rates: list = field(default_factory=lambda: [0., .2])
    perturbation_modes: list = field(default_factory=lambda: ['add', 'delete'])
    perturbation_locality: list = field(default_factory=lambda: ['uniform'])
    update_stream: int = 1
    context_retention: list = field(default_factory=lambda: [.3, .7])
    reference_tiers: list = field(default_factory=lambda: ['clean', 'remove_20'])
    diversity_candidates: list = field(default_factory=lambda: [3])
    candidate_budgets: list = field(default_factory=list)
    quality_threshold: float = 5.
    transfer_targets: list = field(default_factory=lambda: ['mvc', 'maxclique', 'maxcut'])
    transfer_policies: list = field(default_factory=lambda: ['scratch', 'frozen_encoder', 'finetune'])
    transfer_fractions: list = field(default_factory=lambda: [1.])
    transfer_steps: int = 1
    transfer_direct_baselines: bool = True
    target_validation_every: int = 1
    exact_limit: int = 26
    reference_timeout: float = 5.
    reference_solver: dict | None = None
    reference_cache: str | None = None
    transfer_manifest: str | None = None
    solver_cache_size: int = 2
    bootstrap_samples: int = 300
    evaluation_split: str = 'test'

    def __post_init__(self):
        for strategy, values in self.method_curriculum.items():
            if strategy not in self.strategies or not isinstance(values, list) or not values or any(type(v) is not bool for v in values) or len(values) != len(set(values)):
                raise ValueError('method_curriculum must map selected strategies to unique boolean lists')
        if isinstance(self.solver_cache_size,bool) or not isinstance(self.solver_cache_size,int) or self.solver_cache_size<1:
            raise ValueError('solver_cache_size must be a positive integer')
        if self.checkpoint_retention not in ('latest', 'all'):
            raise ValueError('checkpoint_retention must be latest or all')
        if self.checkpoint_selection == 'best_validation' and self.checkpoint_retention == 'latest':
            raise ValueError('best_validation requires checkpoint_retention=all; latest-only supports last selection')
        import math
        if self.checkpoint_every_epochs is not None and (not math.isfinite(self.checkpoint_every_epochs) or self.checkpoint_every_epochs <= 0):
            raise ValueError('checkpoint_every_epochs must be finite and positive')
        if self.profile not in ('smoke', 'screening', 'full') or self.backend not in ('real', 'mock'):
            raise ValueError('Invalid profile/backend')
        if self.backend=='mock' and self.profile!='smoke':
            raise ValueError('Mock backend is infrastructure-only and restricted to smoke')
        for name, overrides in self.method_masking.items():
            if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', name) or not isinstance(overrides, dict) or 'curriculum' in overrides:
                raise ValueError('Invalid method_masking name or overrides. Set curriculum through method_curriculum.')
        if set(self.experiments) - set(EXPERIMENTS) or set(self.strategies) - (set(METHODS + ['M0_matched']) | self.method_masking.keys()):
            raise ValueError('Unknown experiment/strategy')
        if self.checkpoint_selection not in ('last', 'best_validation'):
            raise ValueError('Checkpoint selection must use last or validation only')
        if self.evaluation_split not in ('test', 'confirmation', 'validation'):
            raise ValueError('Invalid evaluation split')
        if self.data_budget not in ('updates', 'epochs'):
            raise ValueError('Invalid data budget')
        if not self.seeds or not self.strategies or not self.curriculum or any(s < 0 for s in self.seeds):
            raise ValueError('Need methods, curriculum settings and nonnegative seeds')
        for name in ('source_size', 'train_graphs', 'validation_graphs', 'test_graphs', 'confirmation_graphs',
                     'train_steps', 'batch_size', 'validation_every', 'transfer_steps', 'update_stream','target_validation_every'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive')
        for values in (self.data_fractions, self.transfer_fractions):
            if not values or any(not 0 < x <= 1 for x in values):
                raise ValueError('Fractions must be in (0,1]')
        if any(not 0 <= x <= 1 for x in self.context_retention + self.perturbation_rates):
            raise ValueError('Invalid retention/rate')
        if any(x < 2 for x in self.nfe_budgets) or any(x <= 0 for x in self.time_budgets):
            raise ValueError('NFE must allow encoder+decoder; time budget must be positive')
        if not self.nfe_budgets or not self.diversity_candidates or not self.test_sizes:
            raise ValueError('NFE, candidate and size grids must be nonempty')
        if any(x<1 for x in self.diversity_candidates+self.candidate_budgets+self.test_sizes):
            raise ValueError('Counts and sizes must be positive')
        if self.reference_timeout<=0 or self.bootstrap_samples<1 or self.warmup_calls<0:
            raise ValueError('Invalid solver/bootstrap/warmup controls')
        if 'test' in self.target_source.lower():
            raise ValueError('Time-to-target threshold cannot be selected from test')
        if not 0 <= self.keep_rate <= 1 or not 0 <= self.edge_probability <= 1:
            raise ValueError('Invalid probability')
        if self.profile == 'smoke' and (self.source_size > 16 or max(self.test_sizes) > 20 or
                                       self.train_steps > 4 or self.train_graphs > 32 or
                                       self.test_graphs > 8 or self.batch_size > 4 or
                                       max(self.nfe_budgets) > 8 or max(self.diversity_candidates) > 8):
            raise ValueError('Smoke limits exceeded; use screening/full explicitly')
        if self.profile=='smoke':
            dims=self.model.get('embed_dim',8)
            dims=[dims] if isinstance(dims,int) else dims
            if (max(dims)>64 or sum(self.model.get('num_layers',[1,1]))>4 or self.transfer_steps>4 or
                max(self.candidate_budgets or [1])>8 or max(self.time_budgets or [0])>.5):
                raise ValueError('Smoke model/transfer/time budget limits exceeded')

    def to_dict(self):
        return asdict(self)

    def methods(self):
        return [(s, c, seed) for s in self.strategies
                for c in self.method_curriculum.get(s, self.curriculum)
                if s in self.method_curriculum or not (s in ('M0', 'M0_matched') and c)
                for seed in self.seeds]

    def method_config(self, strategy, curriculum):
        from masking import MaskingConfig
        name = 'random' if strategy == 'M0_matched' else strategy
        return MaskingConfig(**{**self.masking, 'strategy': name, **self.method_masking.get(strategy, {}),
                                'curriculum': curriculum}).to_dict()
