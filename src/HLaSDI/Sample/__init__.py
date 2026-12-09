"""
Sampling strategies for LaSDI active learning.

`Sampler` defines the base greedy active-learning interface and data-generation hooks.
`FOM_Rollout` selects new parameters using intrusive full-order rollout error estimates.
`FOM_Variance` selects parameters using decoded full-order variance from sampled ROM rollouts.
`ROM_Discrepancy` selects parameters using a non-intrusive latent-RHS discrepancy criterion.
`Random` selects testing parameters uniformly without replacement as a control strategy.
"""

from    .Sampler                import  Sampler;
from    .FOM_Rollout            import  FOM_Rollout;
from    .FOM_Variance           import  FOM_Variance;
from    .ROM_Discrepancy        import  ROM_Discrepancy;
from    .Random                 import  Random;

__all__ = [    "Sampler",
               "FOM_Rollout",
               "FOM_Variance",
               "ROM_Discrepancy",
               "Random"];
