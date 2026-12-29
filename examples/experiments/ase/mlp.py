# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from protomotions.robot_configs.base import RobotConfig
from protomotions.envs.base_env.config import EnvConfig
from protomotions.agents.ase.config import ASEAgentConfig

from protomotions.utils.experiment_configs import ExperimentConfigs
import argparse

# Historical steps for discriminator reference observations
HISTORY_STEPS = 8


def _disc_body_ids(robot_cfg: RobotConfig):
    """Body indices the ASE discriminator/encoder sees, or None for all.

    Same restriction as examples/experiments/amp/mlp.py -- see the long note
    there. Short version: the discriminator should judge GAIT, and a body
    whose motion the policy cannot reproduce lets it win on jitter instead.
    On the raptor, showing it all 71 bodies (including 36 digit segments at
    ~1.4 g driven by 6 N.m actuators) made agent and reference trivially
    separable; the policy learned to stand and nothing more. Restricting the
    discriminator is what made AMP walk, and ASE has exactly the same
    failure mode because its encoder reads the same historical obs.

    The POLICY still senses every body (max_coords_obs is untouched).
    """
    from examples.experiments.amp.mlp import _disc_body_ids as amp_disc_body_ids

    return amp_disc_body_ids(robot_cfg)


# Robots that exist (or are being built) in hardware: their ASE actor defaults
# to real-robot sensing, so a policy is deployable by construction rather than
# by a later port. Override either way with --deployable-obs/--privileged-obs.
DEPLOYABLE_ROBOTS = {"atlas", "t800", "anymal_d", "go2"}


def wants_deployable_obs(args) -> bool:
    if getattr(args, "privileged_obs", False):
        return False
    if getattr(args, "deployable_obs", False):
        return True
    return getattr(args, "robot_name", None) in DEPLOYABLE_ROBOTS


def deployable_actor_obs(cfg) -> None:
    """Point the ACTOR at real-robot proprioception; privileged parts unchanged.

    A real robot has joint encoders and an IMU: dof_pos, dof_vel, base angular
    velocity and projected gravity -- exactly reduced_coords_obs with root
    height and root linear velocity off (neither is observable without a state
    estimator). max_coords_obs is privileged simulator state: every body's pose
    and velocity, which no onboard sensor provides.

    Only the actor moves. The critic keeps privileged state (asymmetric
    actor-critic: a training-time baseline, never deployed) and so does the
    discriminator, which must judge whole-body style. This changes the actor's
    input, so such a policy cannot warm-start from a max_coords_obs one.
    """
    def swap(node):
        for attr in ("in_keys", "out_keys"):
            keys = getattr(node, attr, None)
            if isinstance(keys, list):
                setattr(node, attr, [
                    "reduced_coords_obs" if k == "max_coords_obs"
                    else "reduced_coords_obs_flattened" if k == "max_coords_obs_flattened"
                    else k
                    for k in keys
                ])
        for child in (getattr(node, "models", None) or []):
            swap(child)
        inner = getattr(node, "mu_model", None)
        if inner is not None:
            swap(inner)

    swap(cfg.model.actor)
    # The model's in_keys/out_keys are derived from its component configs:
    # re-derive them after the actor's keys changed.
    cfg.model.__post_init__()


def terrain_config(args: argparse.Namespace):
    """Build terrain configuration."""
    from protomotions.components.terrains.config import TerrainConfig

    return TerrainConfig()


def scene_lib_config(args: argparse.Namespace):
    """Build scene library configuration."""
    from protomotions.components.scene_lib import SceneLibConfig

    scene_file = args.scenes_file
    return SceneLibConfig(scene_file=scene_file)


def motion_lib_config(args: argparse.Namespace):
    """Build motion library configuration."""
    from protomotions.components.motion_lib import MotionLibConfig

    return MotionLibConfig(motion_file=args.motion_file)


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    """Build environment configuration (training defaults).
    
    Binds the observation kernels with ``MdpComponent.from_kernel``.
    """
    from protomotions.envs.motion_manager.config import MotionManagerConfig
    from protomotions.envs.action import make_pd_action_config
    from protomotions.envs.mdp_component import MdpComponent
    from protomotions.envs.obs.humanoid import (
        compute_humanoid_max_coords_observations,
    )
    from protomotions.envs.obs.humanoid_historical import (
        compute_historical_max_coords_from_state,
    )
    from protomotions.envs.rewards.meta import RewardMeta
    from protomotions.envs.rewards.regularization import compute_pow_rew

    # Observation components configuration
    observation_components = {
        # Humanoid self-observations (current state)
        "max_coords_obs": MdpComponent.from_kernel(
            compute_humanoid_max_coords_observations,
            local_obs=True,
            root_height_obs=True,
            observe_contacts=False,
        ),
        # Historical observations for AMP/ASE discriminator (from StateHistoryBuffer)
        "historical_max_coords_obs": MdpComponent.from_kernel(
            compute_historical_max_coords_from_state,
            local_obs=True,
            root_height_obs=True,
            observe_contacts=False,
            history_steps=HISTORY_STEPS,
            body_ids=_disc_body_ids(robot_cfg),
        ),
    }

    # Mechanical power penalty (|tau.qd|): nudges get-ups / thrashing toward
    # cheaper motions. Needs a non-zero agent task_reward_w to affect PPO.
    reward_components = {
        "pow_rew": MdpComponent.from_kernel(
            compute_pow_rew,
            meta=RewardMeta(weight=-1e-5, min_value=-0.5),
        ),
    }

    env_config: EnvConfig = EnvConfig(
        max_episode_length=300,  # Training default (eval override applied automatically)
        observation_components=observation_components,
        reward_components=reward_components,
        action_config=make_pd_action_config(robot_cfg),
        motion_manager=MotionManagerConfig(
            init_start_prob=0.5  # Bias agent to start at the beginning of the motion to prevent getting stuck in a local-minima (standing still).
        ),
    )

    roll_deg = float(getattr(args, "roll_term_deg", 0.0) or 0.0)
    if roll_deg > 0.0:
        from protomotions.envs.terminations.base import rolled_over_termination
        from protomotions.envs.terminations.rule import TerminationRule

        # A physical kill, independent of the discriminator: on its back is a
        # state the corpus never contains, so the style reward has no opinion
        # worth acting on there. The env suppresses this during the get-up
        # recovery window (termination_components are gated on
        # recovery_counter <= 0), so fallen starts keep their full window.
        env_config.termination_components["rolled_over"] = TerminationRule(
            MdpComponent.from_kernel(
                rolled_over_termination, max_tilt_deg=roll_deg, min_progress=5
            )
        )

    if wants_deployable_obs(args):
        from protomotions.envs.obs.humanoid import (
            compute_humanoid_reduced_coords_observations,
        )

        # Real-robot sensing for the actor; max_coords_obs stays for the
        # critic and the discriminator's style judgement.
        env_config.observation_components["reduced_coords_obs"] = (
            MdpComponent.from_kernel(
                compute_humanoid_reduced_coords_observations,
                root_height_obs=False,
                root_vel_obs=False,
            )
        )

    return env_config


def agent_config(
    robot_config: RobotConfig, env_config: EnvConfig, args: argparse.Namespace
) -> ASEAgentConfig:
    from protomotions.agents.common.config import (
        ModuleContainerConfig,
        ObsProcessorConfig,
        MLPWithConcatConfig,
        MLPLayerConfig,
        ModuleOperationForwardConfig,
        ModuleOperationSphereProjectionConfig,
    )
    from protomotions.agents.ppo.config import PPOActorConfig
    from protomotions.agents.base_agent.config import OptimizerConfig
    from protomotions.agents.ase.config import (
        ASEParametersConfig,
        ASEDiscriminatorEncoderConfig,
    )
    from protomotions.agents.amp.config import AMPParametersConfig
    from protomotions.agents.ase.config import ASEModelConfig
    from protomotions.envs.obs.humanoid_historical import compute_historical_max_coords_from_motion_lib
    from protomotions.envs.mdp_component import MdpComponent

    conditional_discriminator = False

    ase_parameters = ASEParametersConfig(
        conditional_discriminator=conditional_discriminator,
        latent_dim=64,
        mi_reward_w=0.5,
        mi_hypersphere_reward_shift=True,
        diversity_bonus=0.01 if not conditional_discriminator else 0.0,
        latent_uniformity_weight=0.0 if not conditional_discriminator else 0.01,
    )

    actor_config = PPOActorConfig(
        mu_key="actor_trunk_out",
        num_out=robot_config.kinematic_info.num_dofs,
        actor_logstd=-2.9,
        in_keys=["max_coords_obs", "latents"],
        mu_model=ModuleContainerConfig(
            out_keys=["actor_trunk_out"],
            models=[
                ModuleContainerConfig(
                    in_keys=["max_coords_obs", "latents"],
                    out_keys=["max_coords_obs_flattened", "latents_processed"],
                    models=[
                        ObsProcessorConfig(
                            in_keys=["max_coords_obs"],
                            out_keys=["max_coords_obs_flattened"],
                            normalize_obs=True,
                            norm_clamp_value=5,
                            module_operations=[ModuleOperationForwardConfig()],
                        ),
                        MLPWithConcatConfig(
                            in_keys=["latents"],
                            out_keys=["latents_processed"],
                            num_out=ase_parameters.latent_dim,
                            layers=[
                                MLPLayerConfig(units=512, activation="relu"),
                                MLPLayerConfig(units=256, activation="relu"),
                            ],
                        ),
                    ],
                ),
                MLPWithConcatConfig(
                    in_keys=["max_coords_obs_flattened", "latents_processed"],
                    out_keys=["actor_trunk_out"],
                    num_out=robot_config.number_of_actions,
                    layers=[
                        MLPLayerConfig(units=1024, activation="relu"),
                        MLPLayerConfig(units=1024, activation="relu"),
                        MLPLayerConfig(units=512, activation="relu"),
                    ],
                ),
            ],
        ),
    )

    critic_config = ModuleContainerConfig(
        in_keys=["max_coords_obs", "latents"],
        out_keys=["value"],
        models=[
            ObsProcessorConfig(
                in_keys=["max_coords_obs"],
                out_keys=["max_coords_obs_flattened"],
                normalize_obs=True,
                norm_clamp_value=5,
                module_operations=[ModuleOperationForwardConfig()],
            ),
            MLPWithConcatConfig(
                in_keys=["max_coords_obs_flattened", "latents"],
                out_keys=["value"],
                num_out=1,
                layers=[
                    MLPLayerConfig(units=1024, activation="relu"),
                    MLPLayerConfig(units=1024, activation="relu"),
                    MLPLayerConfig(units=512, activation="relu"),
                ],
            ),
        ],
    )

    # Build discriminator keys based on conditional flag
    disc_head_in_keys = ["trunk_features"]
    if conditional_discriminator:
        disc_head_in_keys.append("latents")

    from protomotions.agents.common.config import ModuleContainerConfig

    discriminator_encoder_config = (
        ASEDiscriminatorEncoderConfig(  # This is a sequential module config
            encoder_out_size=ase_parameters.latent_dim,
            in_keys=["historical_max_coords_obs"]
            + (["latents"] if not conditional_discriminator else []),
            out_keys=["disc_logits", "mi_enc_output"],
            models=[  # Models in the sequential module
                # Trunk: process historical max-coords observations to features
                MLPWithConcatConfig(
                    in_keys=["historical_max_coords_obs"],
                    normalize_obs=True,
                    norm_clamp_value=5,
                    out_keys=["trunk_features"],
                    num_out=512,
                    layers=[
                        MLPLayerConfig(units=1024, activation="relu"),
                        MLPLayerConfig(units=1024, activation="relu"),
                    ],
                ),
                # Multi-output: discriminator + MI encoder from trunk features
                ModuleContainerConfig(
                    in_keys=disc_head_in_keys,
                    out_keys=["disc_logits", "mi_enc_output"],
                    models=[
                        # Discriminator head
                        MLPWithConcatConfig(
                            in_keys=disc_head_in_keys,
                            out_keys=["disc_logits"],
                            num_out=1,
                            layers=[
                                MLPLayerConfig(units=512, activation="relu"),
                                MLPLayerConfig(units=256, activation="relu"),
                            ],
                        ),
                        # MI Encoder head with sphere projection
                        MLPWithConcatConfig(
                            in_keys=["trunk_features"],
                            out_keys=["mi_enc_output"],
                            num_out=ase_parameters.latent_dim,
                            layers=[],  # Single projection layer
                            module_operations=[
                                ModuleOperationForwardConfig(),
                                ModuleOperationSphereProjectionConfig(),
                            ],
                        ),
                    ],
                ),
            ],
        )
    )

    disc_critic_config = ModuleContainerConfig(
        in_keys=["historical_max_coords_obs"],
        out_keys=["disc_value"],
        models=[
            MLPWithConcatConfig(
                in_keys=["historical_max_coords_obs"],
                out_keys=["disc_value"],
                normalize_obs=True,
                norm_clamp_value=5,
                num_out=1,
                layers=[
                    MLPLayerConfig(units=512, activation="relu"),
                    MLPLayerConfig(units=256, activation="relu"),
                ],
            )
        ],
    )

    mi_critic_config = ModuleContainerConfig(
        in_keys=["historical_max_coords_obs"],
        out_keys=["mi_value"],
        models=[
            MLPWithConcatConfig(
                in_keys=["historical_max_coords_obs"],
                out_keys=["mi_value"],
                normalize_obs=True,
                norm_clamp_value=5,
                num_out=1,
                layers=[
                    MLPLayerConfig(units=512, activation="relu"),
                    MLPLayerConfig(units=256, activation="relu"),
                ],
            )
        ],
    )

    # Reference observation components for discriminator expert samples
    # Agent injects motion_lib/motion_ids/motion_times/dt at runtime (not in EnvContext)
    reference_obs_components = {
        "historical_max_coords_obs": MdpComponent(
            compute_func=compute_historical_max_coords_from_motion_lib,
            dynamic_vars={},  # All parameters injected by agent
            static_params={
                "history_steps": HISTORY_STEPS,
                "local_obs": True,
                "root_height_obs": True,
                # must match the agent-side restriction above, or the
                # discriminator compares different-length vectors
                "body_ids": _disc_body_ids(robot_config),
            },
        ),
    }

    agent_config: ASEAgentConfig = ASEAgentConfig(
        model=ASEModelConfig(
            actor=actor_config,
            critic=critic_config,
            discriminator=discriminator_encoder_config,
            disc_critic=disc_critic_config,
            mi_critic=mi_critic_config,
            actor_optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=2e-5),
            critic_optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=1e-4),
            discriminator_optimizer=OptimizerConfig(
                _target_="torch.optim.Adam", lr=1e-4
            ),
            disc_critic_optimizer=OptimizerConfig(
                _target_="torch.optim.Adam", lr=1e-4
            ),
            mi_critic_optimizer=OptimizerConfig(
                _target_="torch.optim.Adam", lr=1e-4
            ),
        ),
        reference_obs_components=reference_obs_components,
        batch_size=args.batch_size,
        training_max_steps=args.training_max_steps,
        # Small weight so pow_rew regularizes without drowning disc/MI style.
        task_reward_w=0.1,
        gradient_clip_val=50.0,
        clip_critic_loss=True,
        amp_parameters=AMPParametersConfig(
            discriminator_reward_w=0.5,
            discriminator_reward_threshold=0.05,  # Training default (eval override in apply_inference_overrides if needed)
        ),
        ase_parameters=ase_parameters,
    )
    # Warm-start controls (same semantics as examples/experiments/amp/mlp.py):
    # freeze the EMA obs normalizer so the inherited policy's inputs stay
    # calibrated, and allow disabling the disc-reward kill, which guillotines
    # converged walkers whose disc reward floor sits under any threshold.
    agent_config.freeze_actor_obs_norm = bool(
        getattr(args, "freeze_actor_obs_norm", False)
    )
    if getattr(args, "disc_term_threshold", None) is not None:
        agent_config.amp_parameters.discriminator_reward_threshold = float(
            args.disc_term_threshold
        )
    agent_config.amp_parameters.discriminator_termination_decay_epochs = int(
        getattr(args, "disc_term_decay_epochs", 0) or 0
    )
    agent_config.amp_parameters.discriminator_termination_ramp_epochs = int(
        getattr(args, "disc_term_ramp_epochs", 0) or 0
    )
    agent_config.amp_parameters.discriminator_termination_grace_steps = int(
        getattr(args, "disc_term_grace_steps", 0) or 0
    )
    if wants_deployable_obs(args):
        deployable_actor_obs(agent_config)
    return agent_config


def apply_inference_overrides(
    configs: ExperimentConfigs, args: argparse.Namespace
) -> None:
    """AMP's hook, then the ASE viewing default.

    ASE viewing default (per Eric): spawn from a random time inside a random
    clip on every reset, not the clip's first frame (init_start_prob 1.0 =
    always initial pose; 0.0 = always random time).
    """
    from examples.experiments.amp.mlp import (
        apply_inference_overrides as amp_apply_inference_overrides,
    )

    amp_apply_inference_overrides(configs, args)
    motion_manager = configs.env.motion_manager
    motion_manager.init_start_prob = 0.0
    motion_manager.resample_on_reset = True


def additional_experiment_arguments(parser):
    parser.add_argument(
        "--freeze-actor-obs-norm", action="store_true",
        help="Pin the warm-started policy's input normalization (the EMA "
             "normalizer otherwise re-centers within epochs and collapses "
             "the inherited behavior while the weights stay intact).")
    parser.add_argument(
        "--deployable-obs", action="store_true",
        help="Force the actor onto real-robot sensing (joint pos/vel, base "
             "angular velocity, projected gravity) instead of privileged "
             f"whole-body state. Default ON for {sorted(DEPLOYABLE_ROBOTS)}.")
    parser.add_argument(
        "--privileged-obs", action="store_true",
        help="Force the actor onto privileged whole-body simulator state, "
             "overriding the per-robot deployable default.")
    parser.add_argument(
        "--roll-term-deg", type=float, default=0.0,
        help="End the episode when the base tilts more than N degrees from "
             "upright (0 = off). A physical rollover test, independent of the "
             "discriminator: on its back is a state the mocap never visits, so "
             "the style reward has nothing useful to say there. 90 fires at "
             "horizontal, 120 means clearly onto its back. Suppressed during "
             "the get-up recovery window.")
    parser.add_argument(
        "--disc-term-grace-steps", type=int, default=0,
        help="Per-episode grace: the style kill cannot fire for the first N "
             "control steps of an episode. Guarantees every episode a floor "
             "of continuous experience regardless of how good the policy is, "
             "which the epoch schedules cannot do.")
    parser.add_argument(
        "--disc-term-ramp-epochs", type=int, default=0,
        help="Ramp the style kill from 0 UP to --disc-term-threshold over N "
             "epochs, then hold. Takes precedence over the decay. A random "
             "policy cannot satisfy any threshold, so a full kill at epoch 0 "
             "just executes it before it can try anything.")
    parser.add_argument(
        "--disc-term-decay-epochs", type=int, default=0,
        help="Decay --disc-term-threshold linearly to 0 over N epochs, then "
             "no style kills at all (0 = constant for the whole run). Lethal "
             "early so standing still cannot pay, off before it can "
             "guillotine a converged walker.")
    parser.add_argument(
        "--disc-term-threshold", type=float, default=None,
        help="Override discriminator_reward_threshold (0 disables the style "
             "kill entirely -- required for warm starts from a CONVERGED "
             "disc, whose reward floor sits under any useful threshold).")


