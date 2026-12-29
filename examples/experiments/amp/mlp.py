# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from protomotions.robot_configs.base import RobotConfig
from protomotions.envs.base_env.config import EnvConfig
from protomotions.agents.amp.config import AMPAgentConfig
from protomotions.utils.experiment_configs import ExperimentConfigs
import argparse


# Dilated history steps for temporal context (used by actor and discriminator)
HISTORY_STEPS = [1, 2, 3, 4, 8, 16, 32]

# Height (m above ground) under which a forbidden body touching the terrain
# ends the episode (see _fall_termination).
FALL_TERMINATION_HEIGHT = 0.25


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


def _disc_body_ids(robot_cfg: RobotConfig):
    """Body indices the AMP discriminator sees, or None for all bodies.

    Uses robot_cfg.disc_bodies_subset when the robot defines one.
    NOT trackable_bodies_subset -- that means tracking targets and is
    sized for a different job (t800 lists six bodies), so sharing it
    would leave the discriminator judging almost nothing. The root is forced
    in (it supplies the heading frame and root height) and order follows the
    simulator's body ordering.
    """
    subset = getattr(robot_cfg, "disc_bodies_subset", None)
    if not subset:
        return None
    names = list(robot_cfg.kinematic_info.body_names)
    missing = [b for b in subset if b not in names]
    if missing:
        raise ValueError(
            f"disc_bodies_subset names bodies that do not exist on "
            f"{type(robot_cfg).__name__}: {missing}")
    # The list is EXPLICIT -- digit tips included by name. It used to append
    # them with a regex for the raptor's Index/Middle/Ring3, which silently
    # matched nothing on the tiger (whose tips are Digit<n>2), leaving every
    # tiger toe unjudged. A body the discriminator cannot see is one the
    # policy is free to exploit: hiding the raptor's digits taught the first
    # walker to plant its fingertips for free support.
    return sorted({0} | {names.index(b) for b in subset})


def _fall_bodies(robot_cfg: RobotConfig):
    """Bodies whose terrain contact counts as a fall (names, kinematic ids).

    Every body not in ``robot.non_termination_contact_bodies``. With the
    default ``"all"`` the list is empty and no fall rule is added -- the same
    as the old ``fall_termination_factory``, which masked out every allowed
    body and so could never fire on such a robot.
    """
    from protomotions.envs.control.target_control import fall_bodies

    return fall_bodies(robot_cfg)


def _fall_enabled(args: argparse.Namespace) -> bool:
    return not getattr(args, "no_fall_termination", False)


def _fall_termination(robot_cfg: RobotConfig, termination_height: float):
    """Contact + height fall rule, or None when the robot has no forbidden body."""
    from protomotions.envs.mdp_component import MdpComponent
    from protomotions.envs.terminations.base import named_contact_fall_termination
    from protomotions.envs.terminations.rule import TerminationRule

    body_names, body_ids = _fall_bodies(robot_cfg)
    if not body_names:
        return None
    return TerminationRule(
        MdpComponent.from_kernel(
            named_contact_fall_termination,
            body_ids=body_ids,
            body_names=body_names,
            partner_names=["terrain"],
            termination_height=termination_height,
            required_keys={
                "contact_body_index": body_names,
                "contact_partner_index": ["terrain"],
            },
        )
    )


def configure_robot_and_simulator(robot_cfg: RobotConfig, simulator_cfg, args):
    """Report contacts for the fall bodies when the fall termination is on.

    The fall check reads the compact contact matrix, which only carries the
    robot's ``contact_bodies`` rows; the forbidden bodies are appended to that
    list (the policy does not observe contacts, so its inputs are unchanged).
    """
    if not _fall_enabled(args):
        return
    body_names, _ = _fall_bodies(robot_cfg)
    if not body_names:
        return
    current = robot_cfg.contact_bodies
    if current == "all":
        return
    merged = list(current or [])
    merged += [b for b in body_names if b not in merged]
    partners = robot_cfg.contact_partners
    if partners != "all" and "terrain" not in (partners or []):
        partners = list(partners or []) + ["terrain"]
    robot_cfg.update_fields(contact_bodies=merged, contact_partners=partners)


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    """Build environment configuration (training defaults).

    Binds the observation, reward and termination kernels with
    ``MdpComponent.from_kernel``.
    """
    from protomotions.envs.mdp_component import MdpComponent
    from protomotions.envs.obs.humanoid import (
        compute_humanoid_max_coords_observations,
    )
    from protomotions.envs.obs.humanoid_historical import (
        compute_historical_max_coords_from_state,
    )
    from protomotions.envs.rewards.meta import RewardMeta
    from protomotions.envs.rewards.regularization import compute_pow_efficiency_bonus
    from protomotions.envs.motion_manager.config import MotionManagerConfig
    from protomotions.envs.action import make_pd_action_config

    # Observation components configuration
    observation_components = {
        # Humanoid self-observations (current state)
        "max_coords_obs": MdpComponent.from_kernel(
            compute_humanoid_max_coords_observations,
            local_obs=True,
            root_height_obs=True,
            observe_contacts=False,
        ),
        # Historical observations for AMP discriminator (from StateHistoryBuffer).
        # Restricted to disc_bodies_subset when the robot defines one:
        # the discriminator should judge GAIT, and a body whose motion cannot
        # be reproduced lets it win on jitter instead. The raptor's 36 digit
        # segments (1.4 g, 6 N.m actuators, constantly hit by ground contact)
        # made agent and reference trivially separable, so agent_acc sat at
        # ~0.93 and style reward collapsed while the policy learned nothing
        # about walking. The POLICY still senses every body (max_coords_obs
        # above is untouched), so toes still inform balance.
        "historical_max_coords_obs": MdpComponent.from_kernel(
            compute_historical_max_coords_from_state,
            local_obs=True,
            root_height_obs=True,
            observe_contacts=False,
            history_steps=HISTORY_STEPS,
            body_ids=_disc_body_ids(robot_cfg),
        ),
    }

    # Mechanical power shaping (|tau.qd|): nudges get-ups / thrashing toward
    # cheaper motions. Needs a non-zero agent task_reward_w to affect PPO.
    reward_components = {
        # BONUS form, not penalty: the additive penalty made net per-step
        # reward ~0 once the disc converged (0.104 style vs -0.097 penalty)
        # and the policy learned to fall on purpose after the grace period.
        # Kept at all (unlike pure AMP) because raptor-family references are
        # keyframed animation, not mocap -- energy plausibility is not
        # embedded in the imitation target. coef*exp(-P/10kW); 10kW ~ the
        # measured mean |tau.qd| of the walk run. coef is the scale, so the
        # meta weight is 1.0.
        "pow_rew": MdpComponent.from_kernel(
            compute_pow_efficiency_bonus,
            meta=RewardMeta(weight=1.0),
            coef=0.02,
            power_scale=10000.0,
        ),
    }

    # Fall termination: falling ends the episode, and since every
    # per-step reward is >= 0, ending early strictly loses -- AMP's
    # survival economics over real 300-step horizons. PER-RUN KNOB
    # (Eric): height+contact termination is only valid for UPRIGHT
    # corpora; a tumbling/rolling reference puts the torso on the floor
    # deliberately and this would execute it mid-roll. For those runs
    # pass --no-fall-termination and let the disc kill (which
    # scores rolls as in-reference) be the early guard.
    termination_components = {}
    if _fall_enabled(args):
        fall = _fall_termination(robot_cfg, FALL_TERMINATION_HEIGHT)
        if fall is not None:
            termination_components["fall"] = fall

    env_config: EnvConfig = EnvConfig(
        max_episode_length=300,  # Training default (eval override applied automatically)
        observation_components=observation_components,
        reward_components=reward_components,
        termination_components=termination_components,
        action_config=make_pd_action_config(robot_cfg),
        motion_manager=MotionManagerConfig(
            init_start_prob=0.5  # Bias agent to start at the beginning of the motion to prevent getting stuck in a local-minima (standing still).
        ),
    )

    return env_config


def agent_config(
    robot_config: RobotConfig, env_config: EnvConfig, args: argparse.Namespace
) -> AMPAgentConfig:
    from protomotions.agents.common.config import MLPWithConcatConfig, MLPLayerConfig, ModuleContainerConfig
    from protomotions.agents.ppo.config import PPOActorConfig
    from protomotions.agents.base_agent.config import OptimizerConfig
    from protomotions.agents.amp.config import (
        AMPModelConfig,
        DiscriminatorConfig,
        AMPParametersConfig,
    )
    from protomotions.envs.obs.humanoid_historical import compute_historical_max_coords_from_motion_lib

    actor_config = PPOActorConfig(
        num_out=robot_config.kinematic_info.num_dofs,
        actor_logstd=-2.9,
        in_keys=["max_coords_obs", "historical_max_coords_obs"],
        mu_key="actor_trunk_out",
        mu_model=MLPWithConcatConfig(
            out_keys=["actor_trunk_out"],
            normalize_obs=True,
            norm_clamp_value=5,
            num_out=robot_config.number_of_actions,
            layers=[
                MLPLayerConfig(units=512, activation="relu"),
                MLPLayerConfig(units=256, activation="relu"),
            ],
        ),
    )

    critic_config = MLPWithConcatConfig(
        in_keys=["max_coords_obs", "historical_max_coords_obs"],
        out_keys=["value"],
        normalize_obs=True,
        norm_clamp_value=5,
        num_out=1,
        layers=[
            MLPLayerConfig(units=512, activation="relu"),
            MLPLayerConfig(units=256, activation="relu"),
        ],
    )

    discriminator_config = DiscriminatorConfig(
        in_keys=["historical_max_coords_obs"],
        out_keys=["disc_logits"],
        models=[
            MLPWithConcatConfig(
                in_keys=["historical_max_coords_obs"],
                out_keys=["disc_logits"],
                normalize_obs=True,
                norm_clamp_value=5,
                num_out=1,
                layers=[
                    MLPLayerConfig(units=1024, activation="relu"),
                    MLPLayerConfig(units=512, activation="relu"),
                ],
            )
        ],
    )

    disc_critic_config = ModuleContainerConfig(
        in_keys=["max_coords_obs", "historical_max_coords_obs"],
        out_keys=["disc_value"],
        models=[
            MLPWithConcatConfig(
                in_keys=["max_coords_obs", "historical_max_coords_obs"],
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

    # Reference observation components for discriminator expert data
    # Agent injects motion_lib/motion_ids/motion_times/dt at runtime (not in EnvContext)
    from protomotions.envs.mdp_component import MdpComponent

    reference_obs_components = {
        "historical_max_coords_obs": MdpComponent(
            compute_func=compute_historical_max_coords_from_motion_lib,
            dynamic_vars={},  # All parameters injected by agent
            static_params={
                "history_steps": HISTORY_STEPS,
                # must match the agent-side restriction above, or the
                # discriminator compares different-length vectors
                "body_ids": _disc_body_ids(robot_config),
            },
        ),
    }

    agent_config: AMPAgentConfig = AMPAgentConfig(
        model=AMPModelConfig(
            actor=actor_config,
            critic=critic_config,
            discriminator=discriminator_config,
            disc_critic=disc_critic_config,
            actor_optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=2e-5),
            critic_optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=1e-4),
            discriminator_optimizer=OptimizerConfig(
                _target_="torch.optim.Adam", lr=1e-4
            ),
        ),
        reference_obs_components=reference_obs_components,
        batch_size=args.batch_size,
        # Small weight so pow_rew regularizes without drowning the disc style signal.
        task_reward_w=0.1,
        training_max_steps=args.training_max_steps,
        gradient_clip_val=50.0,
        clip_critic_loss=True,
        amp_parameters=AMPParametersConfig(
            # Disc-kill: CONSTANT threshold. Annealing was tried (e742e51)
            # and REMOVED as a mistake (Eric, 2026-08-15): the kill is what
            # makes STANDING lethal, and a from-scratch run retires into the
            # documented standing-still minimum the moment the threshold
            # fades (measured on atlas A485, parked exactly at the anneal's
            # death ~epoch 2000). The rule is now binary:
            #   * from scratch: keep this constant threshold (this default);
            #   * WARM START of a working policy: kill it entirely with
            #     --disc-term-threshold 0, because at disc convergence a
            #     constant threshold guillotines healthy walkers (raptor:
            #     every episode dead at ~35 steps).
            discriminator_reward_threshold=0.02,
        ),
    )
    # Critic warmup for warm starts whose horizon changed: freeze the actor
    # while the critic re-fits to the new return scale, so garbage advantages
    # cannot grind down the inherited policy (a 3/10-indefinite-walker
    # checkpoint degraded to universal 2-steps-then-freeze in ~470 epochs
    # after the 35 -> 300 horizon jump).
    agent_config.actor_freeze_epochs = int(
        getattr(args, "actor_freeze_epochs", 0) or 0
    )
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
    return agent_config


def apply_inference_overrides(
    configs: ExperimentConfigs, args: argparse.Namespace
) -> None:
    """Nothing beyond the framework's inference defaults.

    The discriminator-reward threshold (zeroed) and the episode length (lifted,
    or restored to the training horizon under --amp-disc-term so timeouts still
    reset envs in the viewer) are framework inference defaults now.

    Reset-on-R behaves exactly like a TRAINING reset (per Eric): no
    init_start_prob override here, so the frozen training config's value
    flows through -- hybrid 0.5 for standard AMP runs, or whatever the
    run was launched with. Upstream's hardcoded 1.0 restarts every env at
    its clip's FIRST frame, a standstill whenever the clip begins in
    one, which read as "no forward momentum, is velocity even working".
    """


def additional_experiment_arguments(parser):
    parser.add_argument(
        "--freeze-actor-obs-norm", action="store_true",
        help="Pin the warm-started policy's input normalization (the EMA "
             "normalizer otherwise re-centers within epochs and collapses "
             "the inherited behavior while the weights stay intact).")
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
    parser.add_argument(
        "--actor-freeze-epochs", type=int, default=0,
        help="Critic warmup: freeze actor updates for N epochs. Use ~300 for "
             "warm starts whose episode horizon changed -- the inherited "
             "critic must re-fit before its advantages are safe to train on.")
    parser.add_argument(
        "--no-fall-termination", action="store_true",
        help="Disable height+contact fall termination (tumbling/rolling "
             "corpora put the torso on the floor deliberately).")
