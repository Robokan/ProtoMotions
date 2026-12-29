Unitree Go2
===========

Select ``--robot-name go2`` for the Unitree Go2 quadruped. The default asset is
``mjcf/go2_nomesh.xml``. This is a fork-specific model.

Default Contract
----------------

* Config: ``protomotions/robot_configs/go2.py`` (``Go2RobotConfig``).
* Structure: 17 bodies, 12 joint DOFs; +X forward, Z up.
* Control rate: 50 Hz.
* Observation anchor: ``base_link``.
* Target bodies: ``base_link``, ``FL_thigh``, ``FL_calf``, ``FL_foot``, ``FR_thigh``, ``FR_calf``, ``FR_foot``, ``RL_thigh``, ``RL_calf``, ``RL_foot``, ``RR_thigh``, ``RR_calf``, ``RR_foot``.

Motion Preparation
------------------

Typical input: Retargeted quadruped mocap (MANN/ASE poselib). Retarget to this articulation and package the
motions before training.

* :doc:`../user_guide/configuration`: select the robot and customize an experiment.
* :doc:`../tutorials/workflows/custom_robot`: asset and body-mapping contracts.
