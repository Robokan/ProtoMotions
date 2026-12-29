ANYmal-D
========

Select ``--robot-name anymal_d`` for the ANYbotics ANYmal-D quadruped. The default asset is
``mjcf/anymal_d_nomesh.xml``. This is a fork-specific model.

Default Contract
----------------

* Config: ``protomotions/robot_configs/anymal_d.py`` (``AnymalDRobotConfig``).
* Structure: 17 bodies, 12 joint DOFs; +X forward, Z up.
* Control rate: 50 Hz.
* Observation anchor: ``base``.
* Target bodies: ``base``, ``LF_THIGH``, ``LF_SHANK``, ``LF_FOOT``, ``LH_THIGH``, ``LH_SHANK``, ``LH_FOOT``, ``RF_THIGH``, ``RF_SHANK``, ``RF_FOOT``, ``RH_THIGH``, ``RH_SHANK``, ``RH_FOOT``.

Motion Preparation
------------------

Typical input: Retargeted quadruped mocap (poselib). Retarget to this articulation and package the
motions before training.

* :doc:`../user_guide/configuration`: select the robot and customize an experiment.
* :doc:`../tutorials/workflows/custom_robot`: asset and body-mapping contracts.
