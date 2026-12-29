Samurai
=======

Select ``--robot-name samurai`` for the SOMA-skeleton samurai character. The default asset is
``mjcf/samurai.xml``. This is a fork-specific model.

Default Contract
----------------

* Config: ``protomotions/robot_configs/samurai.py`` (``SamuraiRobotConfig``).
* Structure: 23 bodies, 66 joint DOFs; -Y forward, Z up.
* Control rate: 30 Hz.
* Observation anchor: ``Hips`` (root).
* Target bodies: ``Hips``, ``Head``, ``LeftFoot``, ``RightFoot``, ``LeftHand``, ``RightHand``.

Motion Preparation
------------------

Typical input: SOMA motion. Retarget to this articulation and package the
motions before training.

* :doc:`../user_guide/configuration`: select the robot and customize an experiment.
* :doc:`../tutorials/workflows/custom_robot`: asset and body-mapping contracts.
