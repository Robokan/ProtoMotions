Atlas
=====

Select ``--robot-name atlas`` for the Atlas humanoid rig. The default asset is
``mjcf/atlas.xml``. This is a fork-specific model.

Default Contract
----------------

* Config: ``protomotions/robot_configs/atlas.py`` (``AtlasRobotConfig``).
* Structure: 33 bodies, 30 joint DOFs; -Y forward, Z up.
* Control rate: 30 Hz.
* Observation anchor: ``Hip`` (root).
* Target bodies: ``Hip``, ``Head``, ``Foot_L``, ``Foot_R``, ``Hand1_L``, ``Hand1_R``.

Motion Preparation
------------------

Typical input: SOMA-family motion retargeted to Atlas. Retarget to this articulation and package the
motions before training.

* :doc:`../user_guide/configuration`: select the robot and customize an experiment.
* :doc:`../tutorials/workflows/custom_robot`: asset and body-mapping contracts.
