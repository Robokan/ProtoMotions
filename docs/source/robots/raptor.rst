Raptor
======

Select ``--robot-name raptor`` for the Velociraptor creature. The default asset is
``mjcf/raptor.xml``. This is a fork-specific model.

Default Contract
----------------

* Config: ``protomotions/robot_configs/raptor.py`` (``RaptorRobotConfig``).
* Structure: 68 bodies, 201 joint DOFs; -Y forward, Z up.
* Control rate: 15 Hz.
* Observation anchor: ``Hips`` (root).
* Target bodies: ``Hips``, ``Spine1``, ``Head``, ``Jaw``, ``Tail3``, ``Tail5``, ``LeftUpLeg``, ``LeftLeg``, ``LeftFoot``, ``LeftToeBase``, ``RightUpLeg``, ``RightLeg``, ``RightFoot``, ``RightToeBase``, ``LeftArm``, ``LeftHand``, ``RightArm``, ``RightHand``.

Motion Preparation
------------------

Typical input: Keyframed creature animation. Retarget to this articulation and package the
motions before training.

* :doc:`../user_guide/configuration`: select the robot and customize an experiment.
* :doc:`../tutorials/workflows/custom_robot`: asset and body-mapping contracts.
