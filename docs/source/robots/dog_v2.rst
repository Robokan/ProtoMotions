dm_control dog
==============

Select ``--robot-name dog_v2`` for the dm_control dog, BVH-matched cylinder skeleton. The default asset is
``mjcf/dog_v2_bones.xml``. This is a fork-specific model.

Default Contract
----------------

* Config: ``protomotions/robot_configs/dog_v2.py`` (``DogV2RobotConfig``).
* Structure: 21 bodies, 60 joint DOFs; -X forward, Z up.
* Control rate: 50 Hz.
* Observation anchor: ``trunk``.
* Target bodies: ``trunk``, ``Spine1``, ``Head``, ``LeftUpLeg``, ``LeftLeg``, ``LeftFoot``, ``RightUpLeg``, ``RightLeg``, ``RightFoot``, ``LeftShoulder``, ``LeftArm``, ``LeftForeArm``, ``LeftHand``, ``RightShoulder``, ``RightArm``, ``RightForeArm``, ``RightHand``.

Motion Preparation
------------------

Typical input: MANN BVH dog library. Retarget to this articulation and package the
motions before training.

* :doc:`../user_guide/configuration`: select the robot and customize an experiment.
* :doc:`../tutorials/workflows/custom_robot`: asset and body-mapping contracts.
