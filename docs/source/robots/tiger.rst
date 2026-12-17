Tiger
=====

Select ``--robot-name tiger`` for the Tiger creature. The default asset is
``mjcf/tiger.xml``. This is a fork-specific model.

Default Contract
----------------

* Config: ``protomotions/robot_configs/tiger.py`` (``TigerRobotConfig``).
* Structure: 69 bodies, 204 joint DOFs; -Y forward, Z up.
* Control rate: 15 Hz.
* Observation anchor: ``RigPelvis`` (root).
* Target bodies: ``RigPelvis``, ``RigChest``, ``RigHead``, ``RigJaw1``, ``RigTail3``, ``RigTail5``, ``RigLBLeg1``, ``RigLBLeg2``, ``RigLBLegAnkle``, ``RigRBLeg1``, ``RigRBLeg2``, ``RigRBLegAnkle``, ``RigLFLeg1``, ``RigLFLeg2``, ``RigLFLegAnkle``, ``RigRFLeg1``, ``RigRFLeg2``, ``RigRFLegAnkle``.

Motion Preparation
------------------

Typical input: Keyframed creature animation. Retarget to this articulation and package the
motions before training.

* :doc:`../user_guide/configuration`: select the robot and customize an experiment.
* :doc:`../tutorials/workflows/custom_robot`: asset and body-mapping contracts.
