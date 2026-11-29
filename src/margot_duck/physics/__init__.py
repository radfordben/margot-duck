"""Physics subpackage: BAM M6 XL330 actuator, domain randomization, and VL53L5CX 8x8 ToF."""

from margot_duck.physics.bam import (
    XL330_M6_PARAMS,
    XL330_MAX_CURRENT,
    XL330_MAX_TORQUE,
    BamActuatorConfig,
    BamM6Controller,
    DelayBuffer,
    load_microduck_model,
)
from margot_duck.physics.domain_rand import DomainRandomizer, DRConfig
from margot_duck.physics.tof import ToFConfig, VL53L5CXSensor

__all__ = [
    "BamActuatorConfig",
    "BamM6Controller",
    "DelayBuffer",
    "DomainRandomizer",
    "DRConfig",
    "ToFConfig",
    "VL53L5CXSensor",
    "XL330_M6_PARAMS",
    "XL330_MAX_CURRENT",
    "XL330_MAX_TORQUE",
    "load_microduck_model",
]
