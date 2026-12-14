"""Numba helpers shared by the CPU beamformers (DMAS, gDMAS, GCF-NSI)."""

import numpy as np
from numba import njit

from modules.apodization import (
    generate_rectangle_apodization,
    generate_zm_apodization,
)


@njit()
def delay_value(
    rf,
    depth,
    position,
    pitch,
    c,
    cos_angles,
    sin_angles,
    t0_delay,
    samples,
    sampling_rate,
    current_angle,
    current_transducer,
    current_frame,
):
    """
    Calculate the interpolated delay value for a given depth, position, and angle

    Parameters:
    -----------
    param rf: RF data matrix
    param depth: Depth of the object in meters
    param position: Lateral position of the object in meters
    param pitch: Pitch of the transducer array in meters
    param c: Speed of sound in the medium in m/s
    param cos_angles: List of cosine values for the angles
    param sin_angles: List of sine values for the angles
    param t0_delay: Initial delay values for each angle
    param samples: Total number of samples in the RF data
    param sampling_rate: Sampling rate in Hz
    param current_angle: Index of the current angle being processed
    param current_transducer: Index of the current transducer being processed
    param current_frame: Index of the current frame being processed

    Returns:
    -----------
    return: Interpolated delay value for the given parameters
    """
    i = current_angle
    l = current_transducer
    h = current_frame

    interpolated_value = 0

    delay = (
        (depth * cos_angles[i] + position * sin_angles[i])
        + (np.sqrt(depth**2 + (l * pitch - position) ** 2))
    ) / c - t0_delay[i]  # delay in s

    exact_delay_idx_float = delay * sampling_rate

    # linear interpolation between the two nearest samples for better accuracy
    idx_floor = int(np.floor(exact_delay_idx_float))  # x0
    idx_ceil = idx_floor + 1  # x1

    if 0 <= idx_floor and idx_ceil < samples:

        weight_ceil = exact_delay_idx_float - idx_floor  # weight for y1
        weight_floor = idx_ceil - exact_delay_idx_float  # weight for y0

        val_floor = rf[idx_floor, l, i, h]  # y0
        val_ceil = rf[idx_ceil, l, i, h]  # y1

        interpolated_value = (weight_floor * val_floor) + (weight_ceil * val_ceil)  # y

    return interpolated_value


@njit()
def sign(x):
    if x != 0:
        return x / abs(x)
    else:
        return 0


@njit()
def apodization_wrapper(
    apodization_function,
    first_transducer,
    transducers_in_effective_array,
    effective_array_length,
    array_length,
    current_position,
    amount_kept,
    pitch,
    nsi_dc_offset,
    offset=0,
    mirror=False,
):
    """
    Same as modules.apodization.apodization_wrapper, but without the "hamming"
    case: these beamformers fall back to no apodization (all ones) for it.
    """
    match apodization_function:
        case "zm":
            return generate_zm_apodization(
                first_transducer,
                transducers_in_effective_array,
                array_length,
                offset=0,
                mirror=False,
            )
        case "dc1":
            return generate_zm_apodization(
                first_transducer,
                transducers_in_effective_array,
                array_length,
                offset=nsi_dc_offset,
                mirror=False,
            )
        case "dc2":
            return generate_zm_apodization(
                first_transducer,
                transducers_in_effective_array,
                array_length,
                offset=nsi_dc_offset,
                mirror=True,
            )
        case "rectangle":
            return generate_rectangle_apodization(
                current_position,
                effective_array_length,
                array_length,
                amount_kept,
                pitch,
                offset=0,
            )
        case _:  # "" or unknown name: no apodization
            return np.ones(array_length)
