import numpy as np
from numba import njit

from modules.apodization import find_object_effective_aperture
from modules.beamformers.common import apodization_wrapper, delay_value, sign


class Dmas:
    def __init__(
        self,
        nsi_dc_offset,
        params,
        sampling_rate,
        samples,
        nx,
        nz,
        using_real_data,
        interpolate_data,
        bf_dtype,
        debug,
    ):
        self.nsi_dc_offset = nsi_dc_offset
        self.nx = nx
        self.nz = nz
        self.dx = params["image"]["dx"]
        self.dz = params["image"]["dz"]
        self.x0 = params["image"]["x0"]
        self.z0 = params["image"]["z0"]
        # multiply delay by the interpolation factor to keep it consistent
        self.delay0 = (
            params["rf"]["delay0"] * params["rf"]["interpolation_factor"]
            if interpolate_data
            else params["rf"]["delay0"]
        )
        self.pitch = params["array"]["pitch"]
        self.c = params["rf"]["C"]
        self.array_length = params["array"]["length"]
        self.samples = samples
        self.sampling_rate = sampling_rate
        self.aperture = params["array"]["aperture"]
        self.using_real_data = using_real_data
        self.bf_dtype = bf_dtype
        self.debug = debug
        self.angles = params["rf"]["angles"]

        print("Initialized DMAS beamformer - CPU")

    @staticmethod
    @njit(parallel=True)
    def _dmas_beamforming(
        rf,
        nx,
        nz,
        dx,
        dz,
        x0,
        z0,
        delay0,
        pitch,
        c,
        array_length,
        samples,
        sampling_rate,
        aperture,
        apodization_function,
        nsi_dc_offset,
        using_real_data,
        frames,
        bf_dtype,
        debug,
        angles,
    ):

        fixed_delay = delay0 / c

        bf = np.zeros((nz, nx, len(angles), frames), dtype=bf_dtype)

        cos_angles = [np.cos(angle * np.pi / 180) for angle in angles]
        sin_angles = [np.sin(angle * np.pi / 180) for angle in angles]

        t0_delay = [fixed_delay for _ in range(len(angles))]

        if using_real_data:
            t0_delay = [
                t0_delay[i] + ((array_length * pitch) * sin_angle / c) * (angles[i] < 0)
                for i, sin_angle in enumerate(sin_angles)
            ]
        min_t0_delay = min(t0_delay)  # only used in the debug output

        if debug:
            print("\n" + "=" * 60)
            print(f"✓ BEAMFORMING CONFIGURATION:")
            print(f"  • Resolution: {nx} x {nz}")
            print(f"  • Acquisition depth:", 2, "m", f"({nz} samples)")
            print(f"  • Fixed delay:", fixed_delay, "s", delay0, "m")
            print(f"  • Delays: ", t0_delay, " - Min delay: ", min_t0_delay, "s")
            print(
                f"  • Array length:",
                array_length * pitch,
                "m",
                f"({nx} samples)",
            )
            print(f"  • Apodization: {apodization_function}")
            print(f"  • Processing {len(angles)} angle(s)")
            print("-" * 60)

        for h in range(0, frames):  # for each frame
            if debug:
                print(f"  ↳ Processing frame", h + 1, f"[{h+1}/{frames}]")

            for i in range(0, len(angles)):  # for each angle
                if debug:
                    print(
                        f"    ↳ Processing angle",
                        angles[i],
                        "°",
                        f"[{i+1}/{len(angles)}]",
                    )

                for j in range(0, nx):  # for each lateral res sample

                    for k in range(0, nz):  # for vertical res sample

                        # account for initial depth / same goes for x0
                        depth = dz * k + z0
                        position = dx * j + x0

                        (
                            effective_array_length,
                            transducers_in_effective_array,
                            first_transducer,
                        ) = find_object_effective_aperture(
                            position, depth, aperture, array_length, pitch
                        )
                        apodization = apodization_wrapper(
                            apodization_function,
                            first_transducer,
                            transducers_in_effective_array,
                            effective_array_length,
                            array_length,
                            position,
                            0.5,
                            pitch,
                            nsi_dc_offset,
                        )

                        for l in range(
                            first_transducer,
                            first_transducer + transducers_in_effective_array - 1,
                        ):  # for transducers in effective array

                            interpolated_value1 = delay_value(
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
                                i,
                                l,
                                h,
                            )

                            interpolated_value1 = sign(interpolated_value1) * np.sqrt(
                                abs(interpolated_value1)
                            )

                            for m in range(
                                l + 1,
                                first_transducer + transducers_in_effective_array,
                            ):

                                interpolated_value2 = delay_value(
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
                                    i,
                                    m,
                                    h,
                                )

                                interpolated_value2 = sign(
                                    interpolated_value2
                                ) * np.sqrt(abs(interpolated_value2))

                                bf[k, j, i, h] += (
                                    interpolated_value1
                                    * interpolated_value2
                                    * apodization[l]
                                )

        if debug:
            print("-" * 60)
            print(f"✓ BEAMFORMING COMPLETE")
            print(f"  • Output shape: ", bf.shape)
            print("=" * 60 + "\n")
        return bf

    def beamforming(self, rf, frames, apodization_function):
        return self._dmas_beamforming(
            rf,
            self.nx,
            self.nz,
            self.dx,
            self.dz,
            self.x0,
            self.z0,
            self.delay0,
            self.pitch,
            self.c,
            self.array_length,
            self.samples,
            self.sampling_rate,
            self.aperture,
            apodization_function,
            self.nsi_dc_offset,
            self.using_real_data,
            frames,
            self.bf_dtype,
            self.debug,
            self.angles,
        )

    # kept for backwards compatibility
    beamforming_dmas = beamforming
