# Ultrasound beamforming and filtering testbed

This repository is for testing different **beamforming strategies** and **filtering strategies** for ultrafast ultrasound imaging (plane-wave compounding and Doppler). You can run each strategy on simulated or real RF data and compare the images it produces.

## What is beamforming?

An ultrasound probe is an array of transducers. It sends a pressure wave into the medium (here, a plane wave tilted at a given angle) and then records the returning echoes on every transducer. That recording is the **RF data**: one time signal per transducer, per transmit angle, per frame.

The raw RF data is not an image yet. Each scatterer's echo reaches every transducer at a slightly different time, depending on its distance to that transducer. **Beamforming** converts the time-domain RF signals into a spatial image of the medium.

### The core concept: delay-and-sum

Each pixel of the image is computed independently:

1. Assume there is a reflector at the pixel's location.
2. For each transducer, compute when the echo from that reflector would arrive: the transmit time (which depends on the plane-wave angle) plus the return time to that transducer.
3. Look up what that transducer actually measured at that delay (with linear interpolation between samples).
4. Sum those values over the transducers, weighting each one with an **apodization** window.

If a reflector really is at that pixel, the delayed signals line up and add constructively, so the pixel is bright. Elsewhere, the signals don't line up and mostly cancel out, and so does random noise. This is **delay-and-sum (DAS)**, the reference beamformer.

**Example.** Take a reflector at a depth of 5 mm, with a speed of sound of 1500 m/s:

- For the transducer directly above it, the echo arrives after about 6.67 µs (5 mm × 2 ÷ 1500 m/s).
- For an off-center transducer, the echo takes slightly longer because it travels a diagonal path.
- When the signals are summed at their correct delays, the reflector "appears" in the image.

### Why objects appear in the same place for every angle

When the same RF scene is beamformed from different transmit angles (for example −15° and 0°), the object appears at the same position in each image. That's because the delays account for the transmit angle. Each angle probes the same physical space from a different direction, and beamforming maps every echo back to where it was reflected. The images from all angles can then be summed (**coherent compounding**) to improve resolution and contrast.

### Beyond delay-and-sum

Changing how echoes are weighted and combined changes the trade-off between resolution, contrast and noise. That is what this repository tests:

| Beamformer | Type string | CPU | GPU | Idea |
|---|---|---|---|---|
| Delay-and-sum | `das` | ✓ | ✓ | Weighted sum of delayed signals |
| Null subtraction imaging | `nsi` | ✓ | ✓ | DAS with three apodizations (`zm` zero-mean, `dc1`/`dc2` with a DC offset); the images are combined as `(dc1 + dc2) / 2 − zm` to narrow the main lobe |
| GCF-weighted NSI | `gcf_nsi` | ✓ | | NSI where the DC offset adapts per pixel using the generalized coherence factor |
| Delay-multiply-and-sum | `dmas` | ✓ | | Sums pairwise products of the delayed signals (signed square root) to suppress incoherent clutter |
| Generalized DMAS | `gdmas` | ✓ | | DAS weighted by a DMAS-based coherence term |

Available apodizations: `rectangle`, `hamming`, `zm`, `dc1` and `dc2`. An empty string means no apodization. DMAS, gDMAS and GCF-NSI don't implement `hamming` and treat it as no apodization.

## Filtering strategies

You can apply filters before beamforming (on RF data, in `002`) or after beamforming (on images, in `004`). They are in [modules/filters.py](modules/filters.py) and [modules/dsp.py](modules/dsp.py):

- **High-pass (Butterworth)** along slow time, to remove static tissue.
- **SVD clutter filter**: removes the largest singular values (tissue) from the space-time data. It can also be combined with the high-pass filter.
- **SVD noise-profile equalization**: estimates the noise field from the smallest singular values and divides by it, to flatten depth-dependent noise.
- **Directional Doppler filtering**: separates positive and negative Doppler frequencies (flow toward or away from the probe).
- **Power Doppler** image computation.
- **Signal processing**: IQ conversion (Hilbert transform), envelope detection, RF interpolation (zero stuffing + FIR low-pass).

## Pipeline

The workflow is a series of numbered notebooks. Each notebook reads a JSON parameter file from [parameters/](parameters/).

| Notebook | Step |
|---|---|
| `000_input_image_generator.ipynb` | Build a synthetic scene of reflectors |
| `001_rf_data_generator.ipynb` | Simulate the RF data that scene would produce |
| `002_pre_bf_processing.ipynb` | Optional IQ conversion, interpolation and RF-domain filters |
| `003_beamforming.ipynb` | Beamform with the chosen strategy (CPU multiprocessing or CUDA) |
| `004_post_bf_processing.ipynb` | Envelope, NSI combination and image-domain filters |
| `005_visualization.ipynb` | Display and compare results |

Real acquisitions (`.mat` or `.npy`) can be fed straight into `002`/`003`. Helper scripts for converting and reordering raw data are in [helper/](helper/).

## Repository layout

```
modules/
  beamforming.py          Beamforming pipeline class (batching, saving)
  preprocessing.py        Pre-beamforming pipeline class
  apodization.py          Apodization windows
  filters.py, dsp.py      Filtering and signal-processing functions
  beamformers/            DAS, DAS_gpu, DMAS, gDMAS, GCF_NSI (+ shared helpers in common.py)
  handlers/               Beamformer selection and multiprocessing handler
parameters/               JSON acquisition / image parameter files
helper/                   Data conversion scripts (Python, MATLAB, shell)
resources/                Reference papers and tutorials
tests/                    Experiment notebooks
```

## Environment

The code uses Python 3 with `numpy`, `scipy`, `numba` (including `numba.cuda` for the GPU beamformer), `matplotlib` and `kneed`. Here it runs in the `beamformer` conda environment:

```powershell
conda activate beamformer
```
