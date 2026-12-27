"""LiteBIRD-like inputs for the spin-2 SILC.

A stand-in until the LiteBIRD version of polarisation_maps.py is merged. Only the first two steps
differ from ProcessPolarisationMaps: where the input maps come from, and how they are brought to
the common beam. Wavelets, ILC, synthesis and spectra are inherited unchanged.

Both steps were reconstructed from the products of the run
L129_N1_lam2.0_beam70.5_LiteBIRD_unbeamed_c4_d9_s4_noisePixwin_040_050_068_100_140_235_337:
  * sky maps (made without a beam) are smoothed to the common beam and reduced. This reproduces the
    processed cmb, dust and sync maps of that run.
  * noise is white at the sensitivity of each channel, with the channel beam deconvolved and the
    common beam applied. This reproduces the noise spectra of that run, not its realisation.

Example (one realisation, written under <directory>/polarisation/SILC/):

    from skyclean.silc.litebird_polarisation import LiteBIRDPolarisationPipeline
    LiteBIRDPolarisationPipeline(
        directory="/path/to/data",
        sky_directories=["/path/to/litebird_maps"],
        sky_models={"cmb": "c4", "dust": "d10", "sync": "s5"},
    ).run(["all"])
"""
from pathlib import Path

import numpy as np
import healpy as hp

from .custom_s2wav_bandlimits import BANK, BANK_TAG
from .map_tools import HPTools
from .polarisation_maps import ProcessPolarisationMaps
from .polarisation_pipeline import PolarisationPipeline

# Frequency tag: (channel label, NSIDE of the sky map, beam FWHM [arcmin], sensitivity [uK-arcmin]).
# Beams and polarisation sensitivities: LiteBIRD Collaboration, PTEP 2023, 042F01
# (arXiv:2202.02773), Table 13. For 68 GHz the values are those of the 16 mm pixels.
CHANNELS = {
    "040": ("L1-040", 512, 70.5, 37.42),
    "050": ("L2-050", 512, 58.5, 33.46),
    "068": ("L3-068", 512, 41.6, 19.91),
    "100": ("L4-100", 512, 30.2, 10.34),
    "140": ("L4-140", 512, 23.7, 7.25),
    "235": ("H2-235", 1024, 24.7, 10.79),
    "337": ("H2-337", 1024, 20.9, 21.95),
}

# Component name in the pipeline -> name used in the sky-map file names.
SKY_NAMES = {"cmb": "cmb", "dust": "dust", "sync": "synchrotron"}


class ProcessLiteBIRDMaps(ProcessPolarisationMaps):

    def __init__(self, pipeline):
        # Same attributes as the parent class, without its Planck-only checks and names.
        self.p = pipeline
        self.L = pipeline.lmax + 1
        self.N = pipeline.N_directions
        self.method = pipeline.method
        self.freqs = [str(f).zfill(3) for f in pipeline.frequencies]
        self.realisations = range(pipeline.start_realisation,
                                  pipeline.start_realisation + pipeline.realisations)
        self.components = list(pipeline.components)
        self.wavelet_components = list(pipeline.wavelet_components)
        self.data = Path(pipeline.directory)
        self.target_fwhm = float(pipeline.target_fwhm)
        self.sky_dirs = [Path(d) for d in pipeline.sky_directories]
        self.sky_models = dict(pipeline.sky_models)
        self.noise_seed = int(pipeline.noise_seed)

        self.root = self.data / "polarisation" / "SILC" / (
            f"L{self.L}_N{self.N}_lam{pipeline.lam}_"
            f"beam{self.target_fwhm:g}_LiteBIRD_unbeamed_"
            + "_".join(self.sky_models[c] for c in ("cmb", "dust", "sync"))
            + "_noiseWhite_" + "_".join(self.freqs) + BANK_TAG)
        print(f"LiteBIRD polarisation SILC: wavelet bank '{BANK}', products in {self.root}")

        if self.L < 3 or self.N < 1 or not self.freqs:
            raise ValueError("Need lmax >= 2, N_directions >= 1 and frequencies.")
        if len(set(self.freqs)) != len(self.freqs) or not set(self.freqs) <= set(CHANNELS):
            raise ValueError(f"Use distinct LiteBIRD channels from {sorted(CHANNELS)}.")
        if set(self.components) != {"cmb", "dust", "sync", "noise"} or len(self.components) != 4:
            raise ValueError("This simulation pipeline uses cmb, dust, sync and noise.")
        if "cfn" not in self.wavelet_components or not set(self.wavelet_components) <= set(self.components + ["cfn"]):
            raise ValueError("wavelet_components must include cfn; optionally include individual components.")
        if list(pipeline.ilc_components) != ["cmb"]:
            raise ValueError("Initial implementation supports standard CMB ILC only.")
        if not np.isclose(pipeline.lam, 2.0):
            raise ValueError("The installed custom tiling uses lam_safe=2.0.")
        if set(self.sky_models) != set(SKY_NAMES):
            raise ValueError("sky_models needs a PySM model for cmb, dust and sync.")

    def _input(self, comp, freq, r):
        """Sky map of one component and channel: the first match in sky_directories.
        The sky does not depend on the realisation r; only the noise does."""
        label, nside, _, _ = CHANNELS[freq]
        name = (f"litebird_{SKY_NAMES[comp]}_{self.sky_models[comp]}_uKCMB_"
                f"{label}_nside{nside}.fits")
        for folder in self.sky_dirs:
            if (folder / name).is_file():
                return folder / name
        return self.sky_dirs[0] / name

    # 1. Local sky maps (the noise is generated in step 2).
    def step_download(self):
        paths = {self._input(c, f, 0) for f in self.freqs for c in SKY_NAMES}
        missing = [str(path) for path in sorted(paths) if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing LiteBIRD sky maps:\n" + "\n".join(missing))
        print(f"Found all {len(paths)} required LiteBIRD sky maps.")

    # 2. Sky: smooth to the common beam and reduce. Noise: white, with the beam ratio applied.
    def _noise(self, freq, r):
        _, _, beam_fwhm, sensitivity = CHANNELS[freq]
        lmax = self.L - 1
        nside = HPTools.get_nside_from_lmax(lmax)
        # White noise of `sensitivity` in Q and U has C_ell^EE = C_ell^BB = sensitivity^2.
        white = (sensitivity * 1e-6 * np.radians(1 / 60)) ** 2      # K^2 sr
        common = hp.gauss_beam(np.radians(self.target_fwhm / 60), lmax=lmax, pol=True)[:, 1]
        native = hp.gauss_beam(np.radians(beam_fwhm / 60), lmax=lmax, pol=True)[:, 1]
        amplitude = np.sqrt(white) * common / native
        amplitude[:2] = 0
        rng = np.random.default_rng([self.noise_seed, int(freq), r])
        ell, m = hp.Alm.getlm(lmax)

        def draw():
            alm = (rng.standard_normal(ell.size) + 1j * rng.standard_normal(ell.size)) / np.sqrt(2)
            alm[m == 0] = rng.standard_normal(np.count_nonzero(m == 0))
            return alm * amplitude[ell]

        return hp.alm2map_spin([draw(), draw()], nside=nside, spin=2, lmax=lmax)

    def _process_component(self, comp, freq, r):
        if comp == "noise":
            Q, U = self._noise(freq, r)
        else:
            Q, U, _ = self.read_QU(self._input(comp, freq, r))
            lmax = self.L - 1
            Q, U = HPTools.convolve_and_reduce_polarisation(
                Q, U,
                lmax=lmax,
                nside=HPTools.get_nside_from_lmax(lmax),
                standard_fwhm_rad=np.radians(self.target_fwhm / 60)
            )
        return np.array([Q, U])


class LiteBIRDPolarisationPipeline(PolarisationPipeline):

    def __init__(
        self,
        directory: str,
        sky_directories: list,
        sky_models: dict,
        frequencies: list = tuple(CHANNELS),
        realisations: int = 1,
        start_realisation: int = 0,
        lmax: int = 128,
        N_directions: int = 1,
        lam: float = 2.0,
        target_fwhm: float = 70.5,
        noise_seed: int = 0,
        components: list = ("cmb", "dust", "sync", "noise"),
        wavelet_components: list = ("cfn", "cmb", "dust", "sync", "noise"),
        ilc_components: list = ("cmb",),
        method: str = "jax_cuda",
        visualise: bool = False,
        overwrite: bool = False,
    ):
        self.components = list(components)
        self.wavelet_components = list(wavelet_components)
        self.ilc_components = list(ilc_components)
        self.frequencies = list(frequencies)
        self.realisations = realisations
        self.start_realisation = start_realisation
        self.lmax = lmax
        self.N_directions = N_directions
        self.lam = lam
        self.method = method
        self.visualise = visualise
        self.overwrite = overwrite
        self.directory = directory
        self.spin = 2
        self.target_fwhm = target_fwhm
        self.sky_directories = list(sky_directories)
        self.sky_models = dict(sky_models)
        self.noise_seed = noise_seed

        self.processor = ProcessLiteBIRDMaps(self)
