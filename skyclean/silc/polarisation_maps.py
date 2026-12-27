"""Spin-2 SILC implementation for the existing Skyclean pipeline.

The controller passes its configuration to ProcessPolarisationMaps.
No temperature code is changed. Requires the local, custom-bandlimit S2WAV.
"""
from importlib.resources import path
from pathlib import Path
from functools import cached_property
import warnings

import numpy as np
import healpy as hp
import s2fft
import s2wav
from astropy.io import fits
from jax import config
from s2wav import samples

from .custom_s2wav_bandlimits import BANK, BANK_TAG, SCAL_ELL_CUT
from .harmonic_response import SimpleHarmonicWindows
from .ilc import SILCTools, ell_peak, lam_list
from .map_tools import HPTools, SamplingConverters
from .power_spec import PowerSpectrumTT

config.update("jax_enable_x64", True)

class ProcessPolarisationMaps:
    def __init__(self, pipeline):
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
        self.cmb_dir = Path(getattr(pipeline, "cmb_directory",
            "/Scratch/agnes/home_storage/Clean_CMB/CMB_realizations"))
        self.target_fwhm = float(getattr(pipeline, "target_fwhm", 5.0))

        self.beam_dir = self.data / "polarisation" / "beams" / "PR3"
        # The wavelet bank (SKYCLEAN_BANK) sets the bands of every step below, so its tag is part of the folder name,
        # as in the temperature products ("" for the default bank).
        self.root = self.data / "polarisation" / "SILC" / (
            f"L{self.L}_N{self.N}_lam{pipeline.lam}_"
            f"beam{self.target_fwhm:g}_RIMO_PR3_"
            + "_".join(self.freqs) + BANK_TAG)
        print(f"Polarisation SILC: wavelet bank '{BANK}', products in {self.root}")
        
        if self.L < 3 or self.N < 1 or not self.freqs:
            raise ValueError("Need lmax >= 2, N_directions >= 1 and frequencies.")
        if len(set(self.freqs)) != len(self.freqs) or not set(self.freqs) <= {
            "030", "044", "070", "100", "143", "217", "353"
        }:
            raise ValueError("Use distinct Planck polarisation frequencies (030–353).")
        
        if set(self.components) != {"cmb", "dust", "sync", "noise"} or len(self.components) != 4:
            raise ValueError("This initial simulation pipeline uses cmb, dust, sync and noise.")
        if "cfn" not in self.wavelet_components or not set(self.wavelet_components) <= set(self.components + ["cfn"]):
            raise ValueError("wavelet_components must include cfn; optionally include individual components.")
        if list(pipeline.ilc_components) != ["cmb"]:
            raise ValueError("Initial implementation supports standard CMB ILC only.")
        if not np.isclose(pipeline.lam, 2.0):
            raise ValueError("The installed custom tiling uses lam_safe=2.0.")

    def _save(self, path, array):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.asarray(array))

    def _input(self, comp, freq, r):
        if comp == "cmb":
            return self.cmb_dir / f"febecop_ffp10_lensed_scl_cmb_{freq}_mc_{r:04d}.fits"
        if comp == "noise":
            return self.data / "CMB_realisations" / f"noise_f{freq}_r{r:05d}.fits"
        return self.data / "CMB_realisations" / f"{comp}_f{freq}.fits"

    def _path(self, stage, r, comp, freq=None, scale=None):
        name = f"{comp}_r{r:04d}"
        if freq is not None:
            name += f"_f{freq}"
        if scale is not None:
            name += f"_s{scale:02d}"
        return self.root / stage / (name + ".npy")

    # 1. Existing local FFP10 inputs (no PLA request).
    def step_download(self):
        paths = {self._input(c, f, r) for r in self.realisations
                 for f in self.freqs for c in self.components}
        missing = [str(path) for path in sorted(paths) if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing FFP10 inputs:\n" + "\n".join(missing))
        print(f"Found all {len(paths)} required FFP10 files.")

    # 2. Q/U -> spin-2 alms -> beam harmonisation -> MW-sampled P.
    @staticmethod
    def read_QU(path):
        header = fits.getheader(path, 1)
        Q, U = hp.read_map(str(path), field=(1, 2), nest=False, dtype=np.float64)
        names = [str(header.get(f"TTYPE{i}", "")).upper() for i in (2, 3)]
        if not names[0].startswith("Q") or not names[1].startswith("U"):
            raise ValueError(f"Expected Q/U fields: {path}: {names}")
        for field in (Q, U):
            if not np.all(np.isfinite(field)) or np.any(hp.mask_bad(field)):
                raise ValueError(f"Invalid or masked pixels: {path}")
        units = [str(header.get(f"TUNIT{i}", "")).strip().lower().replace("µ", "u")
                 for i in (2, 3)]
        factors = {"k_cmb": 1., "k": 1., "uk_cmb": 1e-6, "uk": 1e-6,
                   "muk_cmb": 1e-6}
        if "febecop_ffp10_lensed_scl_cmb_" in str(path):
            units = [u if u else "k_cmb" for u in units]
        if any(u not in factors for u in units):
            raise ValueError(f"Unverified polarisation units in {path}: {units}")
        Q *= factors[units[0]]
        U *= factors[units[1]]
        conv = str(header.get("POLCCONV", header.get("POLCONV", ""))).strip().upper()
        if conv == "IAU":
            U *= -1
        elif conv != "COSMO":
            if conv:
                raise ValueError(f"Unknown polarisation convention {conv}: {path}")
            warnings.warn("Missing polarisation convention; assuming Planck COSMO.")
        coord = str(header.get("COORDSYS", "")).strip().upper()
        if coord and coord not in ("G", "GALACTIC"):
            raise ValueError(f"Expected Galactic maps, found {coord}: {path}")
        if not coord:
            warnings.warn("Missing COORDSYS; assuming Galactic Planck maps.")
        return Q, U, header

    def _to_EB(self, P_alm):
        # a_-2(l,m) = (-1)^m conj(a_+2(l,-m)).
        m = np.arange(-self.L + 1, self.L)
        minus = np.where(m % 2 == 0, 1, -1)[None, :] * P_alm[:, ::-1].conj()
        E = -(P_alm + minus) / 2
        B = 1j * (P_alm - minus) / 2
        return (SamplingConverters.mw_alm_2_hp_alm(E, self.L - 1),
                SamplingConverters.mw_alm_2_hp_alm(B, self.L - 1))

    def _sht(self, field, L, spin):
        return np.asarray(s2fft.forward(field, L=L, spin=spin, sampling="mw",
                          method=self.method, spmd=False, reality=False))

    def _isht(self, alm, L, spin):
        return np.asarray(s2fft.inverse(alm, L=L, spin=spin, sampling="mw",
                          method=self.method, spmd=False, reality=False))

    def _process_component(self, comp, freq, r):

        Q, U, _ = self.read_QU(self._input(comp, freq, r))

        lmax = self.L - 1
        nside = HPTools.get_nside_from_lmax(lmax)
        standard_fwhm_rad = np.radians(self.target_fwhm / 60)

        # CMB and noise
        if comp in {"cmb", "noise"}:

            beam_path = None
            if freq not in {"030", "044", "070"}:
                beam_path = self.beam_dir / (
                    f"Bl_TEB_R3.01_fullsky_{freq}x{freq}.fits"
                )

            Q, U = HPTools.deconvolve_and_convolve_and_reduce_polarisation(
                Q, U,
                lmax=lmax,
                nside=nside,
                frequency=freq,
                standard_fwhm_rad=standard_fwhm_rad,
                beam_path=beam_path,
                hfi_is_power=getattr(self.p, "hfi_is_power", None)
            )

        # Foregrounds
        else:

            Q, U = HPTools.convolve_and_reduce_polarisation(
                Q, U,
                lmax=lmax,
                nside=nside,
                standard_fwhm_rad=standard_fwhm_rad
            )

        return np.array([Q, U])
    
    def step_process(self):
    
        self.step_download()
        nside = HPTools.get_nside_from_lmax(self.L - 1)

        for r in self.realisations:
            for freq in self.freqs:
                cfn = np.zeros((2, hp.nside2npix(nside)), dtype=np.float64)

                for comp in self.components:
                    path = self._path("processed", r, comp, freq)

                    if path.exists() and not self.p.overwrite:
                        QU = np.load(path)
                    else:
                        QU = self._process_component(comp, freq, r)
                        self._save(path, QU)

                    cfn += QU

                self._save(self._path("processed", r, "cfn", freq), cfn)
                print(f"Processed r={r:04d}, {freq} GHz")


    # 3. Reuse Skyclean's radial and directional filters with spin=2.
    @cached_property
    def filter_bank(self):
        Ls = samples.scal_bandlimit(self.L, 0, 2.0, True)
        # same scaling cut as the temperature filters (the original line used float(Ls))
        psi, phi = SimpleHarmonicWindows.build_s2wav_filters(
            self.L, ell_peak, lam_list, N_directions=self.N, scal_ell_cut=SCAL_ELL_CUT)
        psi = np.array(psi, dtype=np.complex128)
        phi = np.array(phi, dtype=np.complex128)
        psi[:, :2, :] = 0
        phi[:2] = 0
        if psi.shape != (samples.j_max(self.L, 2.0) + 1, self.L, 2 * self.L - 1):
            raise ValueError("Custom filter bank and installed S2WAV band-limits disagree.")
        if np.any(np.abs(phi[Ls:]) > 1e-10):
            raise ValueError("Scaling filter exceeds its installed sampling band-limit.")
        for j in range(len(psi)):
            Lj, Nj, L0j = samples.LN_j(self.L, j, self.N, 2.0, True)
            if (np.any(np.abs(psi[j, Lj:]) > 1e-10)
                    or np.any(np.abs(psi[j, :L0j]) > 1e-10)
                    or np.any(np.abs(psi[j, :, :self.L-Nj]) > 1e-10)
                    or np.any(np.abs(psi[j, :, self.L-1+Nj:]) > 1e-10)):
                raise ValueError(f"Filter j={j} exceeds installed S2WAV support.")
        ell = np.arange(self.L)
        response = (4*np.pi*np.abs(phi)**2 + 8*np.pi**2*np.sum(np.abs(psi)**2, axis=(0, 2))) / (2*ell+1)
        if not np.allclose(response[2:], 1., atol=1e-6, rtol=0):
            raise ValueError("Custom filters do not give unit harmonic response for ell >= 2.")
        return psi, phi

    @property
    def scales(self):
        return range(len(self.filter_bank[0]) + 1)  # 0=scaling; 1..J+1=wavelets

    def step_wavelets(self):
        for r in self.realisations:
            for freq in self.freqs:
                for comp in self.wavelet_components:
                    paths = [self._path("wavelets", r, comp, freq, s) for s in self.scales]
                    if not self.p.overwrite and all(p.exists() for p in paths):
                        continue
                    Q, U = np.load(self._path("processed", r, comp, freq))

                    P = SamplingConverters.hp_polarisation_2_mw_map(
                        Q, U, lmax=self.L - 1, method=self.method
                    )
                    wav, scal = s2wav.analysis(P, L=self.L, N=self.N, J_min=0,
                        lam=2., spin=2, sampling="mw", reality=False, filters=self.filter_bank)
                    # Scaling is a spin-2 S^2 map. Do not tile it as a Wigner cube.
                    bands = [scal, *wav]
                    if len(bands) != len(paths):
                        raise ValueError("Unexpected number of wavelet bands.")
                    for path, band in zip(paths, bands):
                        self._save(path, band)
                    print(f"Wavelets r={r:04d}, {freq} GHz, {comp}")

    # 4. Complex ILC. Reuse the SO(3) doubling and trimming as written.
    def _double(self, band, scale):
        if scale != 0:
            if band.ndim != 3:
                raise ValueError("Expected directional Wigner cube, including for N=1.")
            return SILCTools.Single_Map_doubleworker(band, self.method)
        L = band.shape[0]
        H = 2 * L - 1
        alm = self._sht(band, L, spin=2)
        padded = np.zeros((H, 2 * H - 1), dtype=np.complex128)
        padded[:L, H-L:H+L-1] = alm
        return self._isht(padded, H, spin=2)

    def _trim(self, band, scale, r):
        if scale != 0:
            _, result = SILCTools.trim_to_original(band, scale, r, self.method,
                path_template=None, component=None, extract_comp=None, lmax=self.L-1)
            return np.asarray(result)
        H = band.shape[0]
        L = (H + 1) // 2
        alm = self._sht(band, H, spin=2)
        return self._isht(alm[:L, H-L:H+L-1], L, spin=2)

    def _fwhm(self, scale):
        # Same mode-count prescription as temperature; use actual spin filter.
        # This locality choice is a starting heuristic, not a calibrated spin-2 ILC bias.
        psi, phi = self.filter_bank
        ell = np.arange(self.L)
        if scale == 0:
            h2 = 4*np.pi*np.abs(phi)**2/(2*ell+1)
        else:
            h2 = 8*np.pi**2*np.sum(np.abs(psi[scale-1])**2, axis=-1)/(2*ell+1)
        S = np.sum((2*ell+1)*h2)
        if S <= 0:
            raise ValueError(f"Empty filter band {scale}.")
        sigma2 = 2*(len(self.freqs)-1)/(0.01*S)
        return SILCTools.fwhm_from_sigma2(sigma2)

    def _weights(self, doubled, scale):
    
        maps = [doubled[(f, scale)] for f in self.freqs]
        H = maps[0].shape[-2]

        beam = SILCTools._cached_gauss_beam(
            H, self._fwhm(scale)
        )
        # Scaling coefficients
        if scale == 0:
            R = SILCTools.calculate_covariance_matrix_polarisation(
                maps, beam, method=self.method
            )
            return SILCTools.compute_weights_polarisation(R)

        # Wavelet coefficients
        D = maps[0].shape[0]
        weights = []

        for d in range(D):
            R = SILCTools.calculate_covariance_matrix_polarisation(
                [m[d] for m in maps],
                beam,
                method=self.method
            )
            weights.append(
                SILCTools.compute_weights_polarisation(R)
            )
            del R

        return np.stack(weights, axis=0)

    def step_ilc(self):
        for r in self.realisations:
            for scale in self.scales:
                outputs = [self._path("cleaned_wavelets", r, comp, scale=scale)
                           for comp in self.wavelet_components]
                wp = self._path("weights", r, "cfn", scale=scale)
                if not self.p.overwrite and wp.exists() and all(p.exists() for p in outputs):
                    continue
                doubled = {(f, scale): self._double(np.load(
                    self._path("wavelets", r, "cfn", f, scale)), scale) for f in self.freqs}
                weights = self._weights(doubled, scale)
                self._save(wp, weights)
                # Reuse temperature weighted sum. The same weights clean each component.
                for comp, path in zip(self.wavelet_components, outputs):
                    if comp == "cfn":
                        source = doubled
                    else:
                        source = {(f, scale): self._double(np.load(
                            self._path("wavelets", r, comp, f, scale)), scale) for f in self.freqs}
                    clean = SILCTools.create_doubled_ILC_map(self.freqs, scale, weights, source)
                    self._save(path, self._trim(clean, scale, r))
                print(f"Complex ILC r={r:04d}, scale={scale}")

    # 5. Spin-2 synthesis, then E/B decomposition with no second spin transform.
    def step_synthesis(self):
        for r in self.realisations:
            for comp in self.wavelet_components:
                path = self._path("synthesis", r, comp)
                ebpath = self._path("EB_alms", r, comp)
                if not self.p.overwrite and path.exists() and ebpath.exists():
                    continue
                bands = [np.load(self._path("cleaned_wavelets", r, comp, scale=s)) for s in self.scales]
                P = np.asarray(s2wav.synthesis(bands[1:], f_scal=bands[0], L=self.L,
                    N=self.N, J_min=0, lam=2., spin=2, sampling="mw",
                    reality=False, filters=self.filter_bank))
                E, B = self._to_EB(self._sht(P, self.L, spin=2))
                self._save(path, P)  # Q=P.real, U=P.imag, on MW grid
                self._save(ebpath, [E, B])
                print(f"Synthesised r={r:04d}, {comp}")

    # 6. Ordinary scalar auto/cross spectra of the reconstructed E and B.
    def step_power_spec(self):
        ell = np.arange(self.L)
        for r in self.realisations:
            for comp in self.wavelet_components:
                path = self._path("spectra", r, comp).with_suffix(".npz")
                if path.exists() and not self.p.overwrite:
                    continue
                E, B = np.load(self._path("EB_alms", r, comp))
                EE = hp.alm2cl(E)
                BB = hp.alm2cl(B)
                EB = hp.alm2cl(E, B)
                Dl = {f"Dl_{name}": PowerSpectrumTT.cl_to_Dl(ell, cl, input_unit="K")
                      for name, cl in (("EE", EE), ("BB", BB), ("EB", EB))}
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, ell=ell, EE=EE, BB=BB, EB=EB, **Dl)
                if self.p.visualise:
                    import matplotlib.pyplot as plt
                    for name in ("EE", "BB", "EB"):
                        plt.plot(ell[2:], Dl[f"Dl_{name}"][2:], label=name)
                    plt.xlabel(r"$\ell$")
                    plt.ylabel(r"$D_\ell\ [\mu K^2]$")
                    plt.legend()
                    plt.show()
                print(f"Saved EE, BB, EB: {path}")
