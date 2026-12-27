import argparse
import os
import time
import numpy as np
import jax
import subprocess, sys
import s2wav.filters as filters
from typing import Literal

from .download import DownloadData
from .map_processing import ProcessMaps
from .file_templates import FileTemplates, pixel_ps_component_name, mixture_tagged_component, register_mixture_component_template
from .ilc import ProduceSILC  
from .power_spec import MapAlmConverter, PowerSpectrumTT, PowerSpectrumCrossTT
from .mixing_matrix_constraint import SpectralVector
from .custom_s2wav_bandlimits import j_max_silc, BANK_TAG
from .utils import foreground_tag, ilc_mode, normalise_deproject


class Pipeline:
    """Run the SILC pipeline in discrete steps: download → process → wavelets → ilc."""
    # components of the SO mock sky (--sim SO): LAMBDA so_v3 maps, the pipeline's own CMB realisations, white noise
    SO_COMPONENTS = ("cmb", "noise", "ksz", "tsz", "cib", "radio", "dust", "lowfreq_galactic", "all")

    def __init__(
        self,
        components: list,
        wavelet_components: list,
        ilc_components: list,
        frequencies: list,
        realisations: int,
        start_realisation: int = 0,
        lmax: int = 1024,
        N_directions: int = 1,
        lam: float = 2.0,
        method: str = "jax_cuda",
        visualise: bool = False,
        save_ilc_intermediates: bool = True,
        overwrite: bool = False,
        directory: str = "data/",
        F = None,
        reference_vectors = None,
        nsamp: float = 1200, 
        # for adding extra point-source-like features:
        ps_injection_mode: Literal["circular_ps", "pixel_ps"] = "pixel_ps",
        ps_component: str = "strongirps",
        # for 'circular_ps' usage: 
        n_points: int | None = 10,
        match_n_points_to_target_density: bool = False,
        lon_range: tuple[float, float] | None = None,
        brightness_percentile: tuple[float, float] | None = (75.0, 100.0),
        mode: Literal["random", "brightest"] = "random",
        random_seed: int = 1,
        ps_radius_range: tuple[float, float] = (1.0, 1.0),
        ps_brightness_scale: float = 1.0,
        # cILC, pcILC
        deproject: list | None = None,
        pcilc_eps: float | None = None,
        # topology
        topology: str | None = None,
        # "Planck" (default) or "SO" (Simons Observatory LAT mock maps: download, process and wavelet steps)
        sim: str = "Planck",
    ):
        self.components = components
        self.wavelet_components = wavelet_components
        self.ilc_components = ilc_components
        self.frequencies = frequencies
        self.realisations = realisations
        self.start_realisation = start_realisation
        self.lmax = lmax
        self.N_directions = N_directions
        self.lam = lam
        self.method = method
        self.visualise = visualise
        self.save_ilc_intermediates = save_ilc_intermediates
        self.overwrite = overwrite
        self.directory = directory
        # components deprojected by the constrained ILC (cILC), e.g. ["tsz"]; None/[] -> plain ILC
        self.deproject = normalise_deproject(deproject)
        self.F = F
        self.reference_vectors = reference_vectors
        self.F_source = "theory"
        self.F_kwargs = {}
        #self.scales = scales
        self.lam_str = f"{lam:.1f}" 
        self.nsamp = nsamp
        self.ps_component = ps_component
        self.n_points = None if n_points is None else int(n_points)
        self.match_n_points_to_target_density = bool(match_n_points_to_target_density)
        self.lon_range = lon_range
        self.brightness_percentile = brightness_percentile
        self.mode = mode
        self.random_seed = int(random_seed)
        self.ps_radius_range = tuple(ps_radius_range)
        self.ps_brightness_scale = float(ps_brightness_scale)
        self.ps_injection_mode = ps_injection_mode

        

        # pcILC tolerance |w^T b| <= eps on the single deprojected component; None -> cILC (exact null)
        self.pcilc_eps = None if pcilc_eps is None else float(pcilc_eps)
        ilc_mode(deproject=self.deproject, pcilc_eps=self.pcilc_eps)  # validate the combination up front
        self.sim = str(sim).strip().lower()
        if self.sim not in {"planck", "so"}:
            raise ValueError(
                f"Unknown sim='{sim}'. "
                "Allowed values are 'Planck' and 'SO'."
            )
        if self.sim == "so":
            # SO products carry so_ names, not a foreground-mixture tag; the SO component names are checked instead
            unknown = [c for c in components if c not in self.SO_COMPONENTS]
            if unknown:
                raise ValueError(f"Unknown SO component(s) {unknown}: expected any of {list(self.SO_COMPONENTS)}.")
            self.mixture_tag = ""
        else:
            self.mixture_tag = foreground_tag(components)  # validates component names up front; "" for the full FFP10 set (plain cfn)

        self.topology = topology

    def _tagged(self, comp: str) -> str:
        """CFN-type product name with the foreground tag of self.components (cfn -> cfn-a1-d3-f1-s1); other names unchanged."""
        if self.sim == "so":
            return comp  # SO products are told apart by their so_ file names
        return mixture_tagged_component(comp, self.components)

    # -------------------------
    # Steps
    # -------------------------
    def step_download(self):
        print(f"--- STARTING DATA DOWNLOAD ---")
        for d in jax.devices():
            ms = d.memory_stats()
            print(f"Device {d.id}:",
                  f"bytes_in_use={ms['bytes_in_use']}",
                  f"peak_bytes_in_use={ms['peak_bytes_in_use']}",
                  f"bytes_limit={ms['bytes_limit']}",
                  f"largest_free_chunk={ms.get('largest_free_chunk', 'n/a')}",
                  f"num_allocs={ms.get('num_allocs', 'n/a')}")
            
        downloader = DownloadData(
            self.components,
            self.frequencies,
            self.realisations,
            start_realisation=self.start_realisation,
            directory=self.directory,
            sim=self.sim,
        )
        downloader.download_all()

    def step_process(self):
        print("--- PROCESSING CFNs AND TOTAL MAP CFN ---")
        for d in jax.devices():
           ms = d.memory_stats()
           print(f"Device {d.id}:",
                 f"bytes_in_use={ms['bytes_in_use']}",
                 f"peak_bytes_in_use={ms['peak_bytes_in_use']}",
                 f"bytes_limit={ms['bytes_limit']}",
                 f"largest_free_chunk={ms.get('largest_free_chunk', 'n/a')}",
                 f"num_allocs={ms.get('num_allocs', 'n/a')}")
        processor = ProcessMaps(
            self.components,
            self.wavelet_components,
            self.frequencies,
            self.realisations,
            start_realisation=self.start_realisation,
            desired_lmax=self.lmax,
            directory=self.directory,
            method=self.method,
            overwrite=self.overwrite,
            ps_component = self.ps_component, 
            n_points = self.n_points,
            match_n_points_to_target_density = self.match_n_points_to_target_density,
            lon_range = self.lon_range,
            lat_range = (-90.0, 90.0),
            brightness_percentile = self.brightness_percentile,
            mode = self.mode,
            random_seed = self.random_seed,
            ps_radius_range = self.ps_radius_range,
            ps_brightness_scale = self.ps_brightness_scale,
            ps_injection_mode = self.ps_injection_mode,
            topology=self.topology,
            sim=self.sim,
        )
        processor.produce_and_save_maps()

    def step_wavelets(self):
        print("--- PRODUCING WAVELET TRANSFORMS ---")
        for d in jax.devices():
            ms = d.memory_stats()
            print(f"Device {d.id}:",
                  f"bytes_in_use={ms['bytes_in_use']}",
                  f"peak_bytes_in_use={ms['peak_bytes_in_use']}",
                  f"bytes_limit={ms['bytes_limit']}",
                  f"largest_free_chunk={ms.get('largest_free_chunk', 'n/a')}",
                  f"num_allocs={ms.get('num_allocs', 'n/a')}")
        processor = ProcessMaps(
            self.components,
            self.wavelet_components,
            self.frequencies,
            self.realisations,
            start_realisation=self.start_realisation,
            desired_lmax=self.lmax,
            directory=self.directory,
            method=self.method,
            overwrite=self.overwrite,
            ps_component = self.ps_component, 
            n_points = self.n_points,
            match_n_points_to_target_density = self.match_n_points_to_target_density,
            lon_range = self.lon_range,
            lat_range = (-90.0, 90.0),
            brightness_percentile = self.brightness_percentile,
            mode = self.mode,
            random_seed = self.random_seed,
            ps_radius_range = self.ps_radius_range,
            ps_brightness_scale = self.ps_brightness_scale,
            ps_injection_mode = self.ps_injection_mode,
            topology=self.topology,
            sim=self.sim,
        )
        processor.produce_and_save_wavelet_transforms(
            self.N_directions,
            self.lam,
            method=self.method,
            visualise=self.visualise,
        )

    def step_cmb_wavelets(self):
        """Wavelet transform of processed_cmb (the truth of the wavelet NN pathway). Not part of 'all'."""
        print("--- PRODUCING CMB WAVELET TRANSFORMS ---")
        processor = ProcessMaps(
            self.components,
            self.wavelet_components,
            self.frequencies,
            self.realisations,
            start_realisation=self.start_realisation,
            desired_lmax=self.lmax,
            directory=self.directory,
            method=self.method,
            overwrite=self.overwrite,
            ps_component = self.ps_component,
            n_points = self.n_points,
            match_n_points_to_target_density = self.match_n_points_to_target_density,
            lon_range = self.lon_range,
            lat_range = (-90.0, 90.0),
            brightness_percentile = self.brightness_percentile,
            mode = self.mode,
            random_seed = self.random_seed,
            ps_radius_range = self.ps_radius_range,
            ps_brightness_scale = self.ps_brightness_scale,
            ps_injection_mode = self.ps_injection_mode,
            topology=self.topology,
            sim=self.sim,
        )
        processor.produce_and_save_cmb_wavelet_transforms(
            self.N_directions,
            self.lam,
            method=self.method,
        )

    def step_ilc(self):
        """Run ILC_wav_coeff_maps_MP with optional theory/empirical F."""
        print("--- RUNNING ILC (new functional API) ---")
        for d in jax.devices():
            ms = d.memory_stats()
            print(f"Device {d.id}:",
                  f"bytes_in_use={ms['bytes_in_use']}",
                  f"peak_bytes_in_use={ms['peak_bytes_in_use']}",
                  f"bytes_limit={ms['bytes_limit']}",
                  f"largest_free_chunk={ms.get('largest_free_chunk', 'n/a')}",
                  f"num_allocs={ms.get('num_allocs', 'n/a')}")
              
        if self.sim == "so":
            raise NotImplementedError(
                "The SO path stops after the wavelet step: step_ilc still reads and writes the Planck file names "
                "(the so_ ILC templates of FileTemplates are defined but not used yet)."
            )
        ft = FileTemplates(self.directory, topology=self.topology).file_templates
    
        # Templates
        file_template = ft.get("wavelet_coeffs") or ft.get("wavelet_c_j")
        if file_template is None:
            raise KeyError("Missing wavelet template: expected 'wavelet_coeffs' or 'wavelet_c_j'.")
        output_templates = {
            "doubled_maps":           ft["doubled_maps"],
            "covariance_matrices":    ft["covariance_matrices"],
            "weight_vector_matrices": ft["weight_vector_matrices"],
            "ilc_maps":               ft["ilc_maps"],
            "trimmed_maps":           ft["trimmed_maps"],
            "ilc_synth":              ft["ilc_synth"],
            "ilc_spectrum":           ft.get("ilc_spectrum"),
            "scaling_coeffs":         ft["scaling_coeffs"],
            "f_scal":                 ft["f_scal"], 
        }
    
        # Realisations, freqs
        realisations = list(range(self.start_realisation, self.start_realisation + self.realisations))
        freqs = list(self.frequencies)
    
        # Input mixture and scales
        comp_in = self.wavelet_components[0]
        if (
            comp_in == "cfne"
            and "extra_feature" in self.components
            and self.ps_injection_mode == "pixel_ps"
        ):
            comp_in = pixel_ps_component_name(self.components)
        comp_in = self._tagged(comp_in)  # cfn -> cfn-a1-d3-f1-s1 unless the mixture is the full FFP10 set

        if getattr(self, "scales", None) is not None:
            scales = list(self.scales)
        else:
            # Derive the number of wavelet bands from the SILC fixed band-edge table
            # (no disk probing). This must match the bank the wavelet transform
            # actually uses -- SimpleHarmonicWindows.build_s2wav_filters builds
            # j_max_silc(L)+1 bands -- rather than s2wav's lambda-geometric bank,
            # which disagrees and raises outright once j_max_silc(L) == 0 (small L).
            L = self.lmax + 1
            J = int(j_max_silc(L, lam=self.lam)) + 1   # wavelet bands (excludes scaling)
            scales = list(range(J))       # use only wavelet bands for ILC
    
        # Constraint set: preserve extract_comp; the cILC nulls every component in self.deproject, the pcILC
        # (self.pcilc_eps given) bounds the single one, |w^T b| <= eps.
        deproject = self.deproject
        is_real_sky = ("real" in self.components) or (comp_in == "real")
        if deproject and not is_real_sky:
            # simulated maps: a deprojected component must actually be in the CFN mixture
            present = [str(c).lower() for c in self.components]
            missing = [c for c in deproject if c not in present]
            if missing:
                raise ValueError(
                    f"--deproject {missing} but these components are not in --components {self.components}: "
                    "the simulated maps contain no such signal to null."
                )

        if self.reference_vectors is None:
            # SED vectors needed by every mode (plain ILC on tSZ, pcILC); built once
            _, _, ref_vecs, _ = SpectralVector.build_F_theory(
                frequencies=freqs,
                components_order=["cmb", "tsz"],
            )
            self.reference_vectors = ref_vecs

        # Run ILC for requested targets
        for extract_comp in self.ilc_components:
            F = self.F
            reference_vectors = self.reference_vectors
            if deproject:
                normalise_deproject(deproject, extract_comp)  # raises if the target itself is deprojected
                if F is None:
                    # build F with columns [extract_comp] + deproject (f = (1, 0, ...) follows this order)
                    source = getattr(self, "F_source", "theory")
                    kwargs = dict(getattr(self, "F_kwargs", {}))
                    freq_arg = kwargs.pop("frequencies", freqs)
                    kwargs.pop("components_order", None)
                    if source == "theory":
                        # build_F_theory(beta_s, nu0, frequencies, components_order)
                        kwargs = {k: v for k, v in kwargs.items() if k in ("beta_s", "nu0")}
                    else:  # empirical
                        # build_F_empirical(base_dir, file_templates, frequencies, realization, mask_path, components_order)
                        if "realisation" in kwargs and "realization" not in kwargs:
                            kwargs["realization"] = kwargs.pop("realisation")
                        kwargs.setdefault("base_dir", self.directory)
                        kwargs.setdefault(
                            "file_templates",
                            FileTemplates(self.directory, topology=self.topology).file_templates,
                        )
                        kwargs.setdefault("realization", self.start_realisation)
                        kwargs = {k: v for k, v in kwargs.items()
                                  if k in ("base_dir", "file_templates", "realization", "mask_path", "override_vectors")}
                    F, F_cols, reference_vectors, _ = SpectralVector.get_F(
                        source=source,
                        frequencies=freq_arg,
                        components_order=[str(extract_comp).lower()] + list(deproject),
                        **kwargs
                    )
                    if F_cols != [str(extract_comp).lower()] + list(deproject):
                        raise ValueError(f"Spectral response unavailable for {[str(extract_comp).lower()] + list(deproject)}; built columns {F_cols}.")
                # a user-supplied F must follow the same column order, with reference_vectors keyed in that order
            print(f"--- ILC target='{extract_comp}'  deproject={deproject}  input='{comp_in}'  lmax={self.lmax}  scales={scales} ---")
            _ = ProduceSILC.ILC_wav_coeff_maps_MP(
                file_template=file_template,
                frequencies=freqs,
                scales=scales,
                realisations=realisations,
                output_templates=output_templates,
                L_max=self.lmax + 1,
                lam=self.lam, 
                N_directions=self.N_directions,
                comp=comp_in,
                deproject=deproject,
                F=F,
                extract_comp=extract_comp,
                reference_vectors=reference_vectors,
                nsamp=self.nsamp, 
                overwrite=self.overwrite,
                pcilc_eps=self.pcilc_eps,
            )


    def step_power_spec(
        self,
        unit: str = "K",
        save_path: str | None = None,
        *,
        source: str = "auto",                  # "auto" | "ilc_synth" | "processed" | "downloaded"
        component: str | None = None,          # map component ("cmb","sync","dust","noise","tsz") or "cfn"
        extract_comp: str | None = None,       # ilc_synth target (e.g. "cmb")
        frequencies: list[str] | None = None,  # ilc_synth band-set
        frequency: str | int | None = None,    # single band for processed/downloaded
        realisation: int | None = None,        # defaults to self.start_realisation
        lmax: int | None = None,               # defaults to self.lmax
        lam: str | float | int | None = None,  # defaults to self.lam_str
        N_directions: int | None = None,
        field: int = 0,
        nsamp: float | int | None = None,
        overwrite: bool | None = None,
        deproject: list | None = None,
        pcilc_eps: float | None = None,
        mode: str | None = None,    
    ):
        """
        Compute TT C_ell (and plot D_ell). Returns (ell, cl).
        unit: "K" (input C_ell in K^2) or "uK"/"µK" (input already µK^2). Plot is in µK^2.
        """
        # resolve overwrite
        overwrite = self.overwrite if overwrite is None else overwrite

        # resolve the ILC mode for THIS call (selects the ilc_ / cilc-dp-* / pcilc-dp-* files); deproject=None
        # uses the pipeline's own deproject and pcilc_eps
        if deproject is None:
            deproject_, pcilc_eps_ = self.deproject, self.pcilc_eps
        else:
            deproject_, pcilc_eps_ = normalise_deproject(deproject), pcilc_eps
        mode_ = mode if mode is not None else ilc_mode(deproject=deproject_, pcilc_eps=pcilc_eps_)

        # defaults from pipeline
        r      = self.start_realisation if realisation is None else int(realisation)
        lmax_  = self.lmax if lmax is None else int(lmax)
        lam_   = self.lam_str if lam is None else (lam if isinstance(lam, str) else f"{float(lam):.1f}")
        freqs  = self.frequencies if frequencies is None else list(frequencies)
        nsamp_ = getattr(self, "nsamp", None) if nsamp is None else nsamp
        N_directions_ = self.N_directions if N_directions is None else int(N_directions)

        # --- templates + processed-CFN detection ---
        files = FileTemplates(self.directory, topology=self.topology)
        ft = files.file_templates
        cfn_key = self._tagged("cfn")  # cfn, or e.g. cfn-dust-ff-spindust-sync for a partial mixture
        has_processed_cfn = ("processed_cfn" in ft) or ("cfn" in ft)

        # --- choose source automatically (prefer processed CFN if present) ---
        if source == "auto":
            if has_processed_cfn:
                source = "processed"
            elif self.ilc_components:
                source = "ilc_synth"
            else:
                source = "downloaded"

        # --- make a local copy of templates and alias processed_<cfn_key> -> <cfn_key> if needed ---
        ft_local = dict(ft)
        register_mixture_component_template(ft_local, files.output_directories, cfn_key)
        if self.sim == "so":
            ft_local["processed_cmb"] = ft_local["so_processed_cmb"]
            ft_local["processed_cfn"] = ft_local["so_cfn"]
        elif (f"processed_{cfn_key}" not in ft_local) and (cfn_key in ft_local):
            ft_local[f"processed_{cfn_key}"] = ft_local[cfn_key]

        conv = MapAlmConverter(ft_local)

        # ---- load selected map ----
        if source == "ilc_synth":
            comp_in = self._tagged(component or (self.wavelet_components[0] if self.wavelet_components else "cfn"))
            tgt     = extract_comp or (self.ilc_components[0] if self.ilc_components else "cmb")
            out = conv.to_alm(
                component=comp_in, source="ilc_synth",
                extract_comp=tgt, frequencies=freqs,
                realisation=r, lmax=lmax_, lam=lam_, N_directions=N_directions_,
                nsamp=nsamp_, deproject=deproject_, mode=mode_,
            )
            src = "ilc_synth"
            if mode is not None or pcilc_eps_ is not None:
                label = f"{mode_}-synth ({tgt})"
            else:
                label = f"{'cILC' if deproject_ else 'ILC'}-synth ({tgt})"

        elif source == "processed":
            if component is not None:
                comp_use = self._tagged(component)
            else:
                comp_use = cfn_key if has_processed_cfn else "cmb"

            out = conv.to_alm(
                component=comp_use, source="processed",
                frequency=frequency, realisation=r, lmax=lmax_,
            )
            src = "processed"
            label = f"Processed {comp_use}"

        elif source == "downloaded":
            comp_use = component or "cmb"
            out = conv.to_alm(
                component=comp_use, source="downloaded",
                frequency=frequency, realisation=r, lmax=lmax_, field=field,
            )
            src = "downloaded"
            label = f"Downloaded {comp_use}"

        else:
            raise ValueError("source must be one of: 'auto', 'ilc_synth', 'processed', 'downloaded'.")

        # ---- alm -> C_ell ----
        if out["format"] == "mw":
            ell, cl = PowerSpectrumTT.from_mw_alm(np.asarray(out["alm"]))
        else:
            ell, cl = PowerSpectrumTT.from_healpy_alm(out["alm"])

        # ---- C_ell -> D_ell (plot in µK^2) ----
        Dl = PowerSpectrumTT.cl_to_Dl(ell, cl, input_unit=unit)

        # ---------- save spectrum arrays to .npy for ILC_synth ----------
        if source == "ilc_synth" and "ilc_spectrum" in ft:
            save_mode = mode_
        
            freq_tag = "_".join(freqs)
        
            spec_path = ft["ilc_spectrum"].format(
                mode=save_mode,
                extract_comp=tgt,
                component=comp_in,
                frequencies=freq_tag,
                realisation=r,
                lmax=lmax_,
                lam=lam_,
                nsamp=nsamp_,
                N_directions=N_directions_
            )
            os.makedirs(os.path.dirname(spec_path), exist_ok=True)
            if overwrite or not os.path.exists(spec_path):
                np.save(spec_path, {"ell": ell, "cl": cl, "Dl": Dl})
        
            if save_path is None:
                png_path = spec_path.replace(".npy", ".png")
            else:
                png_path = save_path
        else:
            png_path = save_path
        # ---------------------------------------------------------------------

        style = {"ilc_synth": "-", "processed": "--", "downloaded": "-."}.get(src, "-")

        if png_path is not None and (not overwrite) and os.path.exists(png_path):
            plot_save_path = None
        else:
            plot_save_path = png_path

        try:
            PowerSpectrumTT.plot_Dl_series(
                {"ell": ell, "Dl": Dl, "label": label, "source": src},
                save_path=plot_save_path, show=True
            )
        except Exception:
            PowerSpectrumTT.plot_Dl_series(
                [(ell, Dl, label, style)],
                save_path=plot_save_path, show=True
            )

        return ell, cl
    
    
    # --- step_cross_power_spec ---
    def step_cross_power_spec(
        self,
        unit: str = "K",
        save_path: str | None = None,
        *,
        # X side
        source_X: str = "auto",
        component_X: str | None = None,
        extract_comp_X: str | None = None,
        frequencies_X: list[str] | None = None,
        frequency_X: str | int | None = None,
        realisation_X: int | None = None,
        mode_X: str | None = None,
        # Y side
        source_Y: str = "auto",
        component_Y: str | None = None,
        extract_comp_Y: str | None = None,
        frequencies_Y: list[str] | None = None,
        frequency_Y: str | int | None = None,
        realisation_Y: int | None = None,
        mode_Y: str | None = None,
        # shared
        realisation: int | None = None,
        lmax: int | None = None,
        lam: str | float | int | None = None,
        N_directions: int | None = None,
        nsamp: int | float | None = None,
        deproject: list | None = None,
        pcilc_eps: float | None = None,
        field: int = 0,
        plot_r: bool = False,
        overwrite: bool | None = None,
    ):
        """
        Compute TT cross C_ell^{XY} (and plot D_ell^{XY}). Returns (ell, cl_xy).
        """
        # defaults (mirror step_power_spec)
        r_default = self.start_realisation if realisation is None else int(realisation)
        rX = r_default if realisation_X is None else int(realisation_X)
        rY = r_default if realisation_Y is None else int(realisation_Y)
        lmax_ = self.lmax if lmax is None else int(lmax)
        lam_  = self.lam_str if lam is None else (lam if isinstance(lam, str) else f"{float(lam):.1f}")
        N_directions_ = self.N_directions if N_directions is None else int(N_directions)
        nsamp_ = getattr(self, "nsamp", 1200) if nsamp is None else int(nsamp)
        # deproject=None uses the pipeline's own deproject and pcilc_eps (see step_power_spec)
        if deproject is None:
            deproject_, pcilc_eps_ = self.deproject, self.pcilc_eps
        else:
            deproject_, pcilc_eps_ = normalise_deproject(deproject), pcilc_eps
        fX    = self.frequencies if frequencies_X is None else list(frequencies_X)
        fY    = self.frequencies if frequencies_Y is None else list(frequencies_Y)
        overwrite = self.overwrite if overwrite is None else overwrite
    
        # templates + processed-CFN detection (mirror)
        files = FileTemplates(self.directory, topology=self.topology)
        ft = files.file_templates
        cfn_key = self._tagged("cfn")  # cfn, or e.g. cfn-dust-ff-spindust-sync for a partial mixture
        has_processed_cfn = ("processed_cfn" in ft) or ("cfn" in ft)
        ft_local = dict(ft)
        register_mixture_component_template(ft_local, files.output_directories, cfn_key)
        if (f"processed_{cfn_key}" not in ft_local) and (cfn_key in ft_local):
            ft_local[f"processed_{cfn_key}"] = ft_local[cfn_key]
        conv = MapAlmConverter(ft_local)
    
        # auto source (mirror)
        def pick_source(s: str) -> str:
            if s != "auto":
                return s
            if has_processed_cfn:
                return "processed"
            elif self.ilc_components:
                return "ilc_synth"
            else:
                return "downloaded"
    
        # loader (single place)
        def load_one(source, component, extract_comp, frequencies, frequency, r_use, mode_use):
            src = pick_source(source)
            if src == "ilc_synth":
                comp_in = self._tagged(component or (self.wavelet_components[0] if self.wavelet_components else "cfn"))
                tgt     = extract_comp or (self.ilc_components[0] if self.ilc_components else "cmb")
                out = conv.to_alm(
                    component=comp_in, source="ilc_synth",
                    extract_comp=tgt, frequencies=frequencies,
                    realisation=r_use, lmax=lmax_, lam=lam_, N_directions=N_directions_,
                    nsamp=nsamp_, deproject=deproject_,
                    mode=mode_use if mode_use is not None else ilc_mode(deproject=deproject_, pcilc_eps=pcilc_eps_),
                )
                if mode_use is not None or pcilc_eps_ is not None:
                    label = f"{mode_use or ilc_mode(deproject=deproject_, pcilc_eps=pcilc_eps_)}-synth ({tgt})"
                else:
                    label = f"{'cILC' if deproject_ else 'ILC'}-synth ({tgt})"
                fmt = "mw" if out["format"] == "mw" else "hp"

            elif src == "processed":
                comp_use = self._tagged(component) if component else (cfn_key if has_processed_cfn else "cmb")
                out = conv.to_alm(
                    component=comp_use, source="processed",
                    frequency=frequency, realisation=r_use, lmax=lmax_
                )
                label = f"Processed {comp_use}"; fmt = "mw" if out["format"] == "mw" else "hp"
            else:  # downloaded
                comp_use = component or "cmb"
                out = conv.to_alm(
                    component=comp_use, source="downloaded",
                    frequency=frequency, realisation=r_use, lmax=lmax_, field=field
                )
                label = f"Downloaded {comp_use}"; fmt = "mw" if out["format"] == "mw" else "hp"
            return out, label, fmt
    
        # load X and Y
        outX, labelX, fmtX = load_one(source_X, component_X, extract_comp_X, fX, frequency_X, rX, mode_X)
        outY, labelY, fmtY = load_one(source_Y, component_Y, extract_comp_Y, fY, frequency_Y, rY, mode_Y)

        print(f"[DEBUG xspec] X: {labelX} fmt={fmtX} path={outX.get('path')}")
        print(f"[DEBUG xspec] Y: {labelY} fmt={fmtY} path={outY.get('path')}")
    
        # alms -> C_ell^{XY}  (FIX: handle mixed MW/healpy)
        fx = outX["format"]
        fy = outY["format"]
    
        if (fx == "mw") and (fy == "mw"):
            ell, cl_xy = PowerSpectrumCrossTT.from_mw_alm(
                np.asarray(outX["alm"]), np.asarray(outY["alm"])
            )
        else:
            ax = PowerSpectrumCrossTT.mw_to_healpy_alm(outX["alm"], lmax=lmax_) if fx == "mw" else outX["alm"]
            ay = PowerSpectrumCrossTT.mw_to_healpy_alm(outY["alm"], lmax=lmax_) if fy == "mw" else outY["alm"]
            ell, cl_xy = PowerSpectrumCrossTT.from_healpy_alm(ax, ay, lmax=lmax_)
    
        # C_ell -> D_ell^{XY} (µK^2) and plot
        Dl_xy = PowerSpectrumTT.cl_to_Dl(ell, cl_xy, input_unit=unit)
        style = "--"
        # respect overwrite for PNG
        if save_path is not None and (not overwrite) and os.path.exists(save_path):
            cross_save_path = None
        else:
            cross_save_path = save_path
    
        try:
            PowerSpectrumTT.plot_Dl_series(
                {"ell": ell, "Dl": Dl_xy,
                 "label": f"Cross: {labelX} × {labelY}",
                 "source": "processed"},
                save_path=cross_save_path, show=True
            )
        except Exception:
            PowerSpectrumTT.plot_Dl_series(
                [(ell, Dl_xy, f"Cross: {labelX} × {labelY}", style)],
                save_path=cross_save_path, show=True
            )
    
        if plot_r:
            if (fx == "mw") and (fy == "mw"):
                _, cl_xx = PowerSpectrumTT.from_mw_alm(np.asarray(outX["alm"]))
                _, cl_yy = PowerSpectrumTT.from_mw_alm(np.asarray(outY["alm"]))
            else:
                ax = PowerSpectrumCrossTT.mw_to_healpy_alm(outX["alm"], lmax=lmax_) if fx == "mw" else outX["alm"]
                ay = PowerSpectrumCrossTT.mw_to_healpy_alm(outY["alm"], lmax=lmax_) if fy == "mw" else outY["alm"]
                _, cl_xx = PowerSpectrumTT.from_healpy_alm(ax)
                _, cl_yy = PowerSpectrumTT.from_healpy_alm(ay)
                cl_xx = cl_xx[:lmax_+1]
                cl_yy = cl_yy[:lmax_+1]
    
            PowerSpectrumCrossTT.plot_r_ell(
                ell, cl_xy, cl_xx, cl_yy,
                label=f"{labelX} × {labelY}"
            )
    
        return ell, cl_xy

    
    def step_power_spec_both(
        self,
        unit: str = "K",
        realisation: int | None = None,
        lmax: int | None = None,
        lam: str | float | int | None = None,
        field: int = 0,
        nsamp: float | int | None = None,
        overwrite: bool | None = None,
    ):
        """
        Convenience wrapper: compute power spectra for both the processed map
        and the ILC-synth map. Saves them to a single .npy file and returns
        (ell, cl_processed, cl_ilc).
        """

        # defaults from pipeline
        r       = self.start_realisation if realisation is None else int(realisation)
        lmax_   = self.lmax if lmax is None else int(lmax)
        overwrite_ = self.overwrite if overwrite is None else overwrite
        nsamp_  = getattr(self, "nsamp", None) if nsamp is None else nsamp
        lam_tag = self.lam_str if lam is None else (
            lam if isinstance(lam, str) else f"{float(lam):.1f}"
        )

        # 1) processed map spectrum
        ell_proc, cl_proc = self.step_power_spec(
            unit=unit,
            source="processed",
            component="cfn",     # or "cmb" depending on what you processed
            realisation=r,
            lmax=lmax_,
            lam=lam,
            field=field,
            nsamp=nsamp_,
            overwrite=overwrite_,
            save_path=None,      # avoid extra PNG here if you don't want plots
        )

        # 2) ILC map spectrum
        ell_ilc, cl_ilc = self.step_power_spec(
            unit=unit,
            source="ilc_synth",
            component="cfn",     # input comp to ILC
            extract_comp="cmb",  # extracted comp; adjust if needed
            realisation=r,
            lmax=lmax_,
            lam=lam,
            field=field,
            nsamp=nsamp_,
            overwrite=overwrite_,
            save_path=None,
        )

        # sanity check: same ell grid
        if not np.array_equal(ell_proc, ell_ilc):
            raise ValueError("ell grids for processed and ILC spectra do not match")

        ell = ell_proc

        # 3) save combined spectra
        mode = ilc_mode(deproject=self.deproject, pcilc_eps=self.pcilc_eps)

        out_dir = os.path.join(self.directory, "power_spectra")
        os.makedirs(out_dir, exist_ok=True)

        fname = f"Cl_both_{mode}_r{r}_lmax{lmax_}_lam{lam_tag}{BANK_TAG}.npy"
        out_path = os.path.join(out_dir, fname)

        data = {
            "ell": ell,
            "cl_processed": cl_proc,
            "cl_ilc": cl_ilc,
        }

        if overwrite_ or (not os.path.exists(out_path)):
            np.save(out_path, data)
            print(f"[power_spec] Saved combined spectra to {out_path}")
        else:
            print(f"[power_spec] Skipped saving (exists and overwrite=False): {out_path}")

        
    def run(self, steps=None):
        """
        steps: list of steps to run, any of {'download','process','wavelets','ilc','all'}.
               If 'all' is included, runs the full pipeline.
        """
        if not steps:
            print("No steps selected. Use --steps with any of: download process wavelets ilc all")
            return

        if "all" in steps:
            steps = ["download", "process", "wavelets", "ilc"]

        start_time = time.perf_counter()
        print(f"==== RUN for lam={self.lam}, N={self.N_directions}, realisation {self.start_realisation} to {self.start_realisation + self.realisations} ====")

        if "download" in steps:
            self.step_download()

        if "process" in steps:
            self.step_process()

        if "wavelets" in steps:
            self.step_wavelets()

        if "cmb_wavelets" in steps:
            self.step_cmb_wavelets()

        if "ilc" in steps:
            self.step_ilc()

        if "power_spec" in steps:
            #self.step_power_spec()
            self.step_power_spec_both()

        if "cross_power_spec" in steps:
            self.step_cross_power_spec()

        elapsed = time.perf_counter() - start_time
        print(f"SELECTED STEPS COMPLETED IN {elapsed:.2f} SECONDS (lam={self.lam}, N={self.N_directions}).")


# when not using multi-processing 
def main():
    parser = argparse.ArgumentParser(
        description="Run the SILC pipeline with configurable parameters.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Example usage:\n"
            "  python -m skyclean.silc.pipeline \\\n"
            "    --components cmb tsz extra_feature \\\n"
            "    --wavelet-components cfne \\\n"
            "    --ilc-components cmb \\\n"
            "    --frequencies 030 044 \\\n"
            "    --realisations 1 \\\n"
            "    --start-realisation 1 \\\n"
            "    --lmax 511 \\\n"
            "    --method jax_cuda \\\n"
            "    --ps-component faintradiops \\\n"
            "    --n-points 10 \\\n"
            "    --lat-range 20 90 \\\n"
            "    --brightness-percentile 75 100 \\\n"
            "    --mode random \\\n"
            "    --random-seed 1 \\\n"
            "    --ps-injection-mode pixel_ps \\\n"
            "    --overwrite \\\n"
            "    --steps process"
        ),
    )
    parser.add_argument('--components', nargs='+',
                        default=["cmb", "sync", "dust", "noise", "tsz"],
                        help="Components to include in the pipeline.")
    parser.add_argument('--wavelet-components', nargs='+',
                        default=["cfn"],
                        help="Components to use as input for the wavelet transform.")
    parser.add_argument('--ilc-components', nargs='+',
                        default=["cmb"],
                        help="Components to extract with the ILC.")
    parser.add_argument('--frequencies', nargs='+',
                        default=["030", "044", "070", "100", "143", "217", "353", "545", "857"],
                        help="Frequency channels to use.")
    parser.add_argument('--realisations', type=int, default=1,
                        help="Number of realisations to process.")
    parser.add_argument('--start-realisation', type=int, default=0,
                        help="Index of the first realisation.")
    parser.add_argument('--lmax', type=int, default=512,
                        help="Maximum multipole L used in the analysis.")
    parser.add_argument('--N-directions', type=int, default=1,
                        help="Number of wavelet directions.")
    parser.add_argument('--lam', type=float, default=2.0,
                        help="Wavelet dilation parameter λ.")
    parser.add_argument('--method', type=str, default='jax_cuda',
                        help="Backend / method (e.g. 'jax_cuda', 'jax_cpu').")
    parser.add_argument('--visualise', action='store_true',
                        help="If set, produce diagnostic plots during wavelet steps.")
    parser.add_argument('--save-ilc-intermediates', action='store_true',
                        help="If set, save intermediate ILC products (covariances, weights, etc.).")
    parser.add_argument('--overwrite', action='store_true',
                        help="If set, overwrite existing files.")
    parser.add_argument('--directory', type=str, default='/Scratch/cindy/testing/Skyclean/skyclean/data',
                        help="Base directory for input/output data.")
    parser.add_argument('--ps-component', type=str, default='strongirps',
                        help="Point-source component template key used for injected extra features.")
    parser.add_argument('--n-points', type=int, default=10,
                        help="Number of point sources to inject.")
    parser.add_argument('--match-n-points-to-target-density', action='store_true',
                        help="Set N from the source density of the original-resolution PS map and the target low-resolution pixel count.")
    parser.add_argument('--lon-range', nargs=2, type=float, default=None, metavar=('LON_MIN', 'LON_MAX'),
                        help="Longitude range in degrees for source selection. Omit to use full range.")
    parser.add_argument('--brightness-percentile', nargs=2, type=float, default=(75.0, 100.0), metavar=('PCT_MIN', 'PCT_MAX'),
                        help="Brightness percentile range used to preselect candidate sources.")
    parser.add_argument('--mode', type=str, choices=['random', 'brightest'], default='random',
                        help="Source selection mode.")
    parser.add_argument('--random-seed', type=int, default=1,
                        help="Random seed used when mode='random'.")
    parser.add_argument('--ps-radius-range', nargs=2, type=float, default=(1.0, 1.0), metavar=('RMIN', 'RMAX'),
                        help="Uniform sampling range for per-source point-source radius scale factors.")
    parser.add_argument('--ps-brightness-scale', type=float, default=1.0,
                        help="Global multiplicative brightness scale for injected point sources.")
    parser.add_argument('--ps-injection-mode', type=str,
                        choices=['circular_ps', 'pixel_ps'],
                        default='pixel_ps',
                        help="How to build injected extra features.")
    parser.add_argument('--topology', type=str, choices=['Toy', 'E1', 'E2', 'E3'], default=None,
                        help="Topology CMB realisation set to use. Omit for the standard (non-topology) CMB maps.")
    parser.add_argument('--sim', type=str, choices=['Planck', 'SO'], default='Planck',
                        help="Simulated experiment. SO: Simons Observatory LAT mock maps (download, process and wavelets steps).")

    # Constrained ILC: preserve the extracted component (--ilc-components); null (cILC) or bound (pcILC) the listed ones
    parser.add_argument(
        '--deproject',
        nargs='+',
        default=None,
        metavar='COMP',
        help="Components to deproject (tsz, cib), e.g. --deproject tsz cib. Alone: constrained ILC (cILC), exact "
             "nulls, files tagged cilc-dp-<comps>. With --pcilc-eps: partially constrained ILC (pcILC) on a single "
             "component, files tagged pcilc-dp-<comp>-eps<eps>. Omit for the plain ILC."
    )
    parser.add_argument(
        '--nsamp',
        type=int,
        default=1200,
        help="Number of Monte Carlo samples (nsamp); part of the ILC output filenames."
    )

    # pcILC: turns the --deproject component's exact null into the bound |w^T b| <= eps
    parser.add_argument('--pcilc-eps', type=float, default=None,
                        help="pcILC tolerance eps > 0 on the single --deproject component (|w^T b| <= eps, b in the "
                             "units of its SED). Omit for the cILC (exact null).")

    # Which steps to run (now including power spectra)
    parser.add_argument(
        '--steps',
        nargs='+',
        choices=['download', 'process', 'wavelets', 'cmb_wavelets', 'ilc',
                 'power_spec', 'cross_power_spec', 'all'],
        help=(
            "Which steps to run (one or more). Examples:\n"
            "  --steps download\n"
            "  --steps process wavelets\n"
            "  --steps ilc power_spec\n"
            "  --steps all"
        )
    )

    args = parser.parse_args()

    pipeline = Pipeline(
        components=args.components,
        wavelet_components=args.wavelet_components,
        ilc_components=args.ilc_components,
        frequencies=args.frequencies,
        realisations=args.realisations,
        start_realisation=args.start_realisation,
        lmax=args.lmax,
        N_directions=args.N_directions,
        lam=args.lam,
        method=args.method,
        visualise=args.visualise,
        save_ilc_intermediates=args.save_ilc_intermediates,
        overwrite=args.overwrite,
        directory=args.directory,
        deproject=args.deproject,
        nsamp=args.nsamp,
        topology=args.topology,
        sim=args.sim,
        pcilc_eps=args.pcilc_eps,
        ps_component=args.ps_component,
        n_points=args.n_points,
        match_n_points_to_target_density=args.match_n_points_to_target_density,
        lon_range=tuple(args.lon_range) if args.lon_range is not None else None,
        brightness_percentile=tuple(args.brightness_percentile),
        mode=args.mode,
        random_seed=args.random_seed,
        ps_radius_range=tuple(args.ps_radius_range),
        ps_brightness_scale=args.ps_brightness_scale,
        ps_injection_mode=args.ps_injection_mode,
    )
    pipeline.run(steps=args.steps)

if __name__ == "__main__": # Run main() only when the file is executed as a script, e.g. python3 -m skyclean.silc.pipeline
    main()    

# example usage:
# 1. CFN only
# python -m skyclean.silc.pipeline --components cmb noise tsz --wavelet-components cfn --ilc-components cmb --frequencies 030 044 070 --realisations 1 --start-realisation 0 --lmax 300 --N-directions 3 --overwrite --steps process wavelets ilc
#
# 2. CFNE using pixel point-source injection
# python -m skyclean.silc.pipeline --components cmb noise tsz extra_feature --wavelet-components cfne --ilc-components cmb --frequencies 030 044 070 100 143 217 353 545 857 --realisations 1 --start-realisation 0 --lmax 511 --ps-component strongirps --n-points 10 --brightness-percentile 75 100 --mode random --random-seed 1 --ps-radius-range 1.0 1.0 --ps-brightness-scale 1.0 --ps-injection-mode pixel_ps --overwrite --steps process wavelets ilc
#
# 3. CFNE_CIRC using circular point-source injection
# python -m skyclean.silc.pipeline --components cmb noise tsz extra_feature --wavelet-components cfne_circ --ilc-components cmb --frequencies 030 044 070 100 143 217 353 545 857 --realisations 1 --start-realisation 0 --lmax 511 --ps-component strongirps --n-points 10 --brightness-percentile 75 100 --mode random --random-seed 1 --ps-radius-range 1.0 3.0 --ps-brightness-scale 5.0 --ps-injection-mode circular_ps --overwrite --steps process wavelets ilc
#
# 4. Constrained ILC deprojecting tSZ (F is built from theory with columns [cmb, tsz]; outputs tagged cilc-dp-tsz;
#    --deproject tsz cib with cib in --components nulls both, tagged cilc-dp-cib-tsz)
# python -m skyclean.silc.pipeline --components cmb noise tsz dust sync --wavelet-components cfn --ilc-components cmb --frequencies 030 044 070 100 143 217 353 545 857 --realisations 1 --start-realisation 0 --lmax 511 --deproject tsz --nsamp 1200 --steps ilc
#
# 5. pcILC: preserve the CMB, bound the tSZ response to |w^T b| <= 0.1 (outputs tagged pcilc-dp-tsz-eps0.1)
# python -m skyclean.silc.pipeline --components cmb noise tsz dust sync --wavelet-components cfn --ilc-components cmb --frequencies 030 044 070 100 143 217 353 545 857 --realisations 1 --start-realisation 0 --lmax 511 --deproject tsz --pcilc-eps 0.1 --steps ilc
#
# 6. Topology CMB realisations
# python -m skyclean.silc.pipeline --components cmb noise --wavelet-components cfn --ilc-components cmb --frequencies 030 044 070 --realisations 1 --start-realisation 0 --lmax 511 --topology E1 --steps process wavelets ilc

'''
python3 -m skyclean.silc.pipeline \
  --components all \
  --wavelet-components cfn \
  --ilc-components cmb \
  --frequencies 030 044 070 100 143 217 353 545 857 \
  --realisations 20 \
  --start-realisation 0 \
  --lmax 511 \
  --N-directions 4 \
  --lam 2.0 \
  --nsamp 1200 \
  --directory /Scratch/cindy/testing/Skyclean/skyclean/data/ \
  --overwrite \
  --steps process wavelets ilc
'''