import os, glob
import numpy as np
import healpy as hp
import matplotlib.pyplot as plt
from .file_templates import (FileTemplates, CFN_PRODUCT_KEYS, pixel_ps_component_name, mixture_tagged_component,
                             register_pixel_ps_component_template, register_mixture_component_template)
from .utils import FFP10_FOREGROUNDS, PYSM_SET, foreground_tag, pysm_model, pysm_set
from .map_tools import *
from .add_point_source import (CircularPSInjector, PixelPSInjector, PointSource, measure_source_values)


def read_map_with_known_order(path: str, comp: str | None = None, frequency: str | int | None = None):
    # Only low-frequency noise maps are stored in NESTED ordering.
    freq = str(frequency).zfill(3) if frequency is not None else None
    nest = (comp == "noise") and (freq in {"030", "044", "070"})
    # Explicitly check for file existence and non-emptiness before attempting to read
    if not os.path.exists(path):
        raise FileNotFoundError(f"Map file not found: {path}")

    file_size = os.path.getsize(path)
    if file_size == 0:
        detail = f" (component={comp}, frequency={freq})" if (comp is not None or freq is not None) else ""
        raise OSError(
            f"Empty map file detected at '{path}'{detail}. "
            "Delete/redownload this file and rerun."
        )
    try:
        return hp.read_map(path, verbose=False, nest=nest)
    except Exception as exc:
        detail = f"component={comp}, frequency={freq}, nest={nest}, size={file_size} bytes"
        raise OSError(f"Failed to read map '{path}' ({detail}): {exc}") from exc


class ProcessMaps():
    """Process downloaded maps."""
    def __init__(self, 
                 components: list, 
                 wavelet_components: list, 
                 frequencies: list, 
                 realisations: int,
                 start_realisation: int,
                 desired_lmax:int, 
                 file_templates: FileTemplates | None = None,
                 directory: str = "data/", 
                 method = "jax_cuda", 
                 overwrite: bool = False, 
                 topology: str | None = None,
                 ps_component: str = 'strongirps',
                 n_points: int | None = 10,
                 match_n_points_to_target_density: bool = False,
                 lon_range: tuple = None,
                 lat_range: tuple = (-90.0, 90.0), # fixed for pipeline
                 brightness_percentile: tuple = (75.0, 100.0),
                 mode: str = "random",
                 random_seed: int = 1,
                 ps_radius_range: tuple = (1.0, 1.0),
                 ps_brightness_scale: float = 1.0,
                 ps_injection_mode: str = "circular_ps",
                 sim: str = "Planck",
                ): 
        """
        Parameters: 
            components (list): List of foreground components to process. Includes: 'sync', 'tsz', 'dust' 
            wavelet_components (list): List of components to produce wavelet transforms for.
            directory (str): Directory where data is stored / saved to.
            frequencies (list): Frequencies of maps to be processed.
            realisations (int): Number of realisations to process.
            start_realisation (int): Starting realisation number for processing.
            desired_lmax (int): Desired maximum multipole for the processed maps.
            lam (int): lambda factor (scaling) for the wavelet transform.
            method (str): s2fft method
            overwrite (bool): Whether to overwrite existing files.
            sim (str): "Planck" (default) or "SO" (Simons Observatory LAT mock maps, see create_cfn_so).
        """
        self.sim = str(sim).strip().lower()
        if self.sim not in {"planck", "so"}:
            raise ValueError(
                f"Unknown sim='{sim}'. "
                "Allowed values are 'Planck' and 'SO'."
            )
        self.components = components
        self.wavelet_components = wavelet_components
        self.frequencies = frequencies
        self.realisations = realisations
        self.start_realisation = start_realisation
        self.method = method
        self.desired_lmax = desired_lmax
        self.directory = directory
        self.overwrite = overwrite
        self.templates = FileTemplates(directory=directory)
        files = FileTemplates(directory, topology=topology,)
        self.ps = PointSource(
                    ps_component=ps_component,
                    frequencies=frequencies,
                    n_points=n_points,
                    match_n_points_to_target_density=match_n_points_to_target_density,
                    desired_lmax=desired_lmax,
                    lon_range=lon_range,
                    lat_range=lat_range,
                    brightness_percentile=brightness_percentile,
                    mode=mode,
                    random_seed=random_seed,
                    ps_radius_range=ps_radius_range,
                    ps_brightness_scale=ps_brightness_scale,
                    directory=directory,
                )

        self.file_templates = files.file_templates
        self.download_templates = files.download_templates
        self.so_file_templates = files.so_file_templates
        self.pixel_ps_output_key = None

        if 'extra_feature' in components:
            self.ps_component = ps_component
            self.n_points = n_points
            self.match_n_points_to_target_density = bool(match_n_points_to_target_density)
            self.lon_range = lon_range
            self.lat_range = lat_range
            self.brightness_percentile = brightness_percentile
            self.mode = mode
            self.random_seed = random_seed
            self.ps_radius_range = tuple(ps_radius_range)
            self.ps_brightness_scale = float(ps_brightness_scale)
            self.ps_injection_mode = str(ps_injection_mode)
            if self.ps_injection_mode == "pixel_ps":
                self.pixel_ps_output_key = pixel_ps_component_name(self.components)
                register_pixel_ps_component_template(
                    self.file_templates,
                    files.output_directories,
                    self.pixel_ps_output_key,
                )
                self.wavelet_components = [
                    self.pixel_ps_output_key if comp == "cfne" else comp
                    for comp in self.wavelet_components
                ]

        # The foreground mixture tags every CFN-type product name (cfn -> cfn-a1-d3-f1-s1, cfn-dust-ff-spindust-sync)
        # so different mixtures never collide; "" for the full FFP10 set, which keeps the plain cfn. Applied after the
        # pixel_ps rename so cfne_pix_N is tagged too.
        self.mixture_tag = "" if self.sim == "so" else foreground_tag(components)
        if self.mixture_tag:
            bases = list(CFN_PRODUCT_KEYS) + ([self.pixel_ps_output_key] if self.pixel_ps_output_key else [])
            for base in bases:
                register_mixture_component_template(self.file_templates, files.output_directories, base + self.mixture_tag)
            self.wavelet_components = [mixture_tagged_component(comp, components) for comp in self.wavelet_components]


    def _repair_and_read_map(self, path: str, comp: str, frequency: str, realisation: int):
        """
        Attempt to read a map; if invalid/missing, regenerate or redownload it once, then retry.
        """
        try:
            return read_map_with_known_order(path, comp=comp, frequency=frequency)
        except (FileNotFoundError, OSError) as exc:
            if pysm_model(comp) is not None:
                raise FileNotFoundError(
                    f"PySM map '{path}' is missing or unreadable ({exc}) and cannot be downloaded: generate it with pysm3 "
                    f"(model {pysm_model(comp)}, {frequency} GHz, NSIDE 512 / lmax 512, K_CMB) into CMB_realisations/."
                ) from exc
            print(
                f"Map read failed for component='{comp}', frequency='{frequency}', "
                f"realisation={realisation}: {exc}. Attempting one repair."
            )
            try:
                from .download import DownloadData
                downloader = DownloadData(
                    components=[comp],
                    frequencies=[frequency],
                    realisations=1,
                    start_realisation=realisation,
                    directory=self.directory,
                )
                if comp == "cmb":
                    downloader.generate_and_save_cmb_realisation(realisation)
                elif comp == "noise":
                    downloader.download_foreground_component("noise", frequency, realisation)
                elif comp != "extra_feature":
                    downloader.download_foreground_component(comp, frequency)
                else:
                    raise RuntimeError("Component 'extra_feature' has no source file to repair.")
                return read_map_with_known_order(path, comp=comp, frequency=frequency)
            except Exception as repair_exc:
                raise OSError(
                    f"Failed to repair map '{path}' for component='{comp}', "
                    f"frequency='{frequency}', realisation={realisation}: {repair_exc}"
                ) from repair_exc
            
    def _find_max_noise_realisation(self, frequency: str):
        """
        Find the maximum noise realisation number available for a given frequency.

        Returns:
            int: Maximum noise realisation number found.

        Raises:
            FileNotFoundError: If no noise files are found.
            ValueError: If files exist but no realisation numbers can be parsed.
        """
        import glob
        cmb_dir = os.path.join(self.directory, "CMB_realisations")
        pattern = os.path.join(cmb_dir, f"noise_f{frequency}_r*.fits")
        noise_files = glob.glob(pattern)

        if not noise_files:
            print(f"Warning: No noise files found for frequency {frequency}.")
            raise FileNotFoundError(f"No noise files found for frequency {frequency}.")

        realisations = []
        for filepath in noise_files:
            filename = os.path.basename(filepath)
            try:
                realisation_str = filename.split('_r')[1].split('.fits')[0]
                realisations.append(int(realisation_str))
            except (IndexError, ValueError):
                continue

        if realisations:
            max_realisation = max(realisations)
            print(f"Found {len(realisations)} noise files for frequency {frequency}, max realisation: {max_realisation}")
            return max_realisation
        else:
            print(f"Warning: Could not parse realisation numbers for frequency {frequency}.")
            raise ValueError(f"Could not parse realisation numbers for frequency {frequency}.")


    def add_filled_circle_hp(self, hp_map, n_side, center_lon_deg, center_lat_deg, radius_deg, value):
        """
        Add a filled circle to a HEALPix map (lon/lat in degrees).
        Returns a copy with the circle applied.
        """
        # healpy uses colatitude theta = 90 - lat
        print(f'center = ({center_lon_deg}, {center_lat_deg}), radius = {radius_deg}˚, value = {value} K')
        theta = np.deg2rad(90.0 - center_lat_deg)
        phi   = np.deg2rad(center_lon_deg)
        vec = hp.ang2vec(theta, phi)
        pix = hp.query_disc(n_side, vec, np.deg2rad(radius_deg))
        hp_map[pix] = value
        if pix.size == 0:
            print(f"Warning: No pixels found for circle at ({center_lon_deg}, {center_lat_deg}) with radius {radius_deg}˚.")

    @staticmethod
    def _co_is_missing_channel(comp: str, frequency: str | int) -> bool:
        """CO is absent in FFP10 at 30/44/70 GHz; treat as exact zero."""
        return (comp == "co") and (str(frequency).zfill(3) in {"030", "044", "070", "217"})
    

    def create_cfn(self, frequency: str, realisation: int, save=True):
        """
        Create a CFN (Cmb + Foreground + Noise) for a given frequency and realisation, by convolving
        the CMB with the standard beam and 
            foregrounds with the standard beam + pixel window and 
            adding noise 

        Parameters:
            frequency (str): The frequency for which to create the CFN.
            realisation (int): The realisation number for which to create the CFN.
            lmax (int): The maximum multipole desired for the CFN map.
            save (bool): Whether to save each processed component.
        
        Returns:
            np.ndarray: The CFN map in HP format.
        """
        if self.sim == "so":
            return self.create_cfn_so(frequency, realisation, save=save)
        desired_lmax = self.desired_lmax
        standard_fwhm_rad = np.radians(5 / 60)
        nside = HPTools.get_nside_from_lmax(desired_lmax)
        cfn = np.zeros(hp.nside2npix(nside), dtype=np.float64)

        if 'all' in self.components:
            # the full FFP10 set the plain "cfn" name stands for (cib is skipped below outside 353/545/857), plus any PySM model
            components = ["cmb", "noise"] + list(FFP10_FOREGROUNDS) + [c for c in self.components if pysm_model(c) is not None]
            print(f"Loading all components for CFN creation: {components}")
        else: 
            components = self.components

        # varied PySM set: this realisation's (a1, f1, s, d) models and its d2 / d3 dust realisation (0 otherwise)
        pysm_realisation = 0
        if PYSM_SET in components:
            pysm_components, pysm_realisation = pysm_set(realisation)
            components = [c for c in components if c != PYSM_SET] + pysm_components
        
        for comp in components:
         
            if comp == "cib" and frequency not in {"353", "545", "857"}:
                continue

            if comp != "extra_feature":
                processed_comp = "processed_" + comp

            output_path = self.file_templates[processed_comp].format(
                frequency=frequency, realisation=realisation, lmax=desired_lmax, pysm_realisation=pysm_realisation
            )
    
            reuse_processed = os.path.exists(output_path) and self.overwrite is False
            if reuse_processed:
                try:
                    hp_map_reduced = read_map_with_known_order(output_path)
                except (FileNotFoundError, OSError) as exc:
                    print(f"Processed map '{output_path}' is invalid ({exc}). Regenerating from source map.")
                    reuse_processed = False

            if not reuse_processed:
                if self._co_is_missing_channel(comp, frequency):
                    hp_map_reduced = np.zeros(hp.nside2npix(nside), dtype=np.float64)
                    if save:
                        save_map(output_path, hp_map_reduced, self.overwrite)
                    print(f"Using zero CO map at {frequency} GHz (no CO signal for this channel).")
                    cfn += hp_map_reduced
                    continue

                if comp == "noise":
                    # Choose an existing noise realisation ID from disk
                    noise_dir = os.path.join(self.directory, "CMB_realisations")
                    pattern = os.path.join(noise_dir, f"noise_f{frequency}_r*.fits")
                    files = glob.glob(pattern)
                    available = []
                    for p in files:
                        try:
                            if os.path.getsize(p) == 0:
                                continue
                            rid = int(os.path.basename(p).rsplit(".fits", 1)[0].rsplit("_r", 1)[1])
                            available.append(rid)
                        except Exception:
                            continue
                    if not available:
                        raise FileNotFoundError(
                            f"No valid non-empty noise files found for frequency '{frequency}' matching '{pattern}'."
                        )
                    # noise_realisation = int(np.random.choice(sorted(set(available))))
                    filepath = self.file_templates[comp].format(
                        frequency=frequency, realisation=realisation
                    )
                elif comp != "extra_feature":
                    filepath = self.file_templates[comp].format(frequency=frequency, realisation=realisation,
                                                                pysm_realisation=pysm_realisation)
    
                if comp != "extra_feature":
                    hp_map = self._repair_and_read_map(filepath, comp=comp, frequency=frequency, realisation=realisation)

                    if comp == "cib":
                        hp_map = HPTools.unit_convert_cib(hp_map, frequency)
                    elif pysm_model(comp) is not None:
                        pass  # PySM maps are generated in K_CMB at every band: no MJy/sr conversion
                    elif comp != "cmb":
                        hp_map = HPTools.unit_convert(hp_map, frequency)
                
                if comp == "noise":
                    beam_path = None
                    if frequency not in {"030","044","070"}:
                        beam_path = self.templates.hfi_beam_path(frequency)
                        
                    hp_map_reduced = HPTools.deconvolve_and_convolve_and_reduce(
                        hp_map, lmax=desired_lmax, nside=nside, frequency=frequency,
                        standard_fwhm_rad=standard_fwhm_rad, beam_path=beam_path
                    )
                elif comp == "cib":
                    # CIB GNILC already has 5' arcmin beam:
                    # (https://irsa.ipac.caltech.edu/data/Planck/release_2/all-sky-maps/previews/COM_CompMap_CIB-GNILC-F353_2048_R2.00/header.txt)
                    # just remove pixel window and reduce NSIDE
                    hp_map_noP = HPTools.pixwin_deconvolve(hp_map, lmax=desired_lmax)
                    hp_map_reduced, _ = HPTools.reduce_hp_map_resolution(
                        hp_map_noP, lmax=desired_lmax, nside=nside
                    )
                elif comp != "extra_feature":
                    hp_map_reduced = HPTools.convolve_and_reduce(
                        hp_map, lmax=desired_lmax, nside=nside, standard_fwhm_rad=standard_fwhm_rad
                    )
                    
                if save:
                    save_map(output_path, hp_map_reduced, self.overwrite)
            #print(f"Added component '{comp}' to CFN at {frequency} GHz (realisation {realisation}).")
            #print(f"Shape of component '{comp}': {hp_map_reduced.shape}")
            #hp.mollview(hp_map_reduced,title=f"Component '{comp}' @ {frequency} GHz, r{realisation} (before CFN sum)",)
            #plt.show()
            cfn += hp_map_reduced
        return cfn

    def _apply_so_footprint(self, hp_map):
    
        nside = hp.get_nside(hp_map)
        footprint_path = os.path.join(
            os.path.dirname(__file__),
            f"SO_LAT_classical_mask_nside{nside}.fits",
        )
        if not os.path.exists(footprint_path):
            raise FileNotFoundError(
                f"No SO LAT footprint found for Nside={nside}: "
                f"{footprint_path}"
            )
        footprint = hp.read_map(
            footprint_path,
            field=0,
            nest=False,
            dtype=np.float64,
        )
        if hp.get_nside(footprint) != nside:
            raise ValueError(
                f"SO footprint Nside={hp.get_nside(footprint)} "
                f"does not match map Nside={nside}."
            )
        return hp_map * footprint

    def create_cfn_so(
        self,
        frequency: str,
        realisation: int,
        save=True,
    ):
        """
        Create one SO CFN frequency map by processing
        and summing the requested SO components.
        """
        desired_lmax = self.desired_lmax
        nside = HPTools.get_nside_from_lmax(desired_lmax)

        standard_fwhm_rad = (
            HPTools.get_so_common_fwhm_rad(
                self.frequencies
            )
        )
        cfn = np.zeros(
            hp.nside2npix(nside),
            dtype=np.float64,
        )

        for comp in self.components:
            processed_comp = "so_processed_" + comp
            output_path = self.file_templates[
                processed_comp
            ].format(
                frequency=frequency,
                realisation=realisation,
                lmax=desired_lmax,
            )

            if (os.path.exists(output_path) and self.overwrite is False):
                hp_map_processed = hp.read_map(
                    output_path
                )

            elif comp == "noise":
                # Generate native SO LAT white noise
                hp_map_processed = (
                    HPTools.generate_so_lat_white_noise(
                        frequency=frequency,
                        nside=nside,
                        realisation=realisation,
                    )
                )
                # Native SO LAT beam
                input_fwhm_rad = (
                    HPTools.get_so_lat_fwhm_rad(
                        frequency
                    )
                )
                # Native beam -> common beam
                hp_map_processed = (
                    HPTools.beam_deconvolve_and_convolve_so(
                        hp_map_processed,
                        lmax=desired_lmax,
                        input_fwhm_rad=input_fwhm_rad,
                        standard_fwhm_rad=standard_fwhm_rad,
                    )
                )
                hp_map_processed = self._apply_so_footprint(hp_map_processed)
            else:
                hp_map_processed = self.process_so_map(
                    comp,
                    frequency,
                    realisation,
                )
                
            if save and (
                self.overwrite
                or not os.path.exists(output_path)
            ):
                save_map(
                    output_path,
                    hp_map_processed,
                    self.overwrite,
                )

            cfn += hp_map_processed
        return cfn

    def process_so_map(self, comp: str, frequency: str, realisation: int):
        """
        Process one mock SO LAT frequency map.

        Component construction:
            CMB
                K_CMB -> native SO beam

            kSZ / CIB / radio / dust
                uK_CMB -> K_CMB -> native SO beam

            tSZ
                Compton-y -> K_CMB -> native SO beam

            low-frequency Galactic
                pre-beamed at 17 arcmin -> handled separately

            noise
                SO white-noise depth [uK-arcmin] -> K_CMB noise map -> added after native SO beam

        Final processing:
            summed SO frequency map
                -> deconvolve native SO beam
                -> convolve to common SO beam
                -> reduce to target lmax / NSIDE
        """
        desired_lmax = self.desired_lmax
        nside = HPTools.get_nside_from_lmax(desired_lmax)

        # Common SO beam = largest native LAT beam
        # among the frequencies selected for this run.
        standard_fwhm_rad = (
            HPTools.get_so_common_fwhm_rad(
                self.frequencies
            )
        )

        # ==================================================
        # Input path
        # ==================================================
        if comp == "cmb":
            # Use existing unlensed CMB realisation.
            # Keep existing CMB path handling unchanged.
            filepath = self.file_templates[
                "cmb"
            ].format(realisation=realisation)
        else:
            filepath = self.so_file_templates[
                comp
            ].format(frequency=frequency)

        # ==================================================
        # Load map
        # ==================================================
        hp_map = hp.read_map(
            filepath,
            field=0,
        )

        # ==================================================
        # Unit conversion
        # ==================================================
        if comp == "cmb":
            # Existing CMB realisation is already in K.
            pass

        elif comp == "tsz":
            # LAMBDA tSZ:
            # Compton-y -> K_CMB.
            hp_map = HPTools.tsz_y_to_kcmb(hp_map, frequency)

        else:
            # LAMBDA kSZ, CIB, radio, dust,
            # low-frequency Galactic maps:
            # uK -> K.
            hp_map = HPTools.unit_convert_so(hp_map)

        # ==================================================
        # Beam + target NSIDE
        # ==================================================
        if comp == "lowfreq_galactic":
            # This LAMBDA map already has
            # a documented 17 arcmin filter.
            input_fwhm_rad = np.radians(17.0 / 60.0)

            hp_map_processed = (
                HPTools.deconvolve_and_convolve_and_reduce_so(
                    hp_map,
                    lmax=desired_lmax,
                    nside=nside,
                    input_fwhm_rad=input_fwhm_rad,
                    standard_fwhm_rad=standard_fwhm_rad,
                )
            )
        else:
            # No documented input beam:
            # directly convolve to common SO beam,
            # then reduce to target NSIDE.
            hp_map_processed = (
                HPTools.convolve_and_reduce(
                    hp_map,
                    lmax=desired_lmax,
                    nside=nside,
                    standard_fwhm_rad=standard_fwhm_rad,
                )
            )
        # ==================================================
        # SO LAT survey footprint
        # ==================================================
        hp_map_processed = self._apply_so_footprint(
            hp_map_processed
        )

        return hp_map_processed


    def create_cfn_with_extra_features(self, frequency: str, realisation: int, 
                                      center_lon_deg: list | None = None, center_lat_deg: list | None = None, radius_deg: list | None = None,
                                      value: list | None = None, sed_factors: np.ndarray | None = None,
                                      extra_feature_map: np.ndarray | None = None,
                                      save=True,
                                      return_components: bool = True):
        """
        Create a CFN (Cmb + Foreground + Noise) for a given frequency and realisation, by convolving
        the CMB with the standard beam and 
            foregrounds with the standard beam + pixel window and 
            adding noise 

        Parameters:
            frequency (str): The frequency for which to create the CFN.
            realisation (int): The realisation number for which to create the CFN.
            lmax (int): The maximum multipole desired for the CFN map.
            save (bool): Whether to save each processed component.
            center_lon_deg (float): Longitude of the center of the extra feature in degrees.
            center_lat_deg (float): Latitude of the center of the extra feature in degrees
            radius_deg (float): Radius of the extra feature in degrees.
            value (float): Temperature value to fill the extra feature with.
            sed_factors (array): Normalised SED factor at a specific frequency for n features. Shape = (n features,)
        
        Returns:
            np.ndarray: The CFN map in HP format.
        """
        desired_lmax = self.desired_lmax
        standard_fwhm_rad = np.radians(5/60)
        nside = HPTools.get_nside_from_lmax(desired_lmax)
        cfn = np.zeros(hp.nside2npix(nside), dtype=np.float64)
        processed_component_maps = {} if return_components else None
    
        for comp in self.components:
         
            if comp == "cib" and frequency not in {"353", "545", "857"}:
                continue
            if comp != "extra_feature":
                processed_comp = "processed_" + comp
                output_path = self.file_templates[processed_comp].format(
                    frequency=frequency, realisation=realisation, lmax=desired_lmax
                )
            else:
                ps_mode_key = (
                    self.pixel_ps_output_key
                    if self.ps_injection_mode == "pixel_ps" and self.pixel_ps_output_key is not None
                    else self.ps_injection_mode
                )
                output_path = self.file_templates["processed_extra_feature"].format(
                    ps_mode=ps_mode_key,
                    frequency=frequency,
                    realisation=realisation,
                    lmax=desired_lmax,
                )
    
            reuse_processed = (output_path is not None) and os.path.exists(output_path) and self.overwrite is False
            if reuse_processed:
                try:
                    hp_map_reduced = read_map_with_known_order(output_path)
                except (FileNotFoundError, OSError) as exc:
                    print(f"Processed map '{output_path}' is invalid ({exc}). Regenerating from source map.")
                    reuse_processed = False

            if not reuse_processed:
                if self._co_is_missing_channel(comp, frequency):
                    hp_map_reduced = np.zeros(hp.nside2npix(nside), dtype=np.float64)
                    if save:
                        save_map(output_path, hp_map_reduced, self.overwrite)
                    print(f"Using zero CO map at {frequency} GHz (no CO signal for this channel).")
                    cfn += hp_map_reduced
                    continue

                if comp == "noise":
                    # Choose an existing noise realisation ID from disk
                    noise_dir = os.path.join(self.directory, "CMB_realisations")
                    pattern = os.path.join(noise_dir, f"noise_f{frequency}_r*.fits")
                    files = glob.glob(pattern)
                    available = []
                    for p in files:
                        try:
                            if os.path.getsize(p) == 0:
                                continue
                            rid = int(os.path.basename(p).rsplit(".fits", 1)[0].rsplit("_r", 1)[1])
                            available.append(rid)
                        except Exception:
                            continue
                    if not available:
                        raise FileNotFoundError(
                            f"No valid non-empty noise files found for frequency '{frequency}' matching '{pattern}'."
                        )
                    #noise_realisation = int(np.random.choice(sorted(set(available))))
                    filepath = self.file_templates[comp].format(
                        frequency=frequency, realisation=realisation
                    )
                elif comp != "extra_feature":
                    filepath = self.file_templates[comp].format(
                        frequency=frequency, realisation=realisation
                    )
    
                if comp != "extra_feature":
                    hp_map = self._repair_and_read_map(filepath, comp=comp, frequency=frequency, realisation=realisation)

                    if comp == "cib":
                        hp_map = HPTools.unit_convert_cib(hp_map, frequency)
                    elif pysm_model(comp) is not None:
                        pass  # PySM maps are generated in K_CMB at every band: no MJy/sr conversion
                    elif comp != "cmb":
                        hp_map = HPTools.unit_convert(hp_map, frequency)
                
                if comp == "noise":
                    beam_path = None
                    if frequency not in {"030","044","070"}:
                        beam_path = self.templates.hfi_beam_path(frequency)
                    hp_map_reduced = HPTools.deconvolve_and_convolve_and_reduce(
                        hp_map, lmax=desired_lmax, nside=nside, frequency=frequency,
                        standard_fwhm_rad=standard_fwhm_rad, beam_path=beam_path
                    )
                elif comp == "cib":
                    # CIB GNILC already has 5' arcmin beam:
                    # (https://irsa.ipac.caltech.edu/data/Planck/release_2/all-sky-maps/previews/COM_CompMap_CIB-GNILC-F353_2048_R2.00/header.txt)
                    # just remove pixel window and reduce NSIDE
                    hp_map_noP = HPTools.pixwin_deconvolve(hp_map, lmax=desired_lmax)
                    hp_map_reduced, _ = HPTools.reduce_hp_map_resolution(
                        hp_map_noP, lmax=desired_lmax, nside=nside
                    )
                elif comp == "extra_feature":
                    if extra_feature_map is not None:
                        hp_map = np.asarray(extra_feature_map, dtype=np.float64) * self.ps_brightness_scale
                        if self.ps_injection_mode == "pixel_ps":
                            hp_map_reduced = HPTools.beam_convolve(hp_map, lmax=desired_lmax, standard_fwhm_rad=standard_fwhm_rad)
                        else: # "circular_ps"
                            hp_map_reduced = HPTools.convolve_and_reduce(hp_map, lmax=desired_lmax, nside=nside, standard_fwhm_rad=standard_fwhm_rad)
                    else:
                        # Fallback to the original uniform-disc injection if no real source map is supplied.
                        hp_map = np.zeros(hp.nside2npix(nside), dtype=np.float64)
                        if center_lon_deg is None or center_lat_deg is None or radius_deg is None or value is None or sed_factors is None:
                            raise ValueError(
                                "extra_feature_map is None and circle-parameter fallback is incomplete."
                            )
                        for i in range(len(center_lon_deg)):
                            self.add_filled_circle_hp(
                                hp_map,
                                nside,
                                center_lon_deg[i],
                                center_lat_deg[i],
                                radius_deg[i],
                                self.ps_brightness_scale * value[i] * sed_factors[i],
                            )
                        hp_map_reduced = HPTools.convolve_and_reduce(
                            hp_map, lmax=desired_lmax, nside=nside, standard_fwhm_rad=standard_fwhm_rad
                        )
                else: 
                    hp_map_reduced = HPTools.convolve_and_reduce(
                        hp_map, lmax=desired_lmax, nside=nside, standard_fwhm_rad=standard_fwhm_rad
                    )
                
                if save and output_path is not None:
                    save_map(output_path, hp_map_reduced, self.overwrite)
            if return_components and comp == "extra_feature":
                # Only expose the processed extra-feature map (not other components).
                processed_component_maps["extra_feature"] = np.asarray(hp_map_reduced, dtype=np.float64)
            #hp.mollview(hp_map_reduced,title=f"Component '{comp}' @ {frequency} GHz, r{realisation} (before CFN sum)",)
            #plt.show()
            #print(f"Added component '{comp}' to CFN at {frequency} GHz (realisation {realisation}).")
            cfn += hp_map_reduced
        if return_components:
            return cfn, processed_component_maps
        return cfn

    def _load_component_map_in_K(self, comp: str, frequency: str, realisation: int) -> np.ndarray:
        """
        Load a raw component map in K units.
        """
        path = self.file_templates[comp].format(frequency=frequency, realisation=realisation)
        m = self._repair_and_read_map(path, comp=comp, frequency=frequency, realisation=realisation)
        if comp == "cib":
            return HPTools.unit_convert_cib(m, frequency)
        if comp != "cmb" and pysm_model(comp) is None:  # PySM maps are already in K_CMB
            return HPTools.unit_convert(m, frequency)
        return m
    
    
    def process_single_component(self, comp: str, frequency: str, realisation: int,
                             save: bool = True, noise_realisation: int | None = None):
        """
        Process ONE component (e.g. 'cmb', 'sync', 'dust', 'tsz', or 'noise') at a given
        frequency and realisation, applying unit conversion, beam smoothing (except noise),
        and band-limit reduction. Returns the processed map (HEALPix 1D array).

        Parameters:
            comp (str): One of {'cmb','sync','dust','tsz','noise'}.
            frequency (str): Frequency channel, e.g. '143'.
            realisation (int): Processing realisation index (used for filenames & CMB).
            save (bool): If True, writes to file_templates['processed_' + comp].
            noise_realisation (int | None): If comp=='noise', which MC (0.299) to use.
                                            If None, picks a random one (mirrors create_cfn).

        Returns:
            np.ndarray: Processed HEALPix map at target nside (from desired_lmax).
        """
        desired_lmax = self.desired_lmax
        nside = HPTools.get_nside_from_lmax(desired_lmax)
        standard_fwhm_rad = np.radians(5/60)

        processed_key = "processed_" + comp
        if processed_key not in self.file_templates:
            raise KeyError(f"Missing file_templates['{processed_key}'] for component '{comp}'.")

        out_path = self.file_templates[processed_key].format(
            frequency=frequency, realisation=realisation, lmax=desired_lmax
        )

        # Fast path: reuse if exists and not overwriting
        if (not self.overwrite) and os.path.exists(out_path):
            try:
                return read_map_with_known_order(out_path)
            except (FileNotFoundError, OSError) as exc:
                print(f"Processed map '{out_path}' is invalid ({exc}). Regenerating from source map.")

        if self._co_is_missing_channel(comp, frequency):
            hp_map_reduced = np.zeros(hp.nside2npix(nside), dtype=np.float64)
            if save:
                save_map(out_path, hp_map_reduced, self.overwrite)
            return hp_map_reduced

        # Build input path
        if comp == "noise":
            if noise_realisation is None:
                noise_dir = os.path.join(self.directory, "CMB_realisations")
                pattern = os.path.join(noise_dir, f"noise_f{frequency}_r*.fits")
                files = glob.glob(pattern)
                available = []
                for p in files:
                    try:
                        if os.path.getsize(p) == 0:
                            continue
                        rid = int(os.path.basename(p).rsplit(".fits", 1)[0].rsplit("_r", 1)[1])
                        available.append(rid)
                    except Exception:
                        continue
                if not available:
                    raise FileNotFoundError(
                        f"No valid non-empty noise files found for frequency '{frequency}' matching '{pattern}'."
                    )
                noise_realisation = int(np.random.choice(sorted(set(available))))
            in_path = self.file_templates["noise"].format(
                frequency=frequency, realisation=noise_realisation
            )
        else:
            in_path = self.file_templates[comp].format(
                frequency=frequency, realisation=realisation
            )

        # Load, convert units, and process
        hp_map = self._repair_and_read_map(in_path, comp=comp, frequency=frequency, realisation=realisation)
        # extra_feature is already prepared in converted units by add_point_source;
        # do not re-apply unit conversion here.
        if comp not in {"cmb", "extra_feature"} and pysm_model(comp) is None:  # PySM maps are already in K_CMB
            hp_map = HPTools.unit_convert(hp_map, frequency)
        
        if comp == "noise":
            hp_map_reduced, _ = HPTools.reduce_hp_map_resolution(
                hp_map, lmax=desired_lmax, nside=nside
            )
        else:
            hp_map_reduced = HPTools.convolve_and_reduce(
                hp_map, lmax=desired_lmax, nside=nside, standard_fwhm_rad=standard_fwhm_rad
            )
        # SO LAT survey footprint
        if self.sim == "so":
            hp_map_reduced = self._apply_so_footprint(hp_map_reduced)
            
        if save:
            save_map(out_path, hp_map_reduced, self.overwrite)
    
        return hp_map_reduced


    def process_real_map(self, frequency: str, realisation: int, save: bool = True) -> np.ndarray:
        """
        Process one observed Planck frequency map so that it matches the simulated CFN physics.

        Simulated CFN = sum(sky components * 5' beam) + noise * (5' beam / native beam), because
        the noise component is deconvolved with the instrument beam. The real map is
        sky * native beam + noise, so applying (5' beam / native beam) to it gives the same form.
        Steps: read raw map -> unit conversion (545/857 MJy/sr -> K_CMB) -> deconvolve native beam
        (LFI Gaussian table, HFI beam FITS) -> convolve 5' beam -> reduce to the target NSIDE.

        Parameters:
            frequency (str): Frequency channel, e.g. '143'.
            realisation (int): Only used for logging / template formatting (the real map has no realisation).
            save (bool): If True, writes to file_templates['processed_real'].

        Returns:
            np.ndarray: Processed HEALPix map at the target NSIDE.
        """
        desired_lmax = self.desired_lmax
        nside = HPTools.get_nside_from_lmax(desired_lmax)
        standard_fwhm_rad = np.radians(5 / 60)

        output_path = self.file_templates["processed_real"].format(
            frequency=frequency, realisation=realisation, lmax=desired_lmax
        )
        if os.path.exists(output_path) and self.overwrite is False:
            try:
                return read_map_with_known_order(output_path)
            except (FileNotFoundError, OSError) as exc:
                print(f"Processed real map '{output_path}' is invalid ({exc}). Regenerating from source map.")

        # Raw Planck map
        filepath = self.file_templates["real"].format(frequency=frequency, realisation=realisation)
        hp_map = self._repair_and_read_map(filepath, comp="real", frequency=frequency, realisation=realisation)
        # 545 / 857 MJy/sr -> K_CMB
        hp_map = HPTools.unit_convert(hp_map, frequency)

        # Native Planck beam
        beam_path = None
        if frequency not in {"030", "044", "070"}:
            beam_path = self.templates.hfi_beam_path(frequency)

        # Native beam -> common 5' beam and reduce to target lmax / NSIDE
        hp_map_processed = HPTools.deconvolve_and_convolve_and_reduce(
            hp_map,
            lmax=desired_lmax,
            nside=nside,
            frequency=frequency,
            standard_fwhm_rad=standard_fwhm_rad,
            beam_path=beam_path,
        )
        if save:
            save_map(output_path, hp_map_processed, self.overwrite)
            print(f"Processed real map at {frequency} GHz saved to {output_path}")
        return hp_map_processed

    def produce_and_save_maps(self):
        """
        Prepare input maps for the wavelet step.

        CFN  -> construct simulated CFN across realisations and frequencies
        real -> process observed Planck frequency map
        """
        desired_lmax = self.desired_lmax
        frequencies = self.frequencies
        target_nside = HPTools.get_nside_from_lmax(desired_lmax)

        # ==========================================
        # SO mock maps: one so_cfn map per realisation and frequency
        # ==========================================
        if self.sim == "so":
            for realisation in range(self.realisations):
                realisation += self.start_realisation
                for frequency in frequencies:
                    cfn_output_path = self.file_templates["so_cfn"].format(frequency=frequency, realisation=realisation, lmax=desired_lmax)
                    if os.path.exists(cfn_output_path) and self.overwrite == False:
                        print(f"SO CFN map at {frequency} GHz for realisation {realisation} already exists. Skipping processing.")
                        continue
                    cfn_map = self.create_cfn_so(frequency, realisation, save=True)
                    hp.write_map(cfn_output_path, cfn_map, overwrite=True)
                    print(f"SO CFN map at {frequency} GHz for realisation {realisation} saved to {cfn_output_path}")
            return

        # ==========================================
        # process real Planck map
        # ==========================================
        if "real" in self.components or self.wavelet_components[0] == "real":
            # Observed Planck maps: write only processed_real files, never a CFN sum.
            # There is a single observed sky, so no realisation loop: one processed map per frequency.
            print("Processing observed Planck maps (wavelet input key: 'real' -> processed_real files).")
            for frequency in frequencies:
                self.process_real_map(frequency, self.start_realisation, save=True)
            return

        # ==========================================
        # process simulated CFN
        # ==========================================
        output_key = "cfne_circ" if (
            'extra_feature' in self.components and self.ps_injection_mode == "circular_ps"
        ) else (
            self.pixel_ps_output_key
            if 'extra_feature' in self.components and self.ps_injection_mode == "pixel_ps"
            else ("cfne" if 'extra_feature' in self.components else "cfn")
        )
        output_key = mixture_tagged_component(output_key, self.components)  # cfn -> cfn-a1-d3-f1-s1 unless the full FFP10 set
        for realisation in range(self.realisations):
            i=0
            realisation += self.start_realisation  # Adjust for starting realisation
            if 'extra_feature' in self.components:
                center_theta, center_phi, radius_deg, sed_lists = self.ps.create_and_output_catalogue()
                center_pix = hp.ang2pix(target_nside, center_theta, center_phi).astype(np.int64)
                center_pixel_sed = np.full((len(center_theta), len(frequencies)), np.nan, dtype=np.float64)
                if self.ps_injection_mode == "pixel_ps":
                    pixel_injector = PixelPSInjector(
                        components=self.components,
                        frequencies=self.frequencies,
                        ps_component=self.ps_component,
                        desired_lmax=self.desired_lmax,
                        map_loader=self._load_component_map_in_K,
                    )
                    extra_feature_maps_by_freq, sed_matrix = pixel_injector.build_maps(
                        realisation=realisation,
                        center_theta=center_theta,
                        center_phi=center_phi,
                    )
                else:
                    circular_injector = CircularPSInjector(
                        ps_component=self.ps_component,
                        map_loader=self._load_component_map_in_K,
                    )
                    extra_feature_maps_by_freq = None
                    sed_matrix = np.zeros((len(center_theta), len(frequencies)), dtype=np.float64)
            for (i, frequency) in enumerate(frequencies):
                if 'extra_feature' in self.components:
                    cfn_output_path = self.file_templates[output_key].format(frequency=frequency, realisation=realisation, lmax=desired_lmax)
                    if os.path.exists(cfn_output_path) and self.overwrite == False:
                        print(f"{output_key.upper()} map at {frequency} GHz for realisation {realisation} already exists. Skipping processing.")
                        continue
                    print(f"Creating {output_key.upper()} with injected feature at {frequency} GHz...")
                    if self.ps_injection_mode == "pixel_ps":
                        extra_feature_map = extra_feature_maps_by_freq[frequency]
                    else:
                        source_values = np.asarray([sed[i] for sed in sed_lists], dtype=np.float64)
                        extra_feature_map = circular_injector.build_map(
                            frequency=frequency,
                            realisation=realisation,
                            center_theta=center_theta,
                            center_phi=center_phi,
                            radius_deg=radius_deg,
                            values=source_values,
                        )
                    cfn_map, processed_maps = self.create_cfn_with_extra_features(
                        frequency,
                        realisation,
                        save=True,
                        extra_feature_map=extra_feature_map,
                        return_components=True,
                    )
                    # Extract SED after beam convolution and resolution reduction
                    if "extra_feature" in processed_maps:
                        center_pixel_sed[:, i] = processed_maps["extra_feature"][center_pix]
                    if self.ps_injection_mode == "pixel_ps":
                        sed_matrix[:, i] = measure_source_values(
                            extra_feature_map,
                            center_theta=center_theta,
                            center_phi=center_phi,
                        )
                    if self.ps_injection_mode != "pixel_ps" and "extra_feature" in processed_maps:
                        sed_matrix[:, i] = measure_source_values(
                            processed_maps["extra_feature"],
                            center_theta=center_theta,
                            center_phi=center_phi,
                        )
                    # visualise the map to check
                    # hp.mollview(cfn_map, title=f"CFN @ {frequency} GHz with injected feature, realisation {realisation}")
                else:
                    cfn_output_path = self.file_templates[output_key].format(frequency=frequency, realisation=realisation, lmax=desired_lmax)
                    if os.path.exists(cfn_output_path) and self.overwrite == False:
                        print(f"CFN map at {frequency} GHz for realisation {realisation} already exists. Skipping processing.")
                        continue
                    cfn_map = self.create_cfn(frequency, realisation, save=True)
                    # hp.mollview(cfn_map, title=f"CFN @ {frequency} GHz, realisation {realisation}")
                hp.write_map(cfn_output_path, cfn_map, overwrite=True)
                print(f"CFN map at {frequency} GHz for realisation {realisation} saved to {cfn_output_path}")
            # Below is only for testing pipeline power by injecting point sources
            if 'extra_feature' in self.components:
                sed_path = os.path.join(
                    self.directory,
                    "processed_maps",
                    f"processed_extra_feature_sed_{output_key}_r{realisation:04d}_lmax{desired_lmax}.npz",
                )
                np.savez(
                    sed_path,
                    frequencies=np.array(frequencies),
                    theta=np.asarray(center_theta, dtype=np.float64),
                    phi=np.asarray(center_phi, dtype=np.float64),
                    sed=sed_matrix,
                    center_pixel_sed=center_pixel_sed,
                )
                print(f"Saved processed extra-feature per-source SED to {sed_path}")
                if center_pixel_sed.size > 0 and np.isfinite(center_pixel_sed).any():
                    ref_vals = center_pixel_sed[:, [0]]
                    center_pixel_sed_norm = np.divide(
                        center_pixel_sed,
                        ref_vals,
                        out=np.full_like(center_pixel_sed, np.nan, dtype=np.float64),
                        where=np.isfinite(ref_vals) & (ref_vals != 0),
                    )
                    n_plot = min(5, center_pixel_sed_norm.shape[0])
                    freq_axis = np.asarray([int(f) for f in frequencies], dtype=np.int64)
                    plt.figure(figsize=(8, 5))
                    for src_idx in range(n_plot):
                        plt.plot(freq_axis, center_pixel_sed_norm[src_idx], marker="o", label=(f"PS {src_idx} "
                                f"(theta={center_theta[src_idx]:.2f}, phi={center_phi[src_idx]:.2f})"))
                    plt.axhline(1.0, color="k", linewidth=1.0, linestyle="--")
                    plt.xlabel("Frequency [GHz]")
                    plt.ylabel(f"Center-pixel SED / {frequencies[0]} GHz")
                    plt.title(f"Processed center-pixel SEDs ({output_key}, first {n_plot} PS, r{realisation:04d})")
                    plt.legend(fontsize=8)
                    plt.tight_layout()
                    sed_plot_path = os.path.join(
                        self.directory,
                        "processed_maps",
                        f"processed_extra_feature_center_pixel_sed_{output_key}_r{realisation:04d}_lmax{desired_lmax}.png",
                    )
                    plt.savefig(sed_plot_path, dpi=150, bbox_inches="tight")
                    plt.show()
                    plt.close()
                    print(f"Saved processed center-pixel SED plot to {sed_plot_path}")


    def create_wavelet_transform(self, comp: str, frequency: str, realisation: int, N_directions: int = 1, 
                                 lam: float = 2.0, method = "jax_cuda", visualise = False):
        """
        Create a wavelet transform of the specified component.

        Parameters:
            comp (str): The component to process (e.g., 'sync', 'noise').
            frequency (str): The frequency of the map.
            realisation (int): The realisation number.
            lmax (int): The maximum multipole for the wavelet transform.
            N_directions (int): Number of directions for the wavelet transform.
            lam (float): lambda factor (scaling) for the wavelet transform.
            visualise (bool): Whether to visualise the wavelet transform.

        Returns:
            np.ndarray: The wavelet transformed map.
        """
        lmax = self.desired_lmax
        L = lmax + 1
        # load in processed map ('real' keeps the 'real' tag in the wavelet/ILC filenames but
        # must read the processed map, never the raw downloaded FITS)
        input_key = "processed_real" if comp == "real" else comp
        wavelet_key, scaling_key = "wavelet_coeffs", "scaling_coeffs"
        if self.sim == "so":
            # SO maps and their wavelet coefficients live under so_ names (so_cfn, so_processed_<comp>, so_wavelet_coeffs)
            input_key = "so_cfn" if comp == "cfn" else "so_processed_" + comp
            wavelet_key, scaling_key = "so_wavelet_coeffs", "so_scaling_coeffs"
        filepath = self.file_templates[input_key].format(frequency=frequency, realisation=realisation, lmax=lmax, lam = lam) # input path
        wavelet_coeffs_path = self.file_templates[wavelet_key]
        scaling_coeffs_path = self.file_templates[scaling_key]
        if os.path.exists(wavelet_coeffs_path.format(comp=comp, frequency=frequency, scale=0, 
                                                     realisation=realisation, lmax=lmax, N_directions=N_directions, lam = lam)) and self.overwrite == False:
            # test if scale 0 exists; this means the transform has already been created
            print(f"Wavelet coefficients for {comp} at {frequency} GHz for realisation {realisation} already exist. Skipping generation.")
            return None
        hp_map = read_map_with_known_order(filepath)
        L = lmax + 1
        mw_map = SamplingConverters.hp_map_2_mw_map(hp_map, lmax=lmax, method = method)
        if visualise:
            MWTools.visualise_mw_map(mw_map, title=f"{comp}", directional = False)
        wavelet_coeffs, scaling_coeffs = MWTools.wavelet_transform_from_map(mw_map, L=L, N_directions=N_directions, lam=lam)
        MWTools.save_wavelet_scaling_coeffs(wavelet_coeffs, scaling_coeffs, comp, frequency, 
                                            realisation, lmax, lam, wavelet_coeffs_path, scaling_coeffs_path,
                                            N_directions=N_directions)
        return wavelet_coeffs, scaling_coeffs
    

    def produce_and_save_wavelet_transforms(self, N_directions: int = 1, lam: float = 2.0, method = "jax_cuda", visualise = False):
        """
        Produce and save wavelet transforms for all components across realisations and frequencies.

        Parameters:
            N_directions (int): Number of directions for the wavelet transform.
            lam (float): lambda factor (scaling) for the wavelet transform.
            method (str): Method to use for visualisation.
            visualise (bool): Whether to visualise the wavelet transform.

        Returns:
            None
        """
        lmax = self.desired_lmax
        for comp in self.wavelet_components:
            for realisation in range(self.realisations):
                realisation += self.start_realisation
                for frequency in self.frequencies:
                    self.create_wavelet_transform(comp, frequency, realisation, N_directions=N_directions, lam=lam, method=method, visualise=visualise)
                    print(f"Wavelet transform for {comp} at {frequency} GHz for realisation {realisation} saved.")

    def create_cmb_wavelet_transform(self, realisation: int, N_directions: int = 1, lam: float = 2.0, method = "jax_cuda"):
        """
        Wavelet transform of the processed CMB map of one realisation: the truth W^CMB_s of the wavelet NN pathway.
        Same route as create_wavelet_transform takes for a CFN map (HEALPix -> MW -> wavelet transform), but the input
        is processed_cmb (no frequency) and the blocks are saved under "processed_cmb_wavelet_coeffs"
        (s0 = scaling function, s{j+1} = wavelet band j, as in "wavelet_coeffs"). No separate scaling_coeffs file.

        Parameters:
            realisation (int): The realisation number.
            N_directions (int): Number of directions for the wavelet transform.
            lam (float): lambda factor (scaling) for the wavelet transform.
            method (str): s2fft method of the HEALPix -> MW conversion.

        Returns:
            list | None: the blocks as saved, or None when they already exist and overwrite is off.
        """
        lmax = self.desired_lmax
        L = lmax + 1
        template = self.file_templates["processed_cmb_wavelet_coeffs"]
        if os.path.exists(template.format(scale=0, realisation=realisation, lmax=lmax, N_directions=N_directions, lam=lam)) and self.overwrite == False:
            # test if scale 0 exists; this means the transform has already been created
            print(f"Wavelet coefficients for processed_cmb for realisation {realisation} already exist. Skipping generation.")
            return None
        hp_map = read_map_with_known_order(self.file_templates["processed_cmb"].format(realisation=realisation, lmax=lmax))
        mw_map = SamplingConverters.hp_map_2_mw_map(hp_map, lmax=lmax, method=method)
        wavelet_coeffs, _ = MWTools.wavelet_transform_from_map(mw_map, L=L, N_directions=N_directions, lam=lam)
        blocks = []
        for scale, wav in enumerate(wavelet_coeffs):
            np_wav = np.array(wav)
            # If N_directions==1 and wav is (1, L, 2L-1), squeeze to (L, 2L-1), as save_wavelet_scaling_coeffs does
            if np_wav.ndim == 3 and np_wav.shape[0] == 1:
                np_wav = np_wav[0]
            np.save(template.format(scale=scale, realisation=realisation, lmax=lmax, N_directions=N_directions, lam=lam), np_wav)
            blocks.append(np_wav)
        return blocks

    def produce_and_save_cmb_wavelet_transforms(self, N_directions: int = 1, lam: float = 2.0, method = "jax_cuda"):
        """
        Produce and save the wavelet transform of processed_cmb for all realisations (see create_cmb_wavelet_transform).

        Parameters:
            N_directions (int): Number of directions for the wavelet transform.
            lam (float): lambda factor (scaling) for the wavelet transform.
            method (str): s2fft method of the HEALPix -> MW conversion.

        Returns:
            None
        """
        for realisation in range(self.realisations):
            realisation += self.start_realisation
            if self.create_cmb_wavelet_transform(realisation, N_directions=N_directions, lam=lam, method=method) is not None:
                print(f"Wavelet transform for processed_cmb for realisation {realisation} saved.")

# processor = ProcessMaps(components=["cmb", "sync"], wavelet_components=["cfn"], frequencies = ["030", "044"], realisations=0, desired_lmax=256, directory="/Scratch/matthew/data/", overwrite=False)
# processor.produce_and_save_cfns()
# processor.produce_and_save_wavelet_transforms(N_directions=1, lam=4.0, method="jax_cuda", visualise=False)
