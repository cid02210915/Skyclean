import os

from .utils import b_tol_tag, FOREGROUND_TOKENS, PYSM_MODELS, foreground_tag
from .custom_s2wav_bandlimits import BANK_TAG


class BtolTemplate(str):
    """
    Filename template of a product that depends on the covariance tolerance b_tol (covariance, weights, ILC maps,
    synthesised maps, spectra and the ML products derived from them). Its ``{btol}`` field is filled automatically
    from the ``N_directions`` keyword of .format() (utils.b_tol_tag, b_tol = 0.01 * N), so call sites need no change;
    pass btol= explicitly to override. Note: str methods (replace, join, ...) return a plain str without this behaviour.
    """
    def format(self, *args, **kwargs):
        if "btol" not in kwargs:
            if "N_directions" not in kwargs:
                raise KeyError(f"this template needs N_directions (or btol=) to fill its b_tol tag: {str(self)}")
            kwargs["btol"] = b_tol_tag(kwargs["N_directions"])
        return str.format(self, *args, **kwargs)


class PysmRealisationTemplate(str):
    """
    Filename template of a PySM d2 / d3 map (raw or processed), which exists in several realisations. Its
    ``{pysm_realisation}`` field defaults to 0 (r00000) when .format() is not given it; the varied PySM set
    (utils.pysm_set) passes the dust realisation of each realisation.
    """
    def format(self, *args, **kwargs):
        kwargs.setdefault("pysm_realisation", 0)
        return str.format(self, *args, **kwargs)


def pixel_ps_foreground_count(components) -> int:
    """Count foreground components used by pixel_ps, excluding cmb/noise/extra_feature."""
    excluded = {"cmb", "noise", "extra_feature"}
    foregrounds = []
    for comp in components:
        comp = str(comp).strip().lower()
        if comp and comp not in excluded and comp not in foregrounds:
            foregrounds.append(comp)
    return len(foregrounds)


def pixel_ps_component_name(components) -> str:
    """Component key for pixel_ps CFNE products."""
    return f"cfne_pix_{pixel_ps_foreground_count(components)}"


def pixel_ps_filename_prefix(components) -> str:
    """Filename prefix for pixel_ps CFNE products."""
    return f"CFNE_pix_{pixel_ps_foreground_count(components)}"


def pixel_ps_filename_prefix_from_component(component: str) -> str | None:
    """Return CFNE pixel-PS filename prefix for a component key like cfne_pix_3."""
    text = str(component).strip().lower()
    prefix = "cfne_pix_"
    if not text.startswith(prefix):
        return None
    count_text = text[len(prefix):]
    if not count_text.isdigit():
        return None
    return f"CFNE_pix_{int(count_text)}"


def register_pixel_ps_component_template(file_templates: dict, output_directories: dict, component: str) -> bool:
    """
    Register a dynamic template for CFNE pixel-PS component keys.

    This lets later stages use --component cfne_pix_N and read maps saved as
    CFNE_pix_N_f{frequency}_r{realisation}_lmax{lmax}.npy.
    """
    prefix = pixel_ps_filename_prefix_from_component(component)
    if prefix is None:
        return False
    file_templates[str(component)] = os.path.join(
        output_directories["cfne"],
        f"{prefix}_f{{frequency}}_r{{realisation:04d}}_lmax{{lmax}}.npy",
    )
    return True


# CFN-type products of the process stage whose name is tagged with the foreground mixture (see utils.foreground_tag)
CFN_PRODUCT_KEYS = ("cfn", "fn", "cfne", "cfne_circ")


def mixture_tagged_component(comp, components) -> str:
    """
    Append the foreground tag of ``components`` to a CFN-type product name: "cfn" -> "cfn-a1-d3-f1-s1",
    "cfn-dust-ff-spindust-sync"; unchanged for the full FFP10 set. Names that are not CFN-type products (raw
    components, "real") or already carry a tag are returned unchanged.
    """
    comp = str(comp)
    if "-" in comp or not (comp in CFN_PRODUCT_KEYS or pixel_ps_filename_prefix_from_component(comp) is not None):
        return comp
    return comp + foreground_tag(components)


def register_mixture_component_template(file_templates: dict, output_directories: dict, component: str) -> bool:
    """
    Register a dynamic template for a mixture-tagged CFN-type component key such as "cfn-a1-d3-f1-s1",
    "cfn-dust-ff-spindust-sync" or "cfne_pix_3-d1": the base key's template with the tag inserted before
    _f{frequency}, in the same directory (cfn-d3-s1_f{frequency}_r{realisation:04d}_lmax{lmax}.npy). Lets later
    stages use --component cfn-a1-d3-f1-s1. Returns False for any other name.
    """
    component = str(component)
    base, sep, tag = component.partition("-")
    if not sep or any(t not in FOREGROUND_TOKENS for t in tag.split("-")):
        return False
    if base not in file_templates and not register_pixel_ps_component_template(file_templates, output_directories, base):
        return False
    directory, name = os.path.split(file_templates[base])
    file_templates[component] = os.path.join(directory, name.replace("_f{frequency}", f"-{tag}_f{{frequency}}", 1))
    return True


class FileTemplates():

    # --- HFI beam filenames live at the data root, HFI_RIMO_BEAMS_R3.01.TAR.GZ from https://pla.esac.esa.int/#docsw ---
    HFI_BEAM_FILE = {
        "100": "Bl_T_R3.01_fullsky_100x100.fits",
        "143": "Bl_T_R3.01_fullsky_143x143.fits",
        "217": "Bl_T_R3.01_fullsky_217x217.fits",
        "353": "Bl_T_R3.01_fullsky_353x353.fits",
        "545": "Bl_T_R3.01_fullsky_545x545.fits",
        "857": "Bl_T_R3.01_fullsky_857x857.fits",
    }

    # templates whose files depend on b_tol (everything from the covariance onwards, and the ML products built on them)
    BTOL_TAGGED = ("covariance_matrices", "weight_vector_matrices", "ilc_maps", "ilc_doubled_maps", "trimmed_maps", "ilc_synth", "ilc_ml", "ilc_spectrum", "ilc_cross_spectrum", "ilc_ml_spectrum", "foreground_estimate", "ilc_residual", "ilc_mwss", "ml_norm_stats", "mask_residual",
                   "wavelet_foreground_estimate", "wavelet_ilc_residual", "wavelet_ml_norm_stats", "ml_wavelet_coeffs")

    # PySM models with several realisations on disk: their raw maps carry an _r{pysm_realisation:05d} tag
    PYSM_REALISATION_MODELS = ("d2", "d3")

    # wavelet / ILC / ML products that get a Simons Observatory counterpart under the key "so_<key>": same folder,
    # file name with an "so_" prefix, so they carry the same tags (frequencies, b_tol, wavelet bank) as the Planck ones
    SO_MIRRORED = ("wavelet_coeffs", "wavelet_c_j", "scaling_coeffs", "f_scal", "doubled_maps", "covariance_matrices",
                   "weight_vector_matrices", "ilc_maps", "ilc_doubled_maps", "trimmed_maps", "ilc_synth", "ilc_spectrum",
                   "ilc_cross_spectrum", "foreground_estimate", "ilc_residual", "ilc_mwss")

    VALID_TOPOLOGIES = (None, "Toy", "E1", "E2", "E3")

    def __init__(self, directory = "data/", start_realisation: int = 0, topology: str | None = None,):
        if topology not in self.VALID_TOPOLOGIES:
            raise ValueError("topology must be None, 'Toy', 'E1', 'E2', or 'E3'.")

        self.directory = directory
        self.topology = topology
        # products of a topology run go to <directory>/<topology>/...; the downloaded maps stay in <directory>
        output_root = directory if topology is None else os.path.join(directory, topology)
        self.output_root = output_root
        self.output_directories = {
            # downloaded maps
            "cmb_realisations": os.path.join(directory, "CMB_realisations/"),
            # processed maps
            "fn": os.path.join(output_root, "FN_realisations"),
            "cfn": os.path.join(output_root, "CFN_realisations"),
            "cfne": os.path.join(output_root, "CFN_realisations"),
            "cfne_circ": os.path.join(output_root, "CFN_realisations"),
            "processed_maps": os.path.join(output_root, "processed_maps"),
            # wavelet transforms
            "wavelet_coeffs": os.path.join(output_root, "wavelet_transforms/wavelet_coeffs"),
            "scaling_coeffs": os.path.join(output_root, "wavelet_transforms/scaling_coeffs"),
            "f_scal": os.path.join(output_root, "SILC/f_scal"),
            # ilc maps
            "doubled_maps": os.path.join(output_root, "SILC/doubled_maps"),
            "covariance_matrix": os.path.join(output_root, "SILC/covariance_matrix"),
            "weight_vector_data": os.path.join(output_root, "SILC/weight_vector_data"),
            "ilc_doubled_wavelet_maps": os.path.join(output_root, "SILC/ilc_doubled_wavelet_maps"),
            "ilc_trimmed_maps": os.path.join(output_root, "SILC/ilc_trimmed_maps"),
            "ilc_synthesised_maps": os.path.join(output_root, "SILC/ilc_synthesised_maps"),
            # ilc_synth spectra
            "ilc_synthesised_spec": os.path.join(output_root, "SILC/ilc_synthesised_spec"),
            "ilc_synthesised_cross_spec": os.path.join(output_root, "SILC/ilc_synthesised_cross_spec"),
            # ML 
            "ml_maps": os.path.join(output_root, "ML/maps"),
            "ml_models": os.path.join(output_root, "ML/models"),
            "cmb_prediction": os.path.join(output_root, "ML/cmb_prediction"),
            "ilc_ml_maps": os.path.join(output_root, "SILC/ilc_ml_maps"),
            "ilc_ml_spec": os.path.join(output_root, "SILC/ilc_ml_spec"),
            # ML maps (randomly generated) for monitoring the pipeline memory usage
            "ml_test_maps": os.path.join(output_root, "ML/test_maps"),
        }

        for key, value in self.output_directories.items():
            if not os.path.exists(value):
                print(f"Creating directory: {value}")
                os.makedirs(value, exist_ok=True)

        # Simons Observatory inputs. Added after the loop above, so it is not created by the Planck runs: the SO
        # download step creates it on first write.
        self.output_directories["so_realisations"] = os.path.join(directory, "SO_realisations/")

        # wavelet NN pathway (one network per wavelet block). Not created here: the pathway creates them on first
        # write, so the runs of the map-level pipelines make no new folders.
        self.wavelet_ml_directories = {
            "ml_wavelet_maps": os.path.join(output_root, "ML_wavelet/maps"),
            "ml_wavelet_models": os.path.join(output_root, "ML_wavelet/models"),
            "ml_wavelet_cmb_prediction": os.path.join(output_root, "ML_wavelet/cmb_prediction"),
        }

        
        self.download_templates = {
            "sync": "http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=COM_SimMap_synchrotron-ffp10-skyinbands-{frequency}_2048_R3.00_full.fits",
            "dust": "http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=COM_SimMap_thermaldust-ffp10-skyinbands-{frequency}_2048_R3.00_full.fits",
            "noise":"http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=ffp10_noise_{frequency}_full_map_mc_{realisation:05d}.fits",
            'tsz':  "http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=COM_SimMap_thermalsz-ffp10-skyinbands-{frequency}_2048_R3.00_full.fits",
            "cib":  "http://pla.esac.esa.int/pla/aio/product-action?MAP.MAP_ID=COM_CompMap_CIB-GNILC-F{frequency}_2048_R2.00.fits",
            # "mask": "https://irsa.ipac.caltech.edu/data/Planck/release_2/ancillary-data/masks/HFI_Mask_GalPlane-apo{apodization}_2048_R2.00.fits",  # Planck 2015 Galactic-plane masks (GAL020..GAL099 fields)
            "mask": "https://irsa.ipac.caltech.edu/data/Planck/release_3/ancillary-data/masks/COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits",  # Planck 2018 common CMB intensity mask (binary, fsky=0.78)
            # point sources 
            "strongirps": "http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=COM_SimMap_strongirps-ffp10-skyinbands-{frequency}_4096_R3.00_full.fits",
            "strongradiops": "http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=COM_SimMap_strongradiops-ffp10-skyinbands-{frequency}_4096_R3.00_full.fits",
            "faintirps": "http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=COM_SimMap_faintirps-ffp10-skyinbands-{frequency}_4096_R3.00_full.fits",
            "faintradiops": "http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=COM_SimMap_faintradiops-ffp10-skyinbands-{frequency}_4096_R3.00_full.fits",
            "clusterirps": "http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=COM_SimMap_clusterirps-ffp10-skyinbands-{frequency}_2048_R3.00_full.fits",
            "co": "http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=COM_SimMap_co-ffp10-skyinbands-{frequency}_2048_R3.00_full.fits",
            # diffuse
            "freefree": "http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=COM_SimMap_freefree-ffp10-skyinbands-{frequency}_2048_R3.00_full.fits",
            "ksz": "http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=COM_SimMap_kineticsz-ffp10-skyinbands-{frequency}_2048_R3.00_full.fits",
            "spindust": "http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=COM_SimMap_spindust-ffp10-skyinbands-{frequency}_2048_R3.00_full.fits",
            "stronguchii": "http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=COM_SimMap_stronguchii-ffp10-skyinbands-{frequency}_4096_R3.00_full.fits",
            # total FFP10 simulated frequency maps: CMB + foregrounds + noise/instrument simulation
            "total": "http://pla.esac.esa.int/pla/aio/product-action?SIMULATED_MAP.FILE_ID=ffp10_newdust_total_{frequency}_full_map.fits",
            "real": {
                "030": "https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/maps/LFI_SkyMap_030_1024_R3.00_full.fits",
                "044": "https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/maps/LFI_SkyMap_044_1024_R3.00_full.fits",
                "070": "https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/maps/LFI_SkyMap_070_1024_R3.00_full.fits",
                "100": "https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/maps/HFI_SkyMap_100_2048_R3.01_full.fits",
                "143": "https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/maps/HFI_SkyMap_143_2048_R3.01_full.fits",
                "217": "https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/maps/HFI_SkyMap_217_2048_R3.01_full.fits",
                "353": "https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/maps/HFI_SkyMap_353_2048_R3.01_full.fits",
                "545": "https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/maps/HFI_SkyMap_545_2048_R3.01_full.fits",
                "857": "https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/maps/HFI_SkyMap_857_2048_R3.01_full.fits",
            },
        }
        if topology is None:
            cmb_input_file = os.path.join(
                self.output_directories["cmb_realisations"],
                "cmb_r{realisation:04d}.fits",
            )

        elif topology == "Toy":
            cmb_input_file = (
                "/home/agnes/Skyclean/docs/circle/"
                "step1_injected_pair_nside512_lmax800/"
                "injected_map.fits"
            )

        elif topology == "E1":
            cmb_input_file = (
                "/home/agnes/Skyclean/Skyclean/docs/circle/"
                "E1_r{realisation:03d}_nside256_lmax600.fits" # has to be changed to a way that accept a more general naming
            )
        elif topology == "E2":
            cmb_input_file = (
                "/home/agnes/Skyclean/Skyclean/docs/circle/"
                "E2_r{realisation:03d}.fits"
            )
        elif topology == "E3":
            cmb_input_file = (
                "/home/agnes/Skyclean/Skyclean/docs/circle/"
                "E3_r{realisation:03d}.fits"
            )
        else:
            raise ValueError(
                "topology must be None, 'Toy', 'E1', 'E2', or 'E3'."
            )

        # ==================================================
        # Simons Observatory / LAMBDA 2019 simulations
        # ==================================================
        self.so_download_templates = {
            # Frequency-independent in K_CMB / thermodynamic units
            "ksz": "https://lambda.gsfc.nasa.gov/data/tools/so_v3/148_ksz_healpix_nopell_Nside4096_DeltaT_uK.fits",
            # Frequency-independent Compton-y map
            "tsz": "https://lambda.gsfc.nasa.gov/data/tools/so_v3/tSZ_skymap_healpix_nopell_Nside4096_y_tSZrescale0p75.fits",
            # Frequency-dependent foreground maps
            "cib": "https://lambda.gsfc.nasa.gov/data/tools/so_v3/{frequency}_ir_pts_healpix_nopell_Nside4096_DeltaT_uK_lininterp_CIBrescale0p75.fits",
            "radio": "https://lambda.gsfc.nasa.gov/data/tools/so_v3/{frequency}_rad_pts_healpix_nopell_Nside4096_DeltaT_uK_fluxcut148_7mJy_lininterp.fits",
            "dust": "https://lambda.gsfc.nasa.gov/data/tools/so_v3/{frequency}_dust_healpix_nopell_Nside4096_DeltaT_uK_lininterp.fits",
            "lowfreq_galactic": "https://lambda.gsfc.nasa.gov/data/tools/so_v3/commander_synch_freefree_AME_{frequency}_Equ_uK_smooth17arcmin.fits",
        }

        # SO downloaded maps
        self.so_file_templates = {
            # Use the same unlensed CMB realisation as the existing pipeline
            "cmb": cmb_input_file,

            # Frequency-independent SO components
            "ksz": os.path.join(self.output_directories["so_realisations"], "ksz.fits"),
            "tsz": os.path.join(self.output_directories["so_realisations"], "tsz_y.fits"),

            # Frequency-dependent SO foregrounds
            "cib": os.path.join(self.output_directories["so_realisations"], "cib_f{frequency}.fits"),
            "radio": os.path.join(self.output_directories["so_realisations"],"radio_f{frequency}.fits"),
            "dust": os.path.join(self.output_directories["so_realisations"], "dust_f{frequency}.fits"),
            "lowfreq_galactic": os.path.join(self.output_directories["so_realisations"],"lowfreq_galactic_f{frequency}.fits"),
        }

        self.file_templates = {
        # ---------------- downloaded maps ----------------
        "cmb":   cmb_input_file,
        "sync":  os.path.join(self.output_directories["cmb_realisations"], "sync_f{frequency}.fits"),
        "dust":  os.path.join(self.output_directories["cmb_realisations"], "dust_f{frequency}.fits"),
        "noise": os.path.join(self.output_directories["cmb_realisations"], "noise_f{frequency}_r{realisation:05d}.fits"),
        "tsz":   os.path.join(self.output_directories["cmb_realisations"], "tsz_f{frequency}.fits"),
        "cib":   os.path.join(self.output_directories["cmb_realisations"], "cib_f{frequency}.fits"),
        "strongirps": os.path.join(self.output_directories["cmb_realisations"], "strongirps_f{frequency}.fits"),
        "strongradiops": os.path.join(self.output_directories["cmb_realisations"], "strongradiops_f{frequency}.fits"),
        "faintirps": os.path.join(self.output_directories["cmb_realisations"], "faintirps_f{frequency}.fits"),
        "faintradiops": os.path.join(self.output_directories["cmb_realisations"], "faintradiops_f{frequency}.fits"),
        "clusterirps": os.path.join(self.output_directories["cmb_realisations"], "clusterirps_f{frequency}.fits"),
        "co": os.path.join(self.output_directories["cmb_realisations"], "co_f{frequency}.fits"),
        "freefree": os.path.join(self.output_directories["cmb_realisations"], "freefree_f{frequency}.fits"),
        "ksz": os.path.join(self.output_directories["cmb_realisations"], "ksz_f{frequency}.fits"),
        "spindust": os.path.join(self.output_directories["cmb_realisations"], "spindust_f{frequency}.fits"),
        "stronguchii": os.path.join(self.output_directories["cmb_realisations"], "stronguchii_f{frequency}.fits"),
        "total": os.path.join(self.output_directories["cmb_realisations"], "total_f{frequency}.fits"),
        "real": os.path.join(self.output_directories["cmb_realisations"], "real_f{frequency}.fits"),
        # ---------------- processed maps ----------------
        "processed_cmb":   os.path.join(self.output_directories["processed_maps"], "processed_cmb_r{realisation:04d}_lmax{lmax}.npy"),
        "processed_sync":  os.path.join(self.output_directories["processed_maps"], "processed_sync_f{frequency}_lmax{lmax}.npy"),
        "processed_dust":  os.path.join(self.output_directories["processed_maps"], "processed_dust_f{frequency}_lmax{lmax}.npy"),
        "processed_noise": os.path.join(self.output_directories["processed_maps"], "processed_noise_f{frequency}_r{realisation:05d}_lmax{lmax}.npy"),
        "processed_tsz":   os.path.join(self.output_directories["processed_maps"], "processed_tsz_f{frequency}_lmax{lmax}.npy"),
        "processed_cib":   os.path.join(self.output_directories["processed_maps"], "processed_cib_f{frequency}_lmax{lmax}.npy"),
        "processed_strongirps":   os.path.join(self.output_directories["processed_maps"], "processed_strongirps_f{frequency}_lmax{lmax}.npy"),
        "processed_strongradiops":   os.path.join(self.output_directories["processed_maps"], "processed_strongradiops_f{frequency}_lmax{lmax}.npy"),
        "processed_faintirps":   os.path.join(self.output_directories["processed_maps"], "processed_faintirps_f{frequency}_lmax{lmax}.npy"),
        "processed_faintradiops":   os.path.join(self.output_directories["processed_maps"], "processed_faintradiops_f{frequency}_lmax{lmax}.npy"),
        "processed_clusterirps":   os.path.join(self.output_directories["processed_maps"], "processed_clusterirps_f{frequency}_lmax{lmax}.npy"),
        "processed_co":   os.path.join(self.output_directories["processed_maps"], "processed_co_f{frequency}_lmax{lmax}.npy"),
        "processed_freefree":   os.path.join(self.output_directories["processed_maps"], "processed_freefree_f{frequency}_lmax{lmax}.npy"),
        "processed_ksz":   os.path.join(self.output_directories["processed_maps"], "processed_ksz_f{frequency}_lmax{lmax}.npy"),
        "processed_spindust":   os.path.join(self.output_directories["processed_maps"], "processed_spindust_f{frequency}_lmax{lmax}.npy"),
        "processed_stronguchii":   os.path.join(self.output_directories["processed_maps"], "processed_stronguchii_f{frequency}_lmax{lmax}.npy"),
        "processed_extra_feature": os.path.join(
            self.output_directories["processed_maps"],
            "processed_extra_feature_{ps_mode}_f{frequency}_r{realisation:04d}_lmax{lmax}.npy",
        ),
        "cfn":             os.path.join(self.output_directories["cfn"],            "cfn_f{frequency}_r{realisation:04d}_lmax{lmax}.npy"),
        "fn":              os.path.join(self.output_directories["fn"],             "fn_f{frequency}_r{realisation:04d}_lmax{lmax}.npy"),
        "cfne":            os.path.join(self.output_directories["cfne"],           "cfne_f{frequency}_r{realisation:04d}_lmax{lmax}.npy"),
        "cfne_circ":       os.path.join(self.output_directories["cfne_circ"],      "cfne_circ_f{frequency}_r{realisation:04d}_lmax{lmax}.npy"),
        "processed_total": os.path.join(self.output_directories["processed_maps"], "processed_total_f{frequency}_lmax{lmax}.npy"),
        "processed_real": os.path.join(self.output_directories["processed_maps"], "processed_real_f{frequency}_lmax{lmax}.npy"),

        # ---------------- SO processed maps ----------------
        "so_processed_cmb": os.path.join(self.output_directories["processed_maps"], "so_processed_cmb_r{realisation:04d}_lmax{lmax}.npy"),
        "so_processed_ksz": os.path.join(self.output_directories["processed_maps"], "so_processed_ksz_lmax{lmax}.npy"),
        "so_processed_tsz": os.path.join(self.output_directories["processed_maps"], "so_processed_tsz_f{frequency}_lmax{lmax}.npy"),
        "so_processed_cib": os.path.join(self.output_directories["processed_maps"], "so_processed_cib_f{frequency}_lmax{lmax}.npy"),
        "so_processed_radio": os.path.join(self.output_directories["processed_maps"], "so_processed_radio_f{frequency}_lmax{lmax}.npy"),
        "so_processed_dust": os.path.join(self.output_directories["processed_maps"], "so_processed_dust_f{frequency}_lmax{lmax}.npy"),
        "so_processed_lowfreq_galactic": os.path.join(self.output_directories["processed_maps"], "so_processed_lowfreq_galactic_f{frequency}_lmax{lmax}.npy"),
        "so_processed_noise": os.path.join(self.output_directories["processed_maps"], "so_processed_noise_f{frequency}_r{realisation:04d}_lmax{lmax}.npy"),
        "so_cfn": os.path.join(self.output_directories["cfn"], "so_cfn_f{frequency}_r{realisation:04d}_lmax{lmax}.npy"),
        "so_fn": os.path.join(self.output_directories["fn"], "so_fn_f{frequency}_r{realisation:04d}_lmax{lmax}.npy"),

        # ---------------- wavelet transforms ----------------
        "wavelet_coeffs": os.path.join(
            self.output_directories["wavelet_coeffs"],
            "{comp}_wavelet_f{frequency}_s{scale}_r{realisation:05d}_lmax{lmax}_N{N_directions}_lam{lam}.npy"
        ),
        # Alias for older code that expects 'wavelet_c_j'
        "wavelet_c_j": os.path.join(
            self.output_directories["wavelet_coeffs"],
            "{comp}_wavelet_f{frequency}_s{scale}_r{realisation:05d}_lmax{lmax}_N{N_directions}_lam{lam}.npy"
        ),
        "scaling_coeffs": os.path.join(
            self.output_directories["scaling_coeffs"],
            "{comp}_scaling_f{frequency}_r{realisation:05d}_lmax{lmax}_N{N_directions}_lam{lam}.npy"
        ),
        "f_scal": os.path.join(
            self.output_directories["f_scal"],
            "f_scal_{extract_comp}_s{scale}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}.npy"
        ),

        # ---------------- ILC intermediates & outputs (matches ILC_wav_coeff_maps_MP) ----------------
        # IMPORTANT: these use {component}, {extract_comp}, and US spelling {realisation}
        # Per-frequency, per-scale doubled wavelet maps (still per input component)
        "doubled_maps": os.path.join(
            self.output_directories["doubled_maps"],
            "doubled_{component}_f{frequency}_s{scale}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}.npy"
        ),

        # Covariance matrices per scale over the whole band-set (frequencies join tag, e.g. 30_44_70_...)
        "covariance_matrices": os.path.join(
            self.output_directories["covariance_matrix"],
            "cov_MW_{component}_f{frequencies}_s{scale}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}.npy"
        ),

        # Weights per scale; {type} is "weight_vector" for the plain ILC, otherwise the ilc_mode tag
        # ("cilc-dp-tsz", "pcilc-dp-tsz-eps0.1"). {frequencies} is the band-set tag (e.g. 030_044_070).
        "weight_vector_matrices": os.path.join(
            self.output_directories["weight_vector_data"],
            "{component}_{type}_{extract_comp}_f{frequencies}_s{scale}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}.npy"
        ),

        # Per-scale ILC maps at doubled resolution (function expects key 'ilc_maps')
        "ilc_maps": os.path.join(
            self.output_directories["ilc_doubled_wavelet_maps"],
            "{mode}_ilc_doubled_{component}_{extract_comp}_f{frequencies}_s{scale}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}.npy"
        ),

        # Legacy alias (same path)
        "ilc_doubled_maps": os.path.join(
            self.output_directories["ilc_doubled_wavelet_maps"],
            "{mode}_ilc_doubled_{component}_{extract_comp}_f{frequencies}_s{scale}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}.npy"
        ),
        
        # Per-scale maps trimmed back to original resolution (function expects key 'trimmed_maps')
        "trimmed_maps": os.path.join(
            self.output_directories["ilc_trimmed_maps"],
            "{mode}_ilc_trimmed_{component}_{extract_comp}_f{frequencies}_s{scale}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}.npy"
        ),

        # Final synthesized map — records target (extract_comp), source (component), and band-set
        "ilc_synth": os.path.join(
            self.output_directories["ilc_synthesised_maps"],
            "{mode}_{extract_comp}_from-{component}_f{frequencies}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}.npy"
        ),

        # ML-cleaned map; {ml} is "ml", "ml-masked" (model trained with the masked loss) "ml-masked-mask<KK>" (--mask-index) or "ml-masked-ilc-mask<KK>" (--residual-mask), see utils.ml_tag
        'ilc_ml': os.path.join(
            self.output_directories["ilc_ml_maps"], 
            "{mode}_{ml}_{extract_comp}_from-{component}_f{frequencies}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}_rn{rn}_batch{batch}_epo{epochs}_lr{lr}_mom{momentum}_chs{chs}.npy"
        ),


        # Optional: power spectrum
        "processed_cmb_spectrum":os.path.join(
            self.output_directories["processed_maps"],
            "processed_cmb_spectrum_r{realisation:04d}_lmax{lmax}.npy"
        ),
            
        "ilc_spectrum": os.path.join(
            self.output_directories["ilc_synthesised_spec"],
            "{mode}_{extract_comp}_from-{component}_spectrum_f{frequencies}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}.npy"
        ),

        # Optional: cross power spectrum (e.g. ILC vs processed)
        "ilc_cross_spectrum": os.path.join(
            self.output_directories["ilc_synthesised_cross_spec"],
            "{mode}_{extract_comp}_from-{component}_x-{other}_spectrum_f{frequencies}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}.npy"
        ),

        # Improved ILC power spectrum after ML
        'ilc_ml_spectrum': os.path.join(
            self.output_directories["ilc_ml_spec"], 
            "{mode}_{ml}_{extract_comp}_from-{component}_spectrum_f{frequencies}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}_rn{rn}_batch{batch}_epo{epochs}_lr{lr}_mom{momentum}_chs{chs}.npy"
        ),


        # ---------------- ML ----------------
        # network input / target / ILC map on the MWSS grid; _float{precision} (32 or 64) is the precision they are stored in
        "foreground_estimate": os.path.join(self.output_directories["ml_maps"], "foreground_estimate_{component}_f{frequencies}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}_{mode}_float{precision}.npy"),
        "ilc_residual":       os.path.join(self.output_directories["ml_maps"], "ilc_residual_from-{component}_f{frequencies}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}_{mode}_float{precision}.npy"),
        "ilc_mwss":           os.path.join(self.output_directories["ml_maps"], "ilc_mwss_from-{component}_f{frequencies}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}_{mode}_float{precision}.npy"),
        # train-split normalisation statistics (signed-log mean/std of F and R), fitted once by CMBFreeILC.find_dataset_mean_std;
        # stored in the model run folder ML/models/<run_id>/ next to the checkpoints they belong to
        "ml_norm_stats":      os.path.join(self.output_directories["ml_models"], "{run_id}", "norm_stats_{component}_f{frequencies}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}_{mode}_ntrain{n_train}.npz"),
        # ML test maps (randomly generated) for memory check
        "test_foreground_estimate": os.path.join(self.output_directories["ml_test_maps"], "test_foreground_estimate_r{realisation:04d}_lmax{lmax}_N{N_directions}.npy"),
        "test_ilc_residual":       os.path.join(self.output_directories["ml_test_maps"], "test_ilc_residual_r{realisation:04d}_lmax{lmax}_N{N_directions}.npy"),
        "test_ilc_ml_map": os.path.join(self.output_directories["ml_test_maps"], "test_ilc_ml_map_r{realisation:04d}_lmax{lmax}_N{N_directions}_rn{rn}_batch{batch}_epo{epochs}_lr{lr}_mom{momentum}_chs{chs}.npy"),

        # ---------------- wavelet NN pathway ----------------
        # {scale} is the disk index of the block: s0 = scaling function, s{j+1} = wavelet band j (as in wavelet_coeffs)
        # wavelet coefficients of processed_cmb, W^CMB_s (MW sampling at the block's band-limit; no frequency)
        "processed_cmb_wavelet_coeffs": os.path.join(self.output_directories["wavelet_coeffs"], "processed_cmb_wavelet_s{scale}_r{realisation:05d}_lmax{lmax}_N{N_directions}_lam{lam}.npy"),
        # network input X_s = W^CFN_s - W^ILC_s and target T_s = W^ILC_s - W^CMB_s of one block, on the block's MWSS grid (float64)
        "wavelet_foreground_estimate": os.path.join(self.wavelet_ml_directories["ml_wavelet_maps"], "foreground_estimate_{component}_f{frequencies}_s{scale}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}_{mode}.npy"),
        "wavelet_ilc_residual":        os.path.join(self.wavelet_ml_directories["ml_wavelet_maps"], "ilc_residual_from-{component}_f{frequencies}_s{scale}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}_{mode}.npy"),
        # train-split normalisation statistics of one block, in that block's model folder ML_wavelet/models/<run_id>/scale_<s>/
        "wavelet_ml_norm_stats":       os.path.join(self.wavelet_ml_directories["ml_wavelet_models"], "{run_id}", "scale_{scale}", "norm_stats_{component}_f{frequencies}_s{scale}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}_{mode}_ntrain{n_train}.npz"),
        # ML-cleaned wavelet coefficients W^ML_s = W^ILC_s - predicted residual (same format as trimmed_maps);
        # {checkpoints} = the checkpoint epochs of blocks 0..J joined by "-", e.g. 300-300-212-187-300
        "ml_wavelet_coeffs":           os.path.join(self.wavelet_ml_directories["ml_wavelet_cmb_prediction"], "{run_id}", "checkpoint_{checkpoints}", "ml_wavelet_coeffs", "{mode}_ml-wavelet_coeffs_{component}_{extract_comp}_f{frequencies}_s{scale}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}.npy"),

        # ---------------- mask for ML ----------------
        # "mask": os.path.join(directory, "HFI_Mask_GalPlane-apo{apodization}_2048_R2.00.fits"),  # Planck 2015 Galactic-plane masks
        "mask": os.path.join(directory, "COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits"),  # Planck 2018 common CMB intensity mask
        # glob pattern of mask {index} (1..30, fsky 0.78 -> 0.99), selected with --mask-index
        "mask_fsky": os.path.join(directory, "masks_fsky_078_to_099", "mask_{index:02d}_fsky_*_nside256.fits"),
        # glob pattern of the ILC residual masks of one SILC configuration (HEALPix RING .npy, NSIDE 256, one file per
        # fsky); --residual-mask K selects the K-th of them in increasing fsky
        "mask_residual": os.path.join(directory, "residual_masks_80_20_binary", "{mode}_{extract_comp}_from-{component}_f{frequencies}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}_fsky*.npy"),

        }

        # PySM foreground models (pre-generated with pysm3 outside the pipeline, one map per model and band, already in
        # K_CMB, NSIDE 512 / lmax 512): raw "pysm_<model>" maps and their "processed_pysm_<model>" caches
        # d2 and d3 have several realisations (PySM_d2_030GHz_r00003_nside512_...), tagged in the processed cache too:
        # .format(pysm_realisation=...) picks one, r00000 when not given (see PysmRealisationTemplate below)
        for model in PYSM_MODELS:
            r_tag = "_r{pysm_realisation:05d}" if model in self.PYSM_REALISATION_MODELS else ""
            self.file_templates[f"pysm_{model}"] = os.path.join(
                self.output_directories["cmb_realisations"], f"PySM_{model}_{{frequency}}GHz{r_tag}_nside512_lmax512_I_Kcmb.fits"
            )
            self.file_templates[f"processed_pysm_{model}"] = os.path.join(
                self.output_directories["processed_maps"], f"processed_pysm_{model}_f{{frequency}}{r_tag}_lmax{{lmax}}.npy"
            )

        # SO wavelet / ILC / ML products (see SO_MIRRORED)
        for key in self.SO_MIRRORED:
            folder, name = os.path.split(self.file_templates[key])
            self.file_templates["so_" + key] = os.path.join(folder, "so_" + name)

        # wavelet-bank-dependent products (every template with a lam field): add the bank tag after it,
        # e.g. ..._lam2.0_bank128-150_...; BANK_TAG is empty for the default bank
        for key, template in self.file_templates.items():
            self.file_templates[key] = template.replace("_lam{lam}", "_lam{lam}" + BANK_TAG)

        # PySM d2 / d3 maps: {pysm_realisation} defaults to 0 at .format() time
        for model in self.PYSM_REALISATION_MODELS:
            for key in (f"pysm_{model}", f"processed_pysm_{model}"):
                self.file_templates[key] = PysmRealisationTemplate(self.file_templates[key])

        # b_tol-dependent products: {btol} is filled from N_directions at .format() time (see BtolTemplate)
        for key in self.BTOL_TAGGED:
            self.file_templates[key] = BtolTemplate(self.file_templates[key])
            if key in self.SO_MIRRORED:
                self.file_templates["so_" + key] = BtolTemplate(self.file_templates["so_" + key])

    # put beams fit files inside 'HFI_beams' folder inside data directory
    def hfi_beam_path(self, frequency: str) -> str:
        """Return full path to the HFI beam file for a given frequency."""
        fname = self.HFI_BEAM_FILE[str(frequency)]
        return os.path.join(self.directory, "HFI_beams", fname)
     
    @staticmethod
    def create_dir(directory: str):
        """
        Create a directory if it does not exist.

        Parameters:
            dir (str): The path of the directory to create.

        Returns:
            None
        """
        if not os.path.exists(directory):
            print("Creating directory:", directory)
            os.makedirs(directory)
        else:
            pass

    def print_one_example_per_type(self):
        """
        Print a single example file (if any) from each managed output directory.
        """
        base = os.path.abspath(self.directory)
        for key, root in self.output_directories.items():
            example = None
            for r, _, files in os.walk(root):
                if files:
                    # pick the first file we see; simple and fast
                    example = os.path.join(r, files[0])
                    break
            if example:
                rel = os.path.relpath(example, base)
                print(f"{key}: {rel}")
            else:
                print(f"{key}: (no files)")