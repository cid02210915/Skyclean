from skyclean.silc.utils import b_tol_tag
from skyclean.silc.custom_s2wav_bandlimits import BANK_TAG
import healpy as hp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .map_tools import *
from .utils import *
from .file_templates import *
from .power_spec import *
from ..ml.data import CMBFreeILC
from ..ml.inference import Inference


class Visualise(): 
    def __init__(self, inference: Inference, component: str, extract_comp: str, frequencies: list, realisation: int, lmax: int, lam_list: float = [2.0], directory: str = "data/",
                 rn: int = 30, N_directions: int = 1, deproject: list | None = None, batch_size: int = 32, epochs: int = 120, 
                 pcilc_eps: float | None = None,
                 learning_rate: float = 1e-3, momentum: float = 0.9, chs: list = None, nsamp: int = 1200, 
                 ):
        """
        Parameters:
            frequencies (list): List of frequencies to visualise.
            realisation (int): The realisation number to visualise.
            lmax (int): Maximum multipole for the visualisation.
            lam_list (list): List of lambda values for the ILC. 
            directory (str): Directory where data is stored / saved to.
        """
        self.inference = inference
        self.component = component
        self.extract_comp = extract_comp
        self.frequencies = frequencies
        self.realisation = realisation
        self.lmax = lmax
        self.N_directions = N_directions
        self.directory = directory
        self.lam_list = lam_list
        self.lr = learning_rate
        self.rn = rn
        self.batch_size = batch_size
        self.epochs = epochs
        self.momentum = momentum
        self.chs = chs
        self.nsamp = nsamp
        self.deproject = normalise_deproject(deproject, extract_comp)  # components deprojected by the cILC; [] for the plain ILC
        self.pcilc_eps = pcilc_eps
        self.ml = ml_tag(getattr(inference, "masked", False), getattr(inference, "mask_index", None), getattr(inference, "residual_mask", None))  # "ml-masked[-mask<KK>]" when the model was trained masked

        files = FileTemplates(directory)
        self.file_templates = files.file_templates
        self.output_directories = files.output_directories

        self.data_handler = CMBFreeILC(extract_comp=extract_comp, component=component, frequencies=frequencies, realisations=rn, lmax=lmax, N_directions=N_directions, lam=lam_list[0], nsamp=nsamp, deproject=deproject, pcilc_eps=pcilc_eps, batch_size=batch_size, split=[0.8, 0.2], directory=directory)


    def visualise_maps(self, comps: list):
        """
        visualise maps for each frequency and component.

        Parameters: 
            comps (list): List of components to visualise. e.g. ['sync', 'cmb', 'noise'].
        """
        file_templates = {}
        for comp in comps: 
            file_templates[comp] = self.file_templates[comp]
        frequencies = self.frequencies
        realisation = self.realisation
        lmax = self.lmax
        # setup figure
        nrows = len(list(file_templates.keys()))
        ncols = len(frequencies)
        fig = plt.figure(figsize=(5*ncols, 5*nrows))
        for i,(comp,file_template) in enumerate(file_templates.items()):
            for j, freq in enumerate(frequencies):
                fp = file_template.format(frequency=freq, realisation = realisation, lmax=lmax)
                if comp == "ilc_synth":
                    mw_map = np.load(fp)
                    hp_map = SamplingConverters.mw_map_2_hp_map(mw_map, lmax=lmax)
                else:
                    hp_map, _ = hp.read_map(fp, h=True)
                panel = j + i*ncols + 1
                if comp == "sync_map": # plot log scale for sync
                    hp.mollview(
                        hp_map,
                        fig=fig.number,
                        sub=(nrows, ncols, panel),
                        title=f"{comp} @ {freq} GHz",
                        unit="K",
                        cbar=True       
                    )
                else:
                    hp.mollview(
                    hp_map,
                    fig=fig.number,
                    sub=(nrows, ncols, panel),
                    title=f"{comp} @ {freq} GHz",
                    unit="K",
                    cbar=True      
                    )
            #cb = fig.colorbar(hp.graticule(), ax=fig.axes, orientation="horizontal", fraction=0.05, pad=0.07)
        plt.tight_layout()
        #plt.savefig('components.pdf', dpi=1400)
        plt.show()

    def visualise_wavelet_maps(self, comps: list = ['cmb', 'cfn', 'ilc'],
                               scales: list | None = None,
                               lam: float | None = None,
                               mode: str | None = None,
                               nsamp: int | None = None):
        """
        visualise wavelet maps for each frequency and scale.

        CURRENTLY HARDCODED SO THAT COMPS SHOULD BE ['cmb', 'cfn', 'ilc']

        Parameters:
            comps (list): List of components to visualise. e.g. ['cmb', 'cfn', 'ilc'].
            scales (list): Wavelet band indices to show. Defaults to every band in the bank.
            lam (float): lambda used when the coefficients were written. Defaults to lam_list[0].
            mode (str): ILC mode tag in the trimmed-map filenames ('ilc'/'cilc-dp-*'/'pcilc-dp-*-eps*').
            nsamp (int): nsamp tag in the trimmed-map filenames.
        """
        import s2wav.filters as s2wav_filters

        lam   = self.lam_list[0] if lam is None else lam
        nsamp = self.nsamp if nsamp is None else nsamp
        mode  = ilc_mode(deproject=self.deproject, pcilc_eps=self.pcilc_eps) if mode is None else mode

        realisation = self.realisation
        lmax        = self.lmax
        frequencies = self.frequencies

        if scales is None:
            filt = s2wav_filters.filters_directional_vectorised(
                lmax + 1, self.N_directions, lam=lam
            )
            scales = list(range(len(filt[0])))

        def _band_path(comp, freq, scale):
            """Fully-specified path for one wavelet band."""
            if comp == 'ilc':
                return self.file_templates['trimmed_maps'].format(
                    mode=mode, component=self.component, extract_comp=self.extract_comp,
                    frequencies="_".join(str(x) for x in frequencies),
                    scale=scale, realisation=realisation, lmax=lmax,
                    N_directions=self.N_directions, lam=lam, nsamp=nsamp,
                )
            return self.file_templates['wavelet_coeffs'].format(
                comp=comp, frequency=freq, scale=scale, realisation=realisation,
                lmax=lmax, N_directions=self.N_directions, lam=lam,
            )

        def _load_band(comp, freq, scale):
            arr = np.real(np.load(_band_path(comp, freq, scale)))
            # directional bands are (2N-1, L, 2L-1); show the first orientation
            return arr[0] if arr.ndim == 3 else arr

        n_freq   = len(frequencies)
        n_scales = len(scales)
        # four blocks: CFN (n_freq), ILC (1), CFN–ILC (n_freq), CMB-only–ILC (1)
        nrows = 2*n_freq + 2
        ncols = n_scales

        fig = plt.figure(figsize=(5*ncols, 5*nrows))
        fig.subplots_adjust(top=0.90, left=0.12, right=0.98, hspace=0.3)

        # 1) CFN block
        cfn_bands = {}
        for i, freq in enumerate(frequencies):
            cfn_bands[freq] = [_load_band('cfn', freq, s) for s in scales]
            for j, band in enumerate(cfn_bands[freq]):
                MWTools.visualise_mw_map(
                    band, title="",
                    fig=fig, nrows=nrows, ncols=ncols, panel=i*ncols + j + 1,
                )

        # 2) ILC row
        ilc_bands = [_load_band('ilc', None, s) for s in scales]
        ilc_row = n_freq
        for j, band in enumerate(ilc_bands):
            MWTools.visualise_mw_map(
                band, title="",
                fig=fig, nrows=nrows, ncols=ncols, panel=ilc_row*ncols + j + 1,
            )

        # 3) CFN–ILC block
        for i, freq in enumerate(frequencies):
            diff_row = n_freq + 1 + i
            for j, band in enumerate(cfn_bands[freq]):
                MWTools.visualise_mw_map(
                    band - ilc_bands[j], title="",
                    fig=fig, nrows=nrows, ncols=ncols, panel=diff_row*ncols + j + 1,
                )

        # 4) CMB-only–ILC bottom row (first frequency)
        cmb_bands = [_load_band('cmb', frequencies[0], s) for s in scales]
        bottom = 2*n_freq + 1
        for j, band in enumerate(cmb_bands):
            MWTools.visualise_mw_map(
                band - ilc_bands[j], title="",
                fig=fig, nrows=nrows, ncols=ncols, panel=bottom*ncols + j + 1,
            )

        # — Column titles at top —
        for j, scale in enumerate(scales):
            x = (j + 0.5)/ncols
            fig.text(
                x, 0.96,
                f"Scale {scale}",
                ha='center', va='bottom',
                fontsize=14, fontweight='bold'
            )

        # — titles at top of each block —
        blocks = [
            (0,              "CSN(f)"),
            (n_freq,         "ILC"),
            (n_freq+1,       "CSN(f) – ILC"),
            (2*n_freq+1,     "CMB-only – ILC"),
        ]
        pad = 1.0/nrows * 0.2  # small vertical padding
        for start, title in blocks:
            y_edge  = 1 - start/nrows
            y_title = y_edge - pad
            fig.text(
                0.5, y_title,
                title,
                ha='center', va='bottom',
                fontsize=30, fontweight='bold'
            )

        # — Horizontal separators —
        for boundary in [n_freq-1, n_freq, 2*n_freq]:
            y = 1 - (boundary+1)/nrows
            line = Line2D([0.05, 0.95], [y, y],
                        transform=fig.transFigure,
                        linestyle='--', linewidth=1)
            fig.add_artist(line)

        # — Vertical frequency labels for blocks 1, 3 —
        # Block 1 (CMB Total)
        for i, freq in enumerate(frequencies):
            y = 1.0 - (i + 0.5)/nrows
            fig.text(
                0, y,
                f"{freq} GHz",
                va='center', ha='left',
                rotation='vertical', fontsize=30
            )
        # Block 3 (CMB–ILC)
        for i, freq in enumerate(frequencies):
            row = n_freq + 1 + i
            y   = 1.0 - (row + 0.5)/nrows
            fig.text(
                0, y,
                f"{freq} GHz",
                va='center', ha='left',
                rotation='vertical', fontsize=30
            )

        plt.show()
    
    def compute_and_save_mw_power_spec(self, map_path: str, component: str, lam: float = 2.0):
        """
        Compute and save the power spectrum from any MW-format map. 
        This is a generalized version that works with any component type.
        
        Parameters:
            map_path (str): File path to the MW map.
            component (str): Component name (e.g., 'ilc_synth', 'ilc_ml', etc.).
            lam (float): Lambda value for the processing.
        
        Returns:
            cl (np.ndarray): The computed power spectrum.
        """
        # Create spectrum template key by joining component name with 'spectrum'
        spectrum_template_key = f"{component}_spectrum"
        
        lmax = self.lmax
        mode = ilc_mode(deproject=self.deproject, pcilc_eps=self.pcilc_eps)

        # Check if the specific spectrum template exists, otherwise use a default path
        if spectrum_template_key in self.file_templates:
            if component == 'ilc_ml':
                chs = "_".join(str(n) for n in self.chs)
                spectrum_path = self.file_templates[spectrum_template_key].format(
                                        mode=mode,
                                        ml=self.ml,
                                        extract_comp=self.extract_comp,
                                        component=self.component,
                                        realisation=self.realisation, 
                                        frequencies="_".join(str(n) for n in self.frequencies),
                                        lmax=lmax,
                                        N_directions=self.N_directions,
                                        lam=lam,
                                        nsamp=self.nsamp,
                                        rn=self.rn,
                                        batch=self.batch_size,
                                        epochs=self.epochs,
                                        lr=self.lr,
                                        momentum=self.momentum,
                                        chs=chs,)
                                    # TO DO: add 'mask/unmask' for file naming

            else:
                spectrum_path = self.file_templates[spectrum_template_key].format(
                    realisation=self.realisation, 
                    lmax=self.lmax, 
                    lam=lam,
                )
        else:
            # Fallback: cache next to the map, named after the ILC mode and input product it was computed from
            map_dir = os.path.dirname(map_path)
            tag = f"{mode}_{component}_power_spectrum_from-{self.component}_r{self.realisation:04d}_lmax{lmax}_N{self.N_directions}_lam{lam}{BANK_TAG}_nsamp{self.nsamp}_{b_tol_tag(self.N_directions)}"
            if component == 'ilc_ml':
                chs = "_".join(str(n) for n in self.chs)
                tag += f"_rn{self.rn}_batch{self.batch_size}_epo{self.epochs}_lr{self.lr}_mom{self.momentum}_chs{chs}"
            spectrum_path = os.path.join(map_dir, tag + ".npy")
            
        # Check if spectrum already exists
        if os.path.exists(spectrum_path):
            cl = np.load(spectrum_path)
            print(f"Loaded existing {component} power spectrum from {spectrum_path}")
        else:
            print(f"Computing {component} power spectrum from {map_path}...")
            
            mw_map = np.load(map_path)
            #hp_map = SamplingConverters.mw_map_2_hp_map(mw_map, self.lmax) * 1E6
            
            # Compute power spectrum
            #cl = hp.sphtfunc.anafast(hp_map, lmax=self.lmax)

            L = self.lmax + 1
            arr = np.asarray(np.real(np.squeeze(mw_map)), dtype=np.float64, order="C")
            alm_mw = s2fft.forward(arr, L=L)
            print(alm_mw.shape)
            cl = np.empty(L, dtype=np.float64)
            for ell in range(L):
                a = alm_mw[ell, lmax-ell : lmax+ell+1]     # m in [-ell, ell]
                cl[ell] = (a.real*a.real + a.imag*a.imag).sum() / (2*ell + 1)

            # Save the computed spectrum
            np.save(spectrum_path, cl)
            print(f"Saved {component} power spectrum to {spectrum_path}")

        return cl

    def compute_power_spectrum_for_component(self, component: str, lam: float = 2.0):
        """
        Compute power spectrum for any component type.
        Determines whether to use MW or HEALPix processing.
        In MW case, spectrum is saved since computing it is computationally heavy.
        
        Parameters:
            component (str): Component name ('ilc_synth', 'ilc_ml', 'cmb', etc.)
            lam (float): Lambda value for MW components.
            
        Returns:
            cl (np.ndarray): The computed power spectrum.
        """
        mw_components = ['ilc_synth', 'ilc_ml']

        frequencies = self.frequencies
        
        if component in mw_components:
            # MW-format component - use the general MW power spectrum function
            map_path = self.file_templates[component].format(
                mode=ilc_mode(deproject=self.deproject, pcilc_eps=self.pcilc_eps),
                ml=self.ml,
                extract_comp=self.extract_comp,
                component=self.component,
                frequencies="_".join(str(x) for x in frequencies),
                realisation=self.realisation, 
                lmax=self.lmax, 
                N_directions=self.N_directions,
                lam=lam,
                nsamp=self.nsamp
            )
            return self.compute_and_save_mw_power_spec(map_path, component, lam)
        else:
            # HEALPix component - direct computation (no caching, it's fast)
            map_path = self.file_templates[component].format(
                realisation=self.realisation, 
                lmax=self.lmax,
                frequency=self.frequencies[0] if 'frequency' in self.file_templates[component] else None
            )
            
            print(f"Computing {component} power spectrum from {map_path}...")
            hp_map = hp.read_map(map_path, verbose=False) * 1E6
            cl = hp.sphtfunc.anafast(hp_map, lmax=self.lmax)
            #nside = hp.get_nside(hp_map)
            #cl /= hp.pixwin(nside, lmax=self.lmax)**2
                
            return cl


    def visualise_power_spectra(self, comps=['processed_cmb', 'cfn', 'ilc_synth'], all_freq = None, cross_correlation_indices=None):
        """
        Arrange one subplot per frequency (3 columns per row) in a single figure,
        plotting C_ell for every component (including frequency-independent ILC).
        Optionally includes cross-correlations between specified components.

        Parameters:
            comps (list): List of components to visualise. e.g. ['sync', 'cmb', 'noise'].
            cross_correlation_indices (list): List of pairs [i, j] where i and j are indices 
                                             into comps to compute cross-correlations between.
                                             E.g. [[0, 2]] for cross-correlation between comps[0] and comps[2].
        """
        frequencies = self.frequencies
        realisation = self.realisation
        lmax = self.lmax
        
        lam = self.lam_list[0]
        
        colours = plt.rcParams['axes.prop_cycle'].by_key()['color']
        all_plot_items = comps.copy()
        
        # Add cross-correlation labels to the plots
        if cross_correlation_indices:
            for i, j in cross_correlation_indices:
                cross_label = f"{comps[i]} × {comps[j]}"
                all_plot_items.append(cross_label)
        
        comp_color = {
            item: colours[i % len(colours)]
            for i, item in enumerate(all_plot_items)
        }
        if all_freq: 
            # layout: at most 3 columns
            n_freq = len(frequencies)
            ncols  = min(3, n_freq)
            nrows  = int(np.ceil(n_freq / 3))

            fig, axes = plt.subplots(
                nrows, ncols,
                figsize=(5 * ncols, 5 * nrows),
                squeeze=False
            )
            fig.suptitle(
                f"Power spectra",
                fontsize=20, fontweight='bold')
            axes_flat = axes.flatten()

            # loop on frequencies
            for i, freq in enumerate(frequencies):
                ax = axes_flat[i]
                #ax.set_xscale('log')
                ax.set_yscale('log')
                ax.set_xlabel(r'$\ell$', fontsize = 14)
                ax.set_ylabel(r'$D_{\ell}$ ($\mu K^2$)', fontsize = 14)
                ax.set_title(f"{freq} GHz", fontsize=14)
                ax.set_xlim(0,lmax)
                ax.set_ylim(10, 7000)
                #ax.set_ylim(1E4,1E5)

                # Store loaded maps for cross-correlation computation
                loaded_maps = {}

                # Plot auto-correlations for each component
                for comp in comps:
                    template = self.file_templates[comp]
                    color = comp_color[comp]
                    
                    # Define MW-format components
                    mw_components = ['ilc_synth', 'ilc_ml']
                    
                    # Handle MW-format components (ILC types)
                    if comp in mw_components:
                        # Loop over lambda values for MW components
                        for j, lam in enumerate(self.lam_list):
                            # Use the generalized convenience method
                            cl = self.compute_power_spectrum_for_component(comp, lam=lam)
                            ell = np.arange(len(cl))
                            D_ell = (ell*(ell+1)*cl)/(2*np.pi)
                            
                            # Use different line styles or colors for different lambda values
                            label = f"{comp} (λ={lam})" if len(self.lam_list) > 1 else comp
                            
                            ax.plot(
                                ell, D_ell,
                                label=label,
                                color=color,
                                linewidth=1.5
                            )
                            
                            # Store the map for potential cross-correlation
                            if cross_correlation_indices:
                                fp = template.format(
                                    realisation=realisation,
                                    lmax=lmax,
                                    lam=lam
                                )
                                ilc_mw = np.load(fp)
                                hp_ilc = SamplingConverters.mw_map_2_hp_map(ilc_mw, self.lmax)*1E6
                                # Only store the map for the first lambda value for cross-correlation
                                if j == 0:  # j is the index in the lambda loop
                                    loaded_maps[comp] = hp_ilc
                    else:
                        # Use the generalized convenience method for HEALPix components
                        cl = self.compute_power_spectrum_for_component(comp, lam=lam)
                        ell = np.arange(len(cl))
                        D_ell = (ell*(ell+1)*cl)/(2*np.pi)
                        
                        ax.plot(
                            ell, D_ell,
                            label=comp,
                            color=color,
                            linewidth=1.5
                        )
                        
                        # Store the map for potential cross-correlation
                        if cross_correlation_indices:
                            fp = template.format(
                                frequency=freq,
                                realisation=realisation,
                                lmax=lmax
                            )
                            hp_map, _ = hp.read_map(fp, h=True)
                            hp_map *= 1E6
                            loaded_maps[comp] = hp_map

                # Plot cross-correlations if requested
                if cross_correlation_indices:
                    for idx_i, idx_j in cross_correlation_indices:
                        comp_i = comps[idx_i]
                        comp_j = comps[idx_j]
                        cross_label = f"{comp_i} × {comp_j}"
                        color = comp_color[cross_label]
                        
                        # Cross-correlation between components (using first lambda for ILC)
                        map_i = loaded_maps[comp_i]
                        map_j = loaded_maps[comp_j]
                        
                        cl_cross = hp.sphtfunc.anafast(map_i, map2=map_j, lmax=lmax)
                        #cl_cross /= (hp.pixwin(hp.get_nside(map_i), lmax=lmax) * 
                        #        hp.pixwin(hp.get_nside(map_j), lmax=lmax))
                        
                        ell = np.arange(len(cl_cross))
                        D_ell = (ell*(ell+1)*cl_cross)/2*np.pi
                        
                        ax.plot(
                            ell, D_ell,
                            label=cross_label,
                            color=color,
                            linestyle='--',
                            linewidth=1.5
                        )

                ax.legend(title="Component", fontsize=10)
                ax.grid(True, which='both', linestyle=':', linewidth=0.5)

            # hide any unused subplots
            for ax in axes_flat[n_freq:]:
                ax.set_visible(False)

            plt.tight_layout()
            #plt.savefig('spec.png')
            plt.show()

        else:
            lmax = self.lmax
            mw_components = ['ilc_synth', 'ilc_ml']

            fig, ax = plt.subplots(figsize=(8, 6))
            ax.set_xlabel(r'$\ell$', fontsize=14)
            ax.set_ylabel(r'$D_{\ell}$ ($\mu K^2$)', fontsize=14)
            ax.set_xlim(0, lmax)
            #ax.set_yscale('log')  # optional
            ax.set_ylim(1e-1, 7000)  # optional, set if you need

            for comp in comps:
                color = comp_color[comp]

                if comp in mw_components:
                    # MW-format components: one curve per lambda
                    for lam in self.lam_list:
                        cl = self.compute_power_spectrum_for_component(comp, lam=lam)
                        ell = np.arange(len(cl))
                        D_ell = (ell * (ell + 1) * cl) / (2 * np.pi)

                        label = f"{comp} (λ={lam})" if len(self.lam_list) > 1 else comp
                        ax.plot(
                            ell, D_ell,
                            label=label,
                            color=color,
                            linewidth=1.5,
                        )

                else:
                    # HEALPix components: lam is ignored inside helper if not needed
                    cl = self.compute_power_spectrum_for_component(comp)
                    ell = np.arange(len(cl))
                    D_ell = (ell * (ell + 1) * cl) / (2 * np.pi)

                    ax.plot(
                        ell, D_ell,
                        label=comp,
                        color=color,
                        linewidth=1.5,
                    )

            ax.legend(title="Component", fontsize=14)
            ax.grid(True, which='both', linestyle=':', linewidth=0.5)
            fig.tight_layout()
            plt.show()


    def visualise_component_ratio_power_spectra(
        self,
        comp_a,
        comp_b: str,
        include_cross_correlation: bool = False,  # currently unused in this mode
        ratio: bool = True,
        all_freq: bool = False,                   # this implementation is for all_freq=False
        masked: bool = False,
    ):
        r"""
        Visualise the ratio or residual of power spectra between components and a reference
        component for a single frequency (all_freq=False).

        Parameters
        ----------
        comp_a : str or list/tuple of str
            Component(s) to compare against comp_b.
        comp_b : str
            Reference component to compare with. e.g. 'processed_cmb'
        include_cross_correlation : bool
            (Not used in this simplified mode.)
        ratio : bool
            If True, plot D_ell(comp_a) / D_ell(comp_b).
            If False, plot D_ell(comp_b) - D_ell(comp_a).
        all_freq : bool
            Currently only all_freq=False is supported here.
        masked : bool
            If False → full-sky spectra (original behaviour).
            If True  → multiply all maps by mask in HP space and work with
                       pseudo spectra \tilde{C}_\ell.

        Returns
        -------
        ell : np.ndarray
            Multipole array used in the plot.
        results : dict
            Dictionary mapping curve label -> 1D array of values plotted.
        """
        if all_freq:
            raise NotImplementedError("This version handles only all_freq=False.")

        extract_comp = self.extract_comp
        comp = self.component
        frequencies = self.frequencies
        realisation = self.realisation
        lmax = self.lmax
        ell = np.arange(lmax + 1)
        rn = self.rn
        nsamp = self.nsamp
        batch = self.batch_size
        epochs = self.epochs
        lr = self.lr
        momentum = self.momentum
        chs = "_".join(str(n) for n in self.chs)
        mode = ilc_mode(deproject=self.deproject, pcilc_eps=self.pcilc_eps)

        # Normalise comp_a into a list
        if isinstance(comp_a, str):
            comp_list = [comp_a]
        else:
            comp_list = list(comp_a)

        mw_components = ["ilc_synth", "ilc_ml"]

        # ---------- prepare mask in HEALPix if requested ----------
        mask_hp = None
        f_sky = None
        if masked:
            mask_hp = np.asarray(self.data_handler.mask_hp(), dtype=np.float64)  # HEALPix mask at this lmax's nside
            f_sky = float(np.mean(mask_hp))
            print(
                f"visualise_component_ratio_power_spectra: "
                f"using pseudo spectra with mask (f_sky={f_sky:.4f})."
            )
        else:
            print("visualise_component_ratio_power_spectra: unmasked full-sky spectra.")

        # representative frequency and lambda
        freq = frequencies[0]
        lam0 = self.lam_list[0]

        colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        fig, ax = plt.subplots(figsize=(8, 6))

        # container for plotted data
        results = {}

        # ---------- helpers to get Cl for a single component ----------
        def get_cl_component(component: str) -> np.ndarray:
            """Return C_ell (or pseudo-C_ell if masked=True) for given component."""
            # MW components
            if component in mw_components:
                if component == "ilc_ml":
                    map_path = self.file_templates[component].format(
                        mode=mode,
                        ml=self.ml,
                        extract_comp=extract_comp,
                        component=comp,
                        frequencies="_".join(str(x) for x in frequencies),
                        realisation=realisation,
                        lmax=lmax,
                        N_directions=self.N_directions,
                        lam=lam0,
                        nsamp=nsamp,
                        rn=rn,
                        batch=batch,
                        epochs=epochs,
                        lr=lr,
                        momentum=momentum,
                        chs=chs,
                    )
                elif component == "ilc_synth":
                    map_path = self.file_templates[component].format(
                        mode=mode,
                        extract_comp=extract_comp,
                        component=comp,
                        frequencies="_".join(str(x) for x in frequencies),
                        realisation=realisation,
                        lmax=lmax,
                        N_directions=self.N_directions,
                        lam=lam0,
                        nsamp=nsamp,
                    )
                else:
                    raise ValueError(f"Unknown MW component '{component}'")

                if masked:
                    # MW -> HP, apply mask, compute pseudo Cl
                    mw_map = np.load(map_path)
                    hp_map = SamplingConverters.mw_map_2_hp_map(mw_map, lmax) * 1e6
                    hp_map *= mask_hp
                    cl = hp.sphtfunc.anafast(hp_map, lmax=lmax)
                else:
                    # original cached full-sky spectrum
                    cl = self.compute_and_save_mw_power_spec(
                        map_path, component=component, lam=lam0
                    ) * 1e12  # K^2 -> muK^2, same unit as the masked branch and the HEALPix components
                return cl

            # HEALPix components
            if component == "processed_cmb":
                map_path = self.file_templates[component].format(
                    lmax=lmax,
                    realisation=realisation,
                )
            else:
                # extend for other HP components as needed
                map_path = self.file_templates[component].format(
                    lmax=lmax,
                    realisation=realisation,
                )

            hp_map = hp.read_map(map_path, verbose=False) * 1e6  # K -> muK
            if masked:
                hp_map *= mask_hp
            cl = hp.sphtfunc.anafast(hp_map, lmax=lmax)
            return cl

        # ---------- loop over comp_a and plot ratios / residuals ----------
        for i, comp_ai in enumerate(comp_list):
            color = colours[i % len(colours)]

            cl_a = get_cl_component(comp_ai)
            cl_b = get_cl_component(comp_b)

            D_ell_a = (ell * (ell + 1) * cl_a) / (2 * np.pi)
            D_ell_b = (ell * (ell + 1) * cl_b) / (2 * np.pi)

            if ratio:
                result = D_ell_a / D_ell_b
                label = f"{comp_ai}/{comp_b}"
            else:
                result = D_ell_b - D_ell_a
                label = f"{comp_b}-{comp_ai}"

            # store the values used for plotting
            results[label] = result.copy()

            ax.plot(
                ell,
                result,
                linewidth=2.0,
                label=label,
                linestyle="-",
                color=color,
            )

        ax.set_xlim(1, lmax)
        if ratio:
            ax.set_ylim(0.8, 1.2)
            ax.set_ylabel(r"Ratio of $D_{\ell}$", fontsize=14)
            ax.axhline(1, ls=":", color="red")
        else:
            ax.set_ylabel(r"$\Delta D_{\ell}$ ($\mu\mathrm{K}^2$)", fontsize=14)
            ax.axhline(0, ls=":", color="black", alpha=0.7)

        ax.set_xlabel(r"$\ell$", fontsize=14)
        if masked and f_sky is not None:
            ax.set_title(
                f"Processed CMB vs cILC-synth ratio (pseudo, f_sky={f_sky:.3f})", fontsize=17
            )
        else:
            ax.set_title(f"Processed CMB vs cILC-synth ratio", fontsize=15)

        ax.grid(True, which="both", linestyle=":", linewidth=0.5)
        ax.legend(fontsize=14)
        fig.tight_layout()
        file_name = self.file_templates["ilc_ml_spectrum"].format(
                        mode=mode,
                        ml=self.ml,
                        extract_comp=extract_comp,
                        component=comp,
                        frequencies="_".join(str(x) for x in frequencies),
                        realisation=realisation,
                        lmax=lmax,
                        N_directions=self.N_directions,
                        lam=lam0,
                        nsamp=nsamp,
                        rn=rn,
                        batch=batch,
                        epochs=epochs,
                        lr=lr,
                        momentum=momentum,
                        chs=chs,
                        )
        plt.savefig(f'{file_name[:-4]}.png', dpi=300)
        plt.close()

        # return data used for plotting
        return ell, results




    def visualise_cross_spectrum(
        self,
        comp_pairs,
        use_Dl: bool = True,
        logy: bool = False,
        loglog: bool = False,
        input_unit: str = "uK",
        masked: bool = False,
    ):
        r"""
        Visualise cross power spectra C_ell^{XY} (or D_ell^{XY}) for one or more
        component pairs.

        Parameters
        ----------
        comp_pairs : tuple(str, str) or list[tuple(str, str)]
            One or more (comp_x, comp_y) pairs to cross-correlate.
            Example:
                ('ilc_synth', 'processed_cmb')
                [('ilc_synth', 'processed_cmb'),
                 ('ilc_ml', 'processed_cmb')]
        use_Dl : bool
            If True, plot D_ell = ell(ell+1) C_ell / (2π).
        logy : bool
            If True, use log scale in y axis.
        loglog : bool
            If True, use log–log axes.
        input_unit : {"K", "uK", ...}
            Passed to PowerSpectrumCrossTT.cl_to_Dl.
        masked : bool
            If True, multiply all maps by the same HEALPix mask before anafast
            and work with pseudo-spectra \tilde C_\ell.
        """

        # ---------- mask + f_sky ----------
        mask_hp = None
        f_sky = None
        f_sky2 = None
        if masked:
            mask_hp = np.asarray(self.data_handler.mask_hp(), dtype=np.float64)  # HEALPix mask at this lmax's nside

            f_sky  = float(np.mean(mask_hp))       # <M>
            f_sky2 = float(np.mean(mask_hp**2))    # <M^2>

            print(
                f"visualise_cross_spectrum: using masked spectra "
                f"(f_sky={f_sky:.4f}, f_sky2={f_sky2:.4f})."
            )
        else:
            print("visualise_cross_spectrum: unmasked spectra.")

        # ---------- normalise comp_pairs ----------
        if isinstance(comp_pairs, tuple) and len(comp_pairs) == 2:
            pair_list = [comp_pairs]
        else:
            pair_list = list(comp_pairs)

        frequencies = self.frequencies
        realisation = self.realisation
        lmax = self.lmax
        rn = self.rn
        batch = self.batch_size
        epochs = self.epochs
        lr = self.lr
        momentum = self.momentum
        chs = "_".join(str(n) for n in self.chs)
        lam = self.lam_list[0]

        mw_components = ["ilc_synth", "ilc_ml"]
        colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]

        fig, ax = plt.subplots(figsize=(8, 6))

        # ---------- helpers: return HEALPix map in µK ----------
        def get_mw_hp_map(component: str):
            """Load MW-format map from disk and convert to HEALPix, in µK."""
            if component == "ilc_ml":
                map_path = self.file_templates[component].format(
                    ml=self.ml,
                    rn=rn,
                    batch=batch,
                    epochs=epochs,
                    lr=lr,
                    momentum=momentum,
                    chs=chs,
                    realisation=realisation,
                    lmax=lmax,
                    lam=lam,
                )
            elif component == "ilc_synth":
                map_path = self.file_templates[component].format(
                    extract_comp="cmb",
                    component="cfn",
                    frequencies="_".join(str(x) for x in frequencies),
                    realisation=realisation,
                    lmax=lmax,
                    lam=lam,
                )
            else:
                raise ValueError(f"Unknown MW component '{component}'")

            mw_map = np.load(map_path)
            hp_map = SamplingConverters.mw_map_2_hp_map(mw_map, lmax) * 1e6
            return hp_map

        def get_hp_map(component: str):
            """Load HEALPix map for a component, in µK."""
            template = self.file_templates[component]
            if "frequency" in template:
                map_path = template.format(
                    realisation=realisation,
                    lmax=lmax,
                    frequency=frequencies[0],
                )
            else:
                map_path = template.format(
                    realisation=realisation,
                    lmax=lmax,
                )
            hp_map = hp.read_map(map_path, verbose=False) * 1e6
            return hp_map

        # ---------- loop over pairs and plot cross spectra ----------
        for i, (comp_x, comp_y) in enumerate(pair_list):
            color = colours[i % len(colours)]

            # load maps
            if comp_x in mw_components:
                hp_map_x = get_mw_hp_map(comp_x)
            else:
                hp_map_x = get_hp_map(comp_x)

            if comp_y in mw_components:
                hp_map_y = get_mw_hp_map(comp_y)
            else:
                hp_map_y = get_hp_map(comp_y)

            # apply mask to both if requested
            if masked:
                hp_map_x = hp_map_x * mask_hp
                hp_map_y = hp_map_y * mask_hp

            # cross-spectrum C_ell^{XY} (pseudo Cl)
            Cl_xy = hp.sphtfunc.anafast(hp_map_x, map2=hp_map_y, lmax=lmax)
            ell = np.arange(Cl_xy.size)

            # approximate de-masking
            #if masked and f_sky2 is not None:
            #    Cl_xy = Cl_xy / f_sky2

            # D_ell or C_ell
            if use_Dl:
                yvals = PowerSpectrumCrossTT.cl_to_Dl(
                    ell, Cl_xy, input_unit=input_unit
                )
                if masked:
                    ylabel = (
                        r"$\ell(\ell+1)C_\ell^{XY}/2\pi\,[\mu\mathrm{K}^2]$"
                        if str(input_unit).lower() in ("k", "kelvin")
                        else r"$\ell(\ell+1)\hat{C_\ell}^{XY}/2\pi$"
                    )
                else: 
                    ylabel = (
                        r"$\ell(\ell+1)C_\ell^{XY}/2\pi\,[\mu\mathrm{K}^2]$"
                        if str(input_unit).lower() in ("k", "kelvin")
                        else r"$\ell(\ell+1)C_\ell^{XY}/2\pi$"
                    )
            else:
                yvals = Cl_xy
                ylabel = r"$C_\ell^{XY}\,[\mu\mathrm{K}^2]$"

            ax.plot(
                ell,
                yvals,
                linestyle="-",
                linewidth=1.0,
                color=color,
                label=f"{comp_x} × {comp_y}",
            )

        # ---------- formatting ----------
        if loglog:
            ax.set_xscale("log")
            ax.set_yscale("log")
        elif logy:
            ax.set_yscale("log")

        ax.set_xlabel(r"$\ell$", fontsize=15)
        ax.set_ylabel(ylabel, fontsize=15)
        if masked and f_sky is not None:
            ax.set_title(f"pseudo power spectrum (lam={lam} with mask f_sky={f_sky:.3f})", fontsize=16)
        else:
            ax.set_title(f"power spectrum (lam={lam})", fontsize=16)

        ax.grid(True, which="both", linestyle=":", linewidth=0.5)
        ax.legend(fontsize=12)
        fig.tight_layout()
        plt.show()


    def visualise_mse_scatter(self, n_realisations: int, split=(0.8, 0.2), masked=False):
        """
        Plot MSE(NN) vs MSE(ILC) for an arbitrary number of realisations,
        with a train/validation split.

        Parameters
        ----------
        n_realisations : int
            Total number of realisations to evaluate (0..n_realisations-1).
        split : float or tuple/list
            Train/validation split fraction.
            - If float, interpreted as train fraction (e.g. 0.8).
            - If tuple/list, uses split[0] as train fraction.
              Example: split=(0.8, 0.2).
        """

        # --- interpret split argument ---
        if isinstance(split, (list, tuple, np.ndarray)):
            train_frac = float(split[0])
        else:
            train_frac = float(split)

        train_frac = max(0.0, min(1.0, train_frac))  # clamp to [0,1]

        # --- build index arrays ---
        idx = np.arange(n_realisations)
        cut = int(train_frac * n_realisations)
        train_idx = idx[:cut]
        val_idx = idx[cut:]

        print(f"Using {len(train_idx)} train and {len(val_idx)} validation realisations.")

        # --- compute MSE(ILC) and MSE(NN) for all realisations ---
        mse_ilc = np.empty(n_realisations, dtype=float)
        mse_nn  = np.empty(n_realisations, dtype=float)

        for r in idx:
            mse_ilc[r] = self.inference.compute_mse("ilc", r, masked=masked) * 1E12
            mse_nn[r]  = self.inference.compute_mse("nn",  r, masked=masked) * 1E12 

        # --- prepare scatter plot ---
        fig, ax = plt.subplots(figsize=(7, 6))

        # train points
        if len(train_idx) > 0:
            ax.loglog(
                mse_ilc[train_idx],
                mse_nn[train_idx],
                'o',
                color='blue',
                alpha=0.6,
                label="train",
            )

        # validation points
        if len(val_idx) > 0:
            ax.loglog(
                mse_ilc[val_idx],
                mse_nn[val_idx],
                's',
                color='red',
                alpha=0.8,
                label="validation",
            )

        # y = x line
        #xmin = mse_ilc.min()
        #xmax = mse_ilc.max()
        #ymin = mse_nn.min()
        #ymax = mse_nn.max()
        #lo = min(xmin, ymin)
        #hi = max(xmax, ymax)
        lo = 5E1
        hi = 0.5E4

        xline = np.logspace(np.log10(lo), np.log10(hi), 100)
        ax.loglog(xline, xline, 'k--', linewidth=1.0, label=r"$y=x$")

        ax.set_xlabel(r"MSE(ILC) $[\mu K^2]$", fontsize=14)
        ax.set_ylabel(r"MSE(NN) $[\mu K^2]$", fontsize=14)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        try:
            title_lam = self.lam
        except AttributeError:
            title_lam = None

        if title_lam is not None:
            suffix = " (masked)" if masked else ""
            ax.set_title(f"MSE(NN) vs MSE(ILC){suffix} (lam={title_lam})", fontsize=14)
        else:
            ax.set_title("MSE(NN) vs MSE(ILC)", fontsize=14)

        ax.grid(True, which="both", linestyle=":", linewidth=0.5)
        ax.legend(fontsize=14)
        fig.tight_layout()
        plt.show()
        

# frequencies = ["030"]
# realisation = 0
# lmax = 511
# lam_list = [2.0]
# directory = "/Scratch/matthew/data/"
# map_comps = ["ilc_synth", "ilc_ml", "cmb"]

# visualiser = Visualise(
#     frequencies=frequencies,
#     realisation=realisation,
#     lmax=lmax,
#     lam_list=lam_list,
#     directory=directory
# )

# #visualiser.visualise_maps(map_comps)
# #visualiser.visualise_power_spectra(map_comps, cross_correlation_indices=[[0, 1]])  
# visualiser.visualise_component_ratio_power_spectra("cmb","ilc_synth", include_cross_correlation=True, ratio=False)
