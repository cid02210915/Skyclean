from .polarisation_maps import ProcessPolarisationMaps

class PolarisationPipeline:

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
        overwrite: bool = False,
        directory: str = "/Scratch/agnes/data",
        nsamp: float = 1200,
        hfi_is_power: bool | None = None,
        experiment: str = "Planck",
        target_fwhm: float | None = None,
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
        self.overwrite = overwrite
        self.directory = directory
        self.nsamp = nsamp
        self.spin = 2
        self.experiment = experiment
        self.target_fwhm = (
            target_fwhm if target_fwhm is not None
            else (70.5 if experiment.lower() == "litebird" else 5.0)
        )
        self.hfi_is_power = hfi_is_power

        self.processor = ProcessPolarisationMaps(self)

    def step_download(self):
        self.processor.step_download()

    def step_process(self):
        self.processor.step_process()

    def step_wavelets(self):
        self.processor.step_wavelets()

    def step_ilc(self):
        self.processor.step_ilc()

    def step_synthesis(self):
        self.processor.step_synthesis()

    def step_power_spec(self):
        self.processor.step_power_spec()

    def run(self, steps):

        pipeline_steps = {
            "download": self.step_download,
            "process": self.step_process,
            "wavelets": self.step_wavelets,
            "ilc": self.step_ilc,
            "synthesis": self.step_synthesis,
            "power_spec": self.step_power_spec,
        }

        if "all" in steps:
            steps = list(pipeline_steps)

        for name, step in pipeline_steps.items():
            if name in steps:
                step()