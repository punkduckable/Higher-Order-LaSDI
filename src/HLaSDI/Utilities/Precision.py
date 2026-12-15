"""Configure process-wide TensorFloat-32 (TF32) permissions without dtype changes."""

import  logging;
import  os;

import  torch;

from    HLaSDI.Schemas   import  PrecisionConfig;


LOGGER : logging.Logger = logging.getLogger(__name__);


def configure_tf32(config : PrecisionConfig) -> None:
    """Configures NVIDIA TF32 settings. You should call this _before_ model execution.
    
    These flags affect eligible float32 matrix products and cuDNN convolutions in the entire 
    process. TF32 uses reduced multiplication precision with float32 accumulation.

    ROCm uses PyTorch's ``cuda`` device interface, but these NVIDIA controls are not applied to 
    ROCm, CPU-only, or MPS builds. Unsupported builds retain their backend flags and log a warning 
    if either requested permission is true.

    -----------------------------------------------------------------------------------------------
    Arguments
    -----------------------------------------------------------------------------------------------

    config : PrecisionConfig
        A validated `PrecisionConfig` object. See Schemas for details. 
    """

    # ---------------------------------------------------------------------------------------------
    # Skip unless we are on an Nvidia system.

    # To distinguish ROCm from NVIDIA, check the build, not the device namespace.
    if torch.version.hip is not None or torch.version.cuda is None:
        backend : str = "ROCm" if torch.version.hip is not None else "CPU/MPS";
        LOGGER.info(
            "TF32 controls (%s): not applicable; requested cuda_matmul_allow_tf32=%s, "
            "cudnn_allow_tf32=%s; backend flags are unchanged.",
            backend, config.cuda_matmul_allow_tf32, config.cudnn_allow_tf32);
        
        # If the settings aimed to tweak tf32 settings, issue a warning.
        if config.cuda_matmul_allow_tf32 or config.cudnn_allow_tf32:
            LOGGER.warning("Requested TF32 permissions are not applicable to the %s backend.", backend);
        return;


    # ---------------------------------------------------------------------------------------------
    # Detect and report overrides
    
    # Driver and library overrides can take precedence over the explicit torch settings.
    overrides : dict[str, str] = {
        name: os.environ[name]
        for name in ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")
        if name in os.environ};
    if overrides:
        LOGGER.warning(
            "TF32 environment overrides are set: %s. They can override the requested precision settings.",
            overrides);


    # ---------------------------------------------------------------------------------------------
    # Set settings
    
    torch.backends.cuda.matmul.allow_tf32   = config.cuda_matmul_allow_tf32;
    torch.backends.cudnn.allow_tf32         = config.cudnn_allow_tf32;

    # Report
    LOGGER.info(
        "TF32 controls (NVIDIA): cuda_matmul_allow_tf32 = %s, cudnn_allow_tf32 = %s; "
        "float32_matmul_precision = %s.",
        torch.backends.cuda.matmul.allow_tf32, 
        torch.backends.cudnn.allow_tf32,
        torch.get_float32_matmul_precision());
