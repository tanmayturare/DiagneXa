import torch
import torch.nn as nn
from pathlib import Path
import logging
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

logger = logging.getLogger(__name__)

class ONNXExporter:
    @staticmethod
    def export_model(model: nn.Module, output_path: str, dummy_input: torch.Tensor, quantize: bool = False):
        """Exports a PyTorch specialist model to ONNX format with optional dynamic quantization."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        model.eval()

        try:
            torch.onnx.export(
                model,
                dummy_input,
                output_path,
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
            )
            logger.info(f"Successfully exported model to ONNX: {output_path}")

            if quantize:
                quantized_path = output_path.replace(".onnx", "_quantized.onnx")
                quantize_dynamic(output_path, quantized_path, weight_type=QuantType.QUInt8)
                logger.info(f"Quantized model saved to: {quantized_path}")
                return quantized_path

            return output_path
        except Exception as e:
            logger.error(f"Failed to export model to ONNX: {e}")
            raise e

def validate_onnx_model(model_path: str) -> bool:
    """Validates an ONNX model file."""
    try:
        model = onnx.load(model_path)
        onnx.checker.check_model(model)
        return True
    except Exception as e:
        logger.error(f"ONNX model validation failed: {e}")
        return False
