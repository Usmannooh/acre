# ACRE Environment and Reproducibility Notes

This document records the software and hardware environment supplied with the ACRE project. It is intended for reproducibility documentation; installable Python packages are listed separately in `requirements.txt`.

## 1. Reported environment

- Python: 3.9.23 (64-bit, MSC v.1929)
- Operating system: Windows 10, build 19045
- Platform: AMD64
- Processor: Intel64 Family 6 Model 165 Stepping 3
- GPU -IU: RTX 3080 (10 GB)
-  GPU -MIMIC: RTX 4090 (24 GB)
- GPU capability: 8.6
- Reported GPU memory: approximately 10.74 GB
- CUDA runtime reported by the environment: 11.8
- cuDNN: 8500

## 2. Main deep-learning stack

- PyTorch: 2.1.2+cu118
- Torchvision: 0.16.2+cu118
- CUDA: 11.8

Install the matching PyTorch packages using the commands in `requirements.txt`. Confirm the installed CUDA build with:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

## 3. Other reported package versions

The uploaded environment record contained the following versions. Where duplicate or conflicting versions were listed, the selected versions are recorded in `requirements.txt`.

- NumPy: 1.26.4 (the original notes also listed 1.24.3)
- SciPy: 1.13.1
- scikit-learn: 1.6.1
- pandas: 2.2.3
- OpenCV: 4.11.0
- Pillow: 11.1.0
- matplotlib: 3.9.4
- seaborn: 0.13.2
- tensorboard: 2.19.0
- transformers: 4.55.2
- nltk: 3.9.1
- spaCy: 3.7.5
- timm: 0.9.12
- pycocoevalcap: 1.2
- pycocotools: 2.0.10
- sentence-transformers: 5.1.0

The original notes also mentioned TensorFlow 2.19.0, `recordtype` (spelled `recordtyp` in the notes), and `utils==1.0.2`. These should only be installed if the ACRE source code actually imports or uses them.

## 4. LLM and LoRA

- Hugging Face model: `Qwen/Qwen2.5-1.5B`
- Transformers and PEFT are listed in `requirements.txt`.
- The model weights are downloaded separately by Hugging Face Transformers when the model is loaded.
- `bitsandbytes` was mentioned in the original notes, but is not enabled by default. Its supported Python, PyTorch, CUDA and Windows combinations must be checked before adding it to this Python 3.9 / PyTorch 2.1.2 environment.

## 5. METEOR Java requirement

METEOR requires Java. Install a Java runtime suitable for your operating system and verify it with:

```bash
java -version
```

The original Linux-specific command was:

```bash
sudo apt install -y openjdk-11-jre-headless
```

That command is for Debian/Ubuntu Linux; it is not a Windows installation command.

## 6. Reproducibility disclaimer

Although random seeds are fixed, deterministic CUDA settings are enforced, and DataLoader randomness is controlled, minor result variations may still occur due to:

1. Hardware differences (GPU architecture and CPU instruction sets).
2. Non-deterministic GPU operations, including attention and memory-related CUDA kernels.
3. Floating-point accumulation and operation ordering differences.
4. Seed-controlled stochastic data augmentation, such as random cropping and flipping, which may still exhibit hardware-dependent behavior.
5. PyTorch and torchvision version differences, including patch-level updates.

For the closest alignment with reported metrics, reproduce the experiments using the same hardware and software environment where possible.

## 7. Additional project assets

The Python dependencies alone are not sufficient to reproduce the experiments. Prepare the datasets, pretrained visual checkpoints, ACRE configuration files (including `configs/anatomy_regions.json`), and any required vocabulary/embedding assets as described in the repository README.
