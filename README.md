# I-Guard

**Edge video analysis for NVIDIA Jetson** · [Quick start](#quick-start) · [Hardware guides](#hardware-guides) · [Tests](tests/) · [License](LICENSE)

I-Guard processes video on the device to flag possible weapons and violent incidents for human review. It separates frame-by-frame detection from slower checks that need several frames of context.

## How a frame moves through I-Guard

```mermaid
flowchart LR
    A[Camera stream] --> B[Frame detection]
    B --> C[Candidate event]
    C --> D[Async verification]
    D --> E[Review]
    B --> F[Next frame]
```

The detector keeps processing frames while a separate worker examines candidate events. This lets you tune the cost of verification independently of the camera frame rate.

> **Before deployment**  
> Evaluate missed events, false alarms, and end-to-end latency on representative footage from your target device. Treat detections as prompts for review. A model prediction alone cannot establish intent.

## Quick start

Start with the [Jetson setup guide](docs/jetson-setup.md) for system dependencies. For GPU inference, check the [DeepStream integration guide](docs/deepstream-integration.md) before installing Python packages.

```bash
git clone https://github.com/Srimukh99/I-Guard.git
cd I-Guard
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Review [config.yaml](config.yaml) and set the video source and model paths for your device. Use a local copy for camera credentials and keep it out of version control. Confirm the required model files are available before starting the pipeline.

```bash
python app.py --config config.yaml
```

## Hardware guides

| Goal | Guide |
| --- | --- |
| Prepare a Jetson device | [JetPack and system dependencies](docs/jetson-setup.md) |
| Connect the video pipeline | [DeepStream integration](docs/deepstream-integration.md) |
| Understand the second stage | [Asynchronous verification](docs/async-stage2.md) |
| Tune throughput and latency | [Jetson optimization](docs/jetson-optimization.md) |
| Explore the TPU configuration | [TPU and Gemma setup](docs/tpu-gemma-setup.md) |

## Development

Start with the [application entry point](app.py), [pipeline](pipeline/), and [detection modules](detection/). The [test suite](tests/) and [test runner](run_tests.py) document the checks available for development.

For earlier configuration examples, performance tables, and deployment notes, see the [archived technical reference](https://github.com/Srimukh99/I-Guard/blob/9578564bdc784f206299728e79c67e428cce5a60/README.md). Performance varies with hardware, model, and stream count.
