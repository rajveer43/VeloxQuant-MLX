# VeloxQuant Control Panel

Run a local, OpenAI-compatible inference server powered by VeloxQuant KV-cache compression, without manually configuring the cache pipeline.

## Quick Start

Start the control panel:

```bash
veloxquant panel
```

Your browser will open at:

`http://127.0.0.1:7860`

### Configure your server

1. **Model:** Enter an MLX model ID or local model path.

   Example: `mlx-community/Llama-3.2-1B-Instruct-4bit`

2. **KV Compression:** Select a compression method and bit width. The default is `turboquant_rvq` with 2-bit compression.

3. **Start Server:** Click Start Server and wait until the status changes to Running.

4. **Connect:** Copy the Base URL and use it with any OpenAI-compatible client.

From a source checkout, you can also run:

```bash
python3 -m veloxquant_mlx panel
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--port` | `7860` | Port for the control panel |
| `--no-browser` | Disabled | Prevents automatic browser launch |

The control panel always binds to `127.0.0.1` for security. The inference server has a separate host configuration.

---

## Using the Inference Server

Once the server is running, the control panel displays the available API endpoints.

### Python

Use the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="not-needed"
)

response = client.chat.completions.create(
    model="default_model",
    messages=[
        {"role": "user", "content": "Say hi"}
    ],
    max_tokens=50
)

print(response.choices[0].message.content)
```

### cURL

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default_model",
    "messages": [
      {"role": "user", "content": "Say hi"}
    ],
    "max_tokens": 50
  }'
```

The server uses `default_model` as its model identifier. It is tied to the model selected when the server starts.

---

## CLI Commands

The control panel is also available through standalone CLI commands.

### List compression methods

```bash
veloxquant methods
```

Show only methods supported by the inference server:

```bash
veloxquant methods --servable-only
```

Export the method catalog as JSON:

```bash
veloxquant methods --json
```

### Start the inference server

```bash
veloxquant serve \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --method turboquant_rvq \
  --bits 2 \
  --host 127.0.0.1 \
  --port 8000
```

### Configure method-specific parameters

Compression methods can expose additional configuration parameters.

For example:

```bash
veloxquant serve \
  --model <model-id> \
  --method kivi \
  --bits 2 \
  --set kivi_group_size=64
```

Parameters are validated before the server starts.

---

## Understanding Compression Metrics

**Important:** Current compression metrics measure compression accounting and fidelity, not actual runtime memory savings.

Caches currently store dequantized FP16 tensors. Therefore, reported compression ratios do not represent equivalent reductions in runtime memory consumption.

The control panel distinguishes between two types of measurements:

| Label | Description |
|---|---|
| Measured | Values collected directly from the running inference process. |
| Estimate | Compression and cache byte counters used for accounting. |

These measurements are not directly comparable.

### Telemetry Coverage

Different compression methods expose different levels of cache statistics.

| Coverage | Methods | Description |
|---|---:|---|
| Keys and values | 13 | Full cache accounting |
| Keys only | 5 | Key-cache accounting only |
| Not reported | 17 | No byte-level compression statistics |

Eviction methods remove tokens rather than compressing cache bytes, so byte-level compression ratios are not applicable to them.

### Method Support

Compression methods are classified according to their compatibility with the MLX inference server.

| Support tier | Methods | Description |
|---|---:|---|
| Accounting-only | 35 | Supported, but reported compression does not represent actual memory savings |
| Unsupported | 5 | Not compatible with the current inference server |

Unsupported methods are displayed with their compatibility status and are disabled for server execution.

The default serving method is `turboquant_rvq`.

---

## Control Panel Architecture

The control panel separates server management from model inference.

![VeloxQuant control panel architecture: the browser talks over HTTP to the Control Panel, which manages processes through the VeloxQuant CLI, which launches the MLX inference server, which uses the VeloxQuant KV cache.](assets/control-panel-architecture.png)

The control panel manages the inference process rather than running model inference itself.

### Main Components

| Component | Responsibility |
|---|---|
| `ui/server.py` | Static files and control API |
| `ui/supervisor.py` | Inference process management |
| `ui/config.py` | Persistent panel configuration |
| `ui/static/` | HTML, CSS and JavaScript interface |
| `cache/registry.py` | Compression method catalog and compatibility |
| `cli/serve.py` | Inference server launcher |

### Control API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/status` | Server status and readiness |
| GET | `/api/methods` | Available compression methods |
| GET | `/api/models` | Models in the local Hugging Face cache |
| GET | `/api/memory` | Inference process memory usage |
| GET | `/api/logs?since=N` | Server logs |
| GET / POST | `/api/config` | Read and update configuration |
| POST | `/api/start` | Start the inference server |
| POST | `/api/stop` | Stop the inference server |

### Interface Sections

The control panel includes three main sections:

- **Server:** Configure and manage the inference server.
- **Methods:** Browse compression methods, compatibility, and configuration parameters.
- **About:** Project and version information.

### Server Lifecycle

The server follows these states:

![Server lifecycle: Stopped, then Starting, then Running, then back to Stopped.](assets/control-panel-server-lifecycle.png)

If the inference process exits unexpectedly, the panel reports an error and retains the available logs.

The Running state is displayed only after the inference server confirms that the model is loaded and ready.

---

## Troubleshooting

| Problem | Possible Solution |
|---|---|
| Port is already in use | Change the port or stop the existing process. |
| Compression method cannot be served | Select a supported compression method. |
| Model not found | Verify the Hugging Face model ID or provide a local model path. |
| Out of memory | Try a smaller or more heavily quantized model. |
| Server changes to Error | Check the logs for the underlying process error. |

Startup errors are displayed with actionable messages in the control panel. Additional process output is available in the log section.

---

## Current Limitations

The following capabilities are not currently available:

- Live KV-cache telemetry and compression charts.
- Model download manager.
- Authentication.
- Additional interface themes.
- Native macOS application.
