# Run it on RunPod (app + Prometheus + Grafana in one pod)

`Dockerfile.runpod` builds one image that runs three things side by side:

| Service | Default port | What it is |
| --- | --- | --- |
| Transcriber | 5000 | The app itself |
| Grafana | 3000 | Dashboard with jobs, speed, queue, GPU and web stats, ready on first start |
| Prometheus | 9090 | Collects the numbers Grafana shows |

It runs on the GPU when there is one, and includes speaker labels (pyannote).

![Grafana dashboard](screenshots/grafana-dashboard.png)

## 1. Build and push the image

From the repository folder, on a machine with Docker (replace `yourname` with your Docker Hub user):

```bash
docker build -f Dockerfile.runpod -t yourname/whisper-transcriber-runpod:latest .
docker push yourname/whisper-transcriber-runpod:latest
```

On an Apple Silicon Mac add `--platform linux/amd64` to the build, because RunPod GPUs are x86.
The image is about 5 GB. For a smaller one without speaker labels, add `--build-arg WITH_DIARIZATION=0`.

## 2. Create a RunPod template

In RunPod go to **Templates → New Template** and fill in:

- **Container Image:** `yourname/whisper-transcriber-runpod:latest`
- **Container Disk:** 20 GB
- **Volume Disk:** 50 GB or more, **Volume Mount Path:** `/workspace` (recordings, models and dashboards are kept here)
- **Expose HTTP Ports:** `5000,3000,9090` (these must match the port variables below)
- **Environment Variables:**

| Variable | Needed? | What to put |
| --- | --- | --- |
| `APP_PASSWORD` | Yes | Password for the transcriber's `admin` account |
| `GRAFANA_ADMIN_PASSWORD` | Yes | Password for Grafana's `admin` account |
| `PROMETHEUS_PASSWORD` | Recommended | Puts a login (`admin` + this) on the Prometheus page |
| `HF_TOKEN` | For speaker labels | Your Hugging Face token, after accepting the pyannote model's terms |
| `APP_PORT` | No (default 5000) | Port for the transcriber |
| `GRAFANA_PORT` | No (default 3000) | Port for Grafana |
| `PROMETHEUS_PORT` | No (default 9090) | Port for Prometheus |
| `SECRET_KEY` | No | Made once and saved on the volume if you leave it out |
| `PROMETHEUS_RETENTION` | No (default `15d`) | How long Prometheus keeps its numbers |

If you change a port variable, change the same number in **Expose HTTP Ports**.
The three ports must all be different.

## 3. Start a pod

Deploy a GPU pod from the template. When it is running, open **Connect** and click each port, or go to:

- Transcriber: `https://<pod id>-5000.proxy.runpod.net`, sign in as `admin` with `APP_PASSWORD`
- Grafana: `https://<pod id>-3000.proxy.runpod.net`, sign in as `admin` with `GRAFANA_ADMIN_PASSWORD`. The **Whisper Transcriber** dashboard opens as the home page.
- Prometheus: `https://<pod id>-9090.proxy.runpod.net`

The pod's **Logs** tab prints all three addresses at start-up.
The first transcription with each model downloads it once, into `/workspace`.

## Good to know

- These addresses are public. Always set the passwords, and set `PROMETHEUS_PASSWORD` too.
- If you leave `APP_PASSWORD` or `GRAFANA_ADMIN_PASSWORD` out, a one-time password is printed in the logs.
- Changing `GRAFANA_ADMIN_PASSWORD` and restarting the pod changes Grafana's password.
- The GPU panels say "No GPU found" on a CPU-only pod; everything else still works.
- If one of the three services crashes it is restarted automatically.
