"""
Prometheus metrics for transcription jobs and the GPU.

These sit alongside the HTTP metrics from prometheus-flask-exporter and are
served at /metrics. Everything here is a no-op when prometheus_client is not
installed, and the GPU gauges only appear when an NVIDIA driver is present.
"""

try:
    from prometheus_client import REGISTRY, Counter, Gauge, Histogram
    from prometheus_client.core import GaugeMetricFamily
except ImportError:  # metrics are optional
    REGISTRY = None

_DURATION_BUCKETS = (5, 15, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200)

if REGISTRY is not None:
    JOBS = Counter("transcriber_jobs_total",
                   "Transcription jobs finished, by outcome and model",
                   ["status", "model"])
    JOB_SECONDS = Histogram("transcriber_job_duration_seconds",
                            "Wall-clock time to process one job", ["model"],
                            buckets=_DURATION_BUCKETS)
    AUDIO_SECONDS = Counter("transcriber_audio_seconds_total",
                            "Seconds of audio transcribed", ["model"])
    RUNNING = Gauge("transcriber_jobs_running", "Jobs being processed right now")
    QUEUED = Gauge("transcriber_jobs_queued", "Jobs waiting in the queue")


def init_models(models):
    """Start every model's counters at zero, so Grafana's increase() counts the first job."""
    if REGISTRY is None:
        return
    for model in models:
        for status in ("done", "failed"):
            JOBS.labels(status=status, model=model)
        JOB_SECONDS.labels(model=model)
        AUDIO_SECONDS.labels(model=model)


def job_started():
    if REGISTRY is not None:
        RUNNING.inc()


def job_finished(status, model, seconds, audio_seconds=0.0):
    if REGISTRY is None:
        return
    RUNNING.dec()
    JOBS.labels(status=status, model=model).inc()
    JOB_SECONDS.labels(model=model).observe(seconds)
    if audio_seconds:
        AUDIO_SECONDS.labels(model=model).inc(audio_seconds)


def track_queue(size_fn):
    if REGISTRY is not None:
        QUEUED.set_function(size_fn)


class _GpuCollector:
    """Reads utilisation, memory and temperature for each GPU through NVML."""

    def __init__(self, nvml):
        self.nvml = nvml

    def collect(self):
        nv = self.nvml
        util = GaugeMetricFamily("transcriber_gpu_utilization_percent",
                                 "GPU busy percentage", labels=["gpu", "name"])
        used = GaugeMetricFamily("transcriber_gpu_memory_used_bytes",
                                 "GPU memory in use", labels=["gpu", "name"])
        total = GaugeMetricFamily("transcriber_gpu_memory_total_bytes",
                                  "GPU memory installed", labels=["gpu", "name"])
        temp = GaugeMetricFamily("transcriber_gpu_temperature_celsius",
                                 "GPU temperature", labels=["gpu", "name"])
        try:
            for i in range(nv.nvmlDeviceGetCount()):
                h = nv.nvmlDeviceGetHandleByIndex(i)
                name = nv.nvmlDeviceGetName(h)
                if isinstance(name, bytes):
                    name = name.decode()
                labels = [str(i), name]
                mem = nv.nvmlDeviceGetMemoryInfo(h)
                util.add_metric(labels, nv.nvmlDeviceGetUtilizationRates(h).gpu)
                used.add_metric(labels, mem.used)
                total.add_metric(labels, mem.total)
                temp.add_metric(labels, nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
        except Exception:  # a driver hiccup must not break /metrics
            return
        yield from (util, used, total, temp)


def register_gpu_metrics():
    """Add GPU gauges if NVML (pip package nvidia-ml-py) and a driver are available."""
    if REGISTRY is None:
        return False
    try:
        import pynvml
        pynvml.nvmlInit()
    except Exception:
        return False
    REGISTRY.register(_GpuCollector(pynvml))
    return True
