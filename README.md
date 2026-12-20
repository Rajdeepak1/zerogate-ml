# ZeroGate-ML ⚡ Serverless ML Inference Gateway

A Knative-inspired, lightweight scale-to-zero API gateway and dynamic micro-batcher for machine learning workloads. Built for single-node deployments to reclaim idle CPU/RAM and pack bursty ML workloads efficiently—without the operational overhead of Kubernetes.

## The Problem & Solution
Always-on ML inference containers sit idle between traffic bursts, wasting compute and preventing resource sharing across models. On the other hand, standard serverless setups suffer from payload limits and multi-second cold starts when reloading PyTorch weights from disk.

**ZeroGate-ML** sits in front of containerized ML workers and manages their lifecycle dynamically using the **Docker Engine API** and **Linux cgroups**.

```
Client ──▶ FastAPI Gateway (Async Parking + 50ms Micro-Batcher)
                 │
                 ├──▶ Docker Engine API / Linux cgroups (RUNNING ↔ PAUSED ↔ STOPPED)
                 ├──▶ PyTorch Worker Container (zg-ml-worker :8001)
                 └──▶ /metrics ──▶ Prometheus (:9090) ──▶ Grafana (:3000).
```

### Key Features
Async Connection Parking: When a request arrives for a paused or stopped worker, ZeroGate holds the HTTP connection open asynchronously until the container is ready—eliminating 502 Bad Gateway errors.

Dynamic Micro-Batching: Buffers concurrent /v1/predict requests within a 50 ms window (up to batch size 8) into a single vectorized PyTorch forward pass.

Two-Tier Idle Lifecycle: Automatically transitions idle workers through RUNNING → PAUSED (0% CPU via Linux cgroups freezer, weights kept warm in RAM) → STOPPED (0% CPU, 0 MB RAM) to maximize single-node resource reclamation and multi-model density.

Prometheus & Grafana Observability: Exports custom metrics (zerogate_worker_state, zerogate_wakeup_duration_seconds, zerogate_batch_size, zerogate_requests_total, and zerogate_idle_compute_seconds_saved_total) for real-time telemetry.

##  Benchmarks & Performance
| Lifecycle State | Wake-Up Latency | Compute Resource Usage |
| :--- | :--- | :--- |
| **Hot (Running)** | `0.0 ms` | 100% RAM, Active CPU |
| **Warm Freeze (Paused under stress)** | **`33.29 ms`** | 100% RAM, **0.0% CPU** |
| **Cold Boot (Stopped)** | `~3,200 ms` | **0 MB RAM, 0% CPU** |

##  Quickstart (Local Development)

**1. Clone and Setup**
`git clone https://github.com/Rajdeepak1/zerogate-ml.git`
`cd zerogate-ml`
`pip install -r requirements.txt`

**2. Build the ML Worker Container**
`docker build -t zerogate-worker:v1 ./worker`
`docker create --name zg-ml-worker -p 8001:8001 zerogate-worker:v1`

**3. Run the ZeroGate Control Plane**
`uvicorn gateway.main:app --host 0.0.0.0 --port 8000`

**4. Run the Locust Load Test**
`locust -f benchmarks/locustfile.py --host http://localhost:8000`
