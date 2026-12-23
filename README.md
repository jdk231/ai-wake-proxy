# AI Wake Proxy

Scale-to-zero HTTP & WebSocket reverse proxy for GPU Docker containers on Unraid. Keeps idle GPU apps (like **Chatterbox TTS** and **ComfyUI**) completely stopped at **0% VRAM**, wakes them automatically on demand, and stops them again once idle so **Ollama / Qwen 4** always gets the full GPU.

## Features

- **True 0% idle VRAM:** Actually stops the target Docker containers via `/var/run/docker.sock` (eliminating even PyTorch's ~300–600 MB baseline CUDA context).
- **Same URLs & ports:** Listens on `:8004` (Chatterbox) and `:8188` (ComfyUI) over both LAN and Tailscale.
- **Browser splash screen + API blocking mode:**
  - Opening ComfyUI or Chatterbox in a browser displays an auto-refreshing *"Waking up…"* screen until the model is ready.
  - API calls (like `article-to-audio` calling `POST /tts` or ComfyUI `POST /prompt`) block transparently until the container & model finish loading, then forward the request untouched.
- **Sleeping metadata cache for `article-to-audio`:** Caches `/get_reference_files` and `/get_predefined_voices` on disk so opening `article-to-audio` shows your Chatterbox voices immediately **without waking the GPU**.
- **ComfyUI queue & WebSocket awareness:**
  - Polls `/queue` every 15s and never stops ComfyUI while jobs are running or queued.
  - Ignores background `/ws` reconnects and passive polls when sleeping so forgotten browser tabs never block sleep or re-wake ComfyUI.
- **Control Dashboard (`:3083`):** Live status, idle countdowns, manual **Wake** / **Sleep Now**, **Pause Auto-Sleep**, and recent event log.

## Unraid Deployment (Compose Manager)

### 1. Free ports `8004` and `8188` on the GPU containers

- **`chatterbox` stack** (Compose Manager → `chatterbox` → Edit Stack):
  - Comment out or remove the `ports:` mapping (`- "8004:8004"`).
  - Change `restart: unless-stopped` to `restart: "no"` so it stays stopped after reboots.
  - Save and run **Compose Up** once (then stop `chatterbox-tts` or let `ai-wake-proxy` stop it after 10 min).
- **`ComfyUI-Nvidia-Docker`** (Unraid Docker tab → Edit):
  - Remove the host port mapping for `8188` (click **Remove** on the port `8188` row; keep it on the `slproxy` network).
  - Toggle **Autostart: OFF**.
  - Click **Apply**, then **Stop** `ComfyUI-Nvidia-Docker`.

### 2. Deploy `ai-wake-proxy`

In Unraid **Compose Manager**, create a new stack named `ai-wake-proxy` using [`docker-compose.yml`](docker-compose.yml) and click **Compose Up**.

On first boot it automatically creates `/mnt/user/appdata/ai-wake-proxy/config/config.yaml` with `chatterbox` (10 min idle timeout) and `comfyui` (15 min idle timeout).

### 3. Open the Dashboard

Visit `http://<UNRAID_IP>:3083` (or via Tailscale `http://<TAILSCALE_IP>:3083`) to view status, wake/sleep manually, or trigger a one-time wake of `chatterbox-tts` so its voice list gets cached on disk.

## Security Note

`ai-wake-proxy` mounts `/var/run/docker.sock` with `network_mode: host` and has no built-in authentication on the dashboard (`:3083`) or proxied ports (`:8004`, `:8188`). It is intended strictly for trusted local LAN and private Tailscale networks — **do not expose these ports to the public internet.**
