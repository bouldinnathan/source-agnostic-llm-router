# Source-Agnostic LLM Router

One address for every model you have. Point Home Assistant, Claude Code, Codex, Open WebUI, or any Ollama or OpenAI client at the router. It finds your Ollama and LM Studio servers, enrolls cloud providers whose key you set, sends each request to the most capable model that can answer, fails over when a backend dies, and streams the answer back.

```text
Home Assistant / OpenAI clients / Claude Code / Codex / CLI / MCP
        |
        v
  llm-router gateway  (one address, one key)
        |
        +--> Ollama on this machine
        +--> LM Studio on another machine        (failover replica)
        +--> cloud provider, if its key is set   (failover)
```

Nothing is installed on your model servers. Ranking never sends a prompt anywhere; only the request you make does.

## Install

Linux with systemd, Python 3.10 or newer, and `curl`. Run as your normal user, not root:

```bash
(
  set -eu
  router_installer="$(mktemp)"
  trap 'rm -f -- "$router_installer"' EXIT
  curl -fsSL https://raw.githubusercontent.com/bouldinnathan/source-agnostic-llm-router/main/install.sh -o "$router_installer"
  sh "$router_installer" --service --auto-update
)
```

This installs the latest `main` into an isolated virtual environment, starts `llm-router.service` as a systemd user service that survives reboots and logouts, and checks for updates daily. Drop `--auto-update` for manual updates only. Rerun the same block to update.

A new service listens on `0.0.0.0:8088`, so other machines on your LAN or VPN can reach it. Add `--localhost` to keep it on this machine. The installer does not open firewall ports; use TLS or a trusted VPN outside your own network.

A random client API key is written to `~/.config/llm-router/router.env` as `LLM_ROUTER_GATEWAY_API_KEY`. Every client uses that one key, and so does the status page.

```bash
nano ~/.config/llm-router/router.env             # settings and the key
systemctl --user restart llm-router.service       # apply changes
journalctl --user -u llm-router.service -f        # follow the log
```

Then open **`http://ROUTER_IP:8088/status`** and click **First-time guide** at the top of the page. It shows the first request with your router's real address.

Without systemd, or for development:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
export LLM_ROUTER_GATEWAY_API_KEY="replace-with-a-long-random-value"
llm-router serve --host 0.0.0.0 --port 8088
```

## First request

The model name `auto` lets the router choose. Replace the address and key with yours.

```bash
curl -sS http://ROUTER_IP:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer YOUR_ROUTER_API_KEY' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Say hello in one sentence."}]}'
```

The same router speaks the Ollama API (`/api/chat`, `/api/tags`), the OpenAI Chat Completions and Responses APIs (`/v1/chat/completions`, `/v1/responses`), and the Anthropic Messages API (`/v1/messages`). `GET /v1/models` or `GET /api/tags` lists the names clients can use.

## Add backends

| Backend | What to do |
|---|---|
| Ollama or LM Studio on the router machine | Nothing. Every port the machine listens on is checked. |
| Ollama or LM Studio on another machine | Unlock `/status` and save its IP or hostname under **Saved backend addresses**, or set `LLM_ROUTER_DISCOVERY_URLS` in `router.env`. |
| vLLM, llama.cpp, LocalAI, Jan, other OpenAI-compatible servers | Same as above. Local instances on their usual ports are found automatically. |
| ComfyUI | Add a `comfyui` endpoint and an exported image workflow in `router.toml`. See [ComfyUI image generation and editing](docs/REFERENCE.md#comfyui-image-generation-and-editing). |
| OpenAI, Anthropic, Gemini, OpenRouter, Groq, Together, Mistral, xAI, DeepSeek | Put the provider's key in `router.env`, for example `OPENAI_API_KEY=…`, and restart. |
| Another llm-router | `LLM_ROUTER_PEERS="serverroom@192.168.37.37"`. Its whole fleet appears here under the same names. |

```ini
# router.env: name machines so their model names survive IP changes
LLM_ROUTER_DISCOVERY_URLS="ollama@golemframe=http://golemframe.home.arpa:11434,openai@pantheon=http://pantheon.home.arpa:1234/v1"
```

If local Ollama has no tool-capable model, the router can pull a Qwen 3.5 model that fits your hardware. Preview with `llm-router provision --dry-run`, or disable it with `LLM_ROUTER_AUTO_PROVISION=0`.

Discovery reads metadata only. Nothing above sends a prompt, loads a model, or scans a subnet unless you opt in with `LLM_ROUTER_SCAN_CIDRS`.

## Model names

| Name | Behavior |
|---|---|
| `auto` | Best quality among eligible models. `auto:latency`, `auto:cost`, `auto:balanced`, `auto:local`, and `auto:cloud` shift the preference. |
| `qwen3-14b-ha` | That model wherever it runs, ranked by latency and load, with failover between copies. |
| `qwen3-14b-golemframe` | Try that machine first, then other copies. |
| `qwen3-14b-golemframe-nofailover` | Only that machine; 503 if it cannot serve. |

Requests that carry tools go only to tool-capable models. Streaming clients receive tokens as they are produced and a heartbeat every 15 seconds while a model loads, so slow starts do not trip proxy timeouts. Follow-up turns of a conversation return to the replica whose prompt cache is warm.

## Connect clients

- **Home Assistant**: Settings → Devices & services → Add integration → **Ollama**. URL `http://ROUTER_IP:8088`, API key = the router key, model `auto`, or `auto:latency` for voice.
- **OpenAI-compatible apps** (Open WebUI, Hermes, OpenClaw, SDKs): base URL `http://ROUTER_IP:8088/v1`, API key = the router key.
- **Claude Code**: `ANTHROPIC_BASE_URL=http://ROUTER_IP:8088`, `ANTHROPIC_API_KEY` = the router key, `ANTHROPIC_MODEL` and `ANTHROPIC_SMALL_FAST_MODEL` = router model names.
- **Codex**: in `~/.codex/config.toml` add a provider with `base_url = "http://ROUTER_IP:8088/v1"` and `wire_api = "responses"`, select it with `model_provider`, and set `model` to a router name.

For **Open WebUI image generation**, add an OpenAI-compatible image connection with the same `/v1` base URL and router key. Set its model to `auto:image` or a configured image alias. The gateway accepts `POST /v1/images/generations` and `POST /v1/images/edits` for [ComfyUI workflows](docs/REFERENCE.md#comfyui-image-generation-and-editing).

## Status page

`http://ROUTER_IP:8088/status` shows gateway health, version, and anonymous counts without a key. Enter the router key to see backends, model copies, client names, per-model speed measured from real traffic, client traffic with the router's own diagnosis of each failed request, and routing settings you can change live: fastest-replica preference, replica races, session affinity, and streaming timeouts. The page also saves backend addresses, runs a metadata-only self-test, an explicit smallest-model inference test, and software updates. Nothing on the page runs a model unless you click the button that says so.

`http://ROUTER_IP:8088/status#api_key=YOUR_ROUTER_API_KEY` unlocks the page from a link; the key is removed from the address bar before any request.

## Updates

```bash
systemctl --user start llm-router-update.service          # check and install now
journalctl --user -u llm-router-update.service -n 50      # what happened
systemctl --user disable --now llm-router-update.timer    # stop the daily check
```

An update installs the new commit into a fresh environment, validates it, waits for in-flight answers to finish, then restarts. Settings, keys, saved addresses, and performance history are kept. The status page's **Check for updates** button does the same.

## CLI, Python, and MCP

```bash
llm-router route --strategy quality --require coding "Review this patch"   # rank only, nothing is sent
llm-router ask --strategy balanced "Compare these two designs"             # send with failover
llm-router discover; llm-router models; llm-router status
llm-router-mcp --stdio                                                      # MCP server
```

The MCP server exposes `route_llm_query`, `ask_best_llm`, `list_llm_models`, `llm_router_status`, and `provision_local_llm`. The Codex plugin under `plugins/llm-router` bundles it with a skill; `llm-router plugin-path` prints its location. Python callers start from `llm_router.bootstrap.bootstrap_router`; see [CLI routing](docs/REFERENCE.md#cli-routing).

## Configuration

The gateway also routes OpenAI Audio and Realtime, Gemini Live, DeepL, Google
Cloud Translation, and Wyoming. See [audio, live voice, and translation routing](docs/REFERENCE.md#audio-live-voice-and-translation-routing)
for API paths and backend settings.

`router.env` holds the service environment: address, port, key, discovery URLs, provider keys, and provisioning limits. [`config/router.env.example`](config/router.env.example) lists every setting. `router.toml` in the same directory adds explicit endpoints, model metadata, prices, priorities, and `replica_group` declarations; see [`config/router.example.toml`](config/router.example.toml) and [`config/router.ha.example.toml`](config/router.ha.example.toml). Discovery works without any config file.

## Full documentation

[docs/REFERENCE.md](docs/REFERENCE.md) covers everything else in detail: the status page, traffic and performance metrics, saved-address enrollment, the update mechanism, discovery rules, provisioning, replica races, session affinity, streaming timeouts, Home Assistant specifics, agent clients, peer routers, the configuration model, and operational notes.

## License

MIT. See [LICENSE](LICENSE).
