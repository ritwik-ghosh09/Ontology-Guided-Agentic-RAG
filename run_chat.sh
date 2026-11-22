#!/usr/bin/env bash
# Start the chat UI of the ontology-guided agentic RAG pipeline in Docker.
#
#   ./run_chat.sh            build if needed, build the Layer-2 index if missing,
#                            start, wait until ready, open the UI
#   ./run_chat.sh stop       stop the containers
#   ./run_chat.sh restart    stop, then start
#   ./run_chat.sh status     containers + pipeline state
#   ./run_chat.sh logs [svc] follow a log: chat (default), l2-index, qdrant-l2
#
# Environment: CHAT_PORT (default 8070, the next free port if taken),
# NO_BROWSER=1 (do not open a browser), L2_STORAGE_DIR (Layer-2 Qdrant storage,
# default ./qdrant_l2_storage), L2_PORT (host port of the Layer-2 Qdrant,
# default 6343), L2_INDEX_WORKERS (concurrent embedding requests of the index
# build, default 8).
#
# Everything the server needs (OS libraries, Python, packages, local models,
# the corpus) is inside the image; the host needs only Docker with the compose
# plugin. The first start builds the Layer-2 index (hours); later starts skip it.
set -euo pipefail

cd "$(dirname "$0")"
IMAGE="ontology-guided-rag-chat:latest"
PROJECT="ontology-guided-rag"
# Neo4j is optional: without it the graph comes from the bundled Aura export
REQUIRED_KEYS=(OPENAI_API_KEY QDRANT_URL QDRANT_API_KEY)
WAIT_S=${WAIT_S:-1200}

say()  { printf '\033[1m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# --------------------------------------------------------------------------- #
# Docker
# --------------------------------------------------------------------------- #
DOCKER=(docker)

install_docker() {
  if [[ "$(uname -s)" != Linux ]]; then
    die "Docker is not installed. Install Docker Desktop (https://docs.docker.com/get-docker/) and run this script again."
  fi
  printf 'Docker is not installed. Install it now with the official script (get.docker.com, needs sudo)? [y/N] '
  read -r answer
  [[ "$answer" =~ ^[Yy]$ ]] || die "Docker is required: https://docs.docker.com/engine/install/"
  curl -fsSL https://get.docker.com | sudo sh
}

ensure_docker() {
  command -v docker > /dev/null 2>&1 || install_docker
  if ! docker info > /dev/null 2>&1; then
    if sudo -n true 2> /dev/null || [[ -t 0 ]]; then
      if sudo docker info > /dev/null 2>&1; then
        warn "no permission for the Docker daemon as $(id -un); using sudo"
        DOCKER=(sudo docker)
      elif [[ "$(uname -s)" == Linux ]] && command -v systemctl > /dev/null; then
        say "starting the Docker daemon"
        sudo systemctl start docker
        docker info > /dev/null 2>&1 || DOCKER=(sudo docker)
      fi
    fi
    "${DOCKER[@]}" info > /dev/null 2>&1 \
      || die "the Docker daemon is not reachable; start Docker (Docker Desktop on macOS/Windows) and retry"
  fi
  "${DOCKER[@]}" compose version > /dev/null 2>&1 \
    || die "the Docker compose plugin is missing: https://docs.docker.com/compose/install/linux/"
}

compose() { "${DOCKER[@]}" compose -p "$PROJECT" "${COMPOSE_FILES[@]}" "$@"; }
COMPOSE_FILES=(-f docker-compose.yml)

# --------------------------------------------------------------------------- #
# .env
# --------------------------------------------------------------------------- #
env_value() {  # value of KEY in .env, quotes stripped ("" when unset)
  local line
  line=$(grep -E "^[[:space:]]*(export[[:space:]]+)?$1=" .env | tail -n 1 || true)
  line=${line#*=}
  line=${line%$'\r'}
  line=${line#\"}; line=${line%\"}; line=${line#\'}; line=${line%\'}
  printf '%s' "$line"
}

check_env() {
  if [[ ! -f .env ]]; then
    cp .env.example .env
    die "created .env from .env.example; fill in the credentials (see README.md, \"Required access\") and run again"
  fi
  local missing=()
  local value
  for key in "${REQUIRED_KEYS[@]}"; do
    value=$(env_value "$key")
    # empty, or still the <placeholder> of .env.example
    [[ -n "$value" && "$value" != *"<"* ]] || missing+=("$key")
  done
  ((${#missing[@]} == 0)) || die "missing in .env: ${missing[*]} (see README.md, \"Required access\")"
}

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
port_busy() { (exec 3<> "/dev/tcp/127.0.0.1/$1") 2> /dev/null; }

chat_running() {
  [[ -n "$(compose ps --status running -q chat 2> /dev/null)" ]]
}

running_port() {  # host port of the running chat container
  local cid net port
  cid=$(compose ps -q chat 2> /dev/null | head -n 1)
  [[ -n "$cid" ]] || return 1
  net=$("${DOCKER[@]}" inspect -f '{{.HostConfig.NetworkMode}}' "$cid")
  if [[ "$net" == host ]]; then
    "${DOCKER[@]}" inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$cid" \
      | sed -n 's/^CHAT_PORT=//p' | tail -n 1
  else
    port=$("${DOCKER[@]}" port "$cid" 8070/tcp 2> /dev/null | head -n 1)
    printf '%s' "${port##*:}"
  fi
}

pick_port() {
  local want=${CHAT_PORT:-8070} p
  for ((p = want; p < want + 30; p++)); do
    if ! port_busy "$p"; then
      [[ "$p" == "$want" ]] || warn "port $want is taken; using $p"
      CHAT_PORT=$p
      return
    fi
  done
  die "no free port in $want-$((want + 29)); set CHAT_PORT"
}

health() { curl -fsS --max-time 5 "http://127.0.0.1:$1/api/health" 2> /dev/null || true; }

open_browser() {
  [[ "${NO_BROWSER:-0}" == 1 ]] && return
  if [[ "$(uname -s)" == Darwin ]]; then
    open "$1" > /dev/null 2>&1 || true
  elif [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v xdg-open > /dev/null; then
    xdg-open "$1" > /dev/null 2>&1 || true
  fi
}

seed_state() {
  # first Docker start: carry over the local chat's model selection, its
  # model-probe results and the LLM usage ledger (its AcademicCloud request
  # cap counts across both)
  mkdir -p .chat-state
  [[ -f .chat-state/.pipeline_model.json || ! -f .pipeline_model.json ]] \
    || cp .pipeline_model.json .chat-state/
  [[ -f .chat-state/_llm_usage_v6.json || ! -f eval/_llm_usage_v6.json ]] \
    || cp eval/_llm_usage_v6.json .chat-state/
  [[ -f .chat-state/.model_health.json || ! -f .model_health.json ]] \
    || cp .model_health.json .chat-state/
}

# --------------------------------------------------------------------------- #
# Layer 2: which Qdrant serves the index, and whether this project builds it
#   compose  the qdrant-l2 service; l2-index builds what is missing
#   remote   L2_QDRANT_URL of .env; l2-index builds what is missing there
#   reuse    a Qdrant already serving chunks_raw on this machine, managed
#            outside this project: used as it is, never written to
# --------------------------------------------------------------------------- #
L2_MODE=compose

choose_layer2() {
  local url
  url=$(env_value L2_QDRANT_URL)
  if [[ -n "$url" && ! "$url" =~ ://(127\.0\.0\.1|localhost)(:|/|$) ]]; then
    say "Layer 2: $url (from .env)"
    export L2_QDRANT_URL_DOCKER="$url"
    L2_MODE=remote
    return
  fi
  if [[ -n "$(compose ps --status running -q qdrant-l2 2> /dev/null)" ]]; then
    say "Layer 2: the qdrant-l2 container of this project"
    return
  fi
  if curl -fsS --max-time 3 "http://127.0.0.1:${L2_PORT:-6343}/collections/chunks_raw" > /dev/null 2>&1; then
    # a Qdrant started outside this project serves the index already; never
    # open its storage a second time, never build into it
    L2_MODE=reuse
    if [[ "$(uname -s)" == Linux ]]; then
      say "Layer 2: the Qdrant already running on 127.0.0.1:${L2_PORT:-6343} (host network)"
      COMPOSE_FILES+=(-f docker/compose.hostnet.yml)
      export L2_QDRANT_URL_DOCKER="http://127.0.0.1:${L2_PORT:-6343}"
    else
      say "Layer 2: the Qdrant already running on port ${L2_PORT:-6343}"
      export L2_QDRANT_URL_DOCKER="http://host.docker.internal:${L2_PORT:-6343}"
    fi
    return
  fi
  local dir=${L2_STORAGE_DIR:-./qdrant_l2_storage}
  mkdir -p "$dir"
  say "Layer 2: qdrant-l2 container on $dir"
}

run_indexer() {
  # l2-index checks the index and builds the missing parts; its progress
  # lines are shown here, and the chat starts only after it succeeded
  say "Layer-2 index: checking (a first build takes hours, resumable)"
  compose up -d --no-deps --no-build l2-index
  local cid code follower
  cid=$(compose ps -a -q l2-index | head -n 1)
  "${DOCKER[@]}" logs -f "$cid" 2>&1 \
    | grep --line-buffered -E '\[l2-index\]|files \||done:| ERROR | WARNING |Traceback|Error:' &
  follower=$!
  trap 'kill "$follower" 2> /dev/null; echo; warn "the index build goes on in the background; run ./run_chat.sh again to wait for it"; exit 130' INT
  code=$("${DOCKER[@]}" wait "$cid")
  trap - INT
  sleep 1
  kill "$follower" 2> /dev/null || true
  wait "$follower" 2> /dev/null || true
  [[ "$code" == 0 ]] \
    || die "the Layer-2 index build failed (exit $code); details: ./run_chat.sh logs l2-index"
}

# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
build_image() {
  local args=(build -t "$IMAGE" .)
  say "building the image (first time: ~10 min, ~6 GB; later only changed layers)"
  # BuildKit (the buildx plugin) is recommended; without it the legacy
  # builder takes over, deprecated but producing the same image
  if "${DOCKER[@]}" buildx version > /dev/null 2>&1; then
    DOCKER_BUILDKIT=1 "${DOCKER[@]}" "${args[@]}"
  else
    warn "buildx is not installed: building with Docker's legacy builder (works, but"
    warn "slower and deprecated; README.md, \"Docker build: buildx\" shows how to install it)"
    DOCKER_BUILDKIT=0 "${DOCKER[@]}" "${args[@]}"
  fi
}

wait_ready() {
  local port=$1 url="http://127.0.0.1:$1" t0=$SECONDS last="" state body err
  command -v curl > /dev/null || { say "chat UI: $url"; return; }
  say "waiting for the pipeline to warm up (graph snapshot, models, Layer 2)"
  while ((SECONDS - t0 < WAIT_S)); do
    body=$(health "$port")
    state=$(printf '%s' "$body" | grep -o '"pipeline":"[a-z]*"' | cut -d'"' -f4 || true)
    if [[ -n "$state" && "$state" != "$last" ]]; then
      printf '    pipeline: %s (%ds)\n' "$state" $((SECONDS - t0))
      last=$state
    fi
    case "$state" in
      ready)
        say "chat UI ready: $url"
        open_browser "$url"
        return 0 ;;
      error)
        err=$(printf '%s' "$body" | grep -o '"pipeline_error":"[^"]*"' | cut -d'"' -f4 || true)
        warn "pipeline warm-up failed: ${err:-see logs}"
        warn "the UI is up at $url, but questions will fail; check ./run_chat.sh logs and .env"
        return 1 ;;
    esac
    if ! chat_running; then
      compose logs --tail 40 chat || true
      die "the chat container stopped"
    fi
    sleep 3
  done
  warn "not ready after ${WAIT_S}s; the UI is at $url, see ./run_chat.sh logs"
}

cmd_start() {
  ensure_docker
  check_env
  if chat_running; then
    local port
    port=$(running_port)
    say "already running"
    wait_ready "${port:-8070}"
    return
  fi
  choose_layer2
  pick_port
  export CHAT_PORT HOST_UID HOST_GID
  HOST_UID=$(id -u); HOST_GID=$(id -g)
  seed_state
  build_image
  case "$L2_MODE" in
    compose)
      compose up -d --no-build qdrant-l2
      run_indexer ;;
    remote)
      run_indexer ;;
  esac
  say "starting the chat"
  compose up -d --no-deps --no-build chat
  wait_ready "$CHAT_PORT"
}

cmd_stop() {
  ensure_docker
  compose down
}

cmd_status() {
  ensure_docker
  compose ps -a
  local port
  port=$(running_port || true)
  [[ -n "$port" ]] && { echo; health "$port"; echo; }
}

cmd_logs() {
  ensure_docker
  compose logs -f --tail 200 "${1:-chat}"
}

case "${1:-start}" in
  start)   cmd_start ;;
  stop)    cmd_stop ;;
  restart) cmd_stop; cmd_start ;;
  status)  cmd_status ;;
  logs)    cmd_logs "${2:-chat}" ;;
  -h|--help|help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) die "unknown command: $1 (start | stop | restart | status | logs)" ;;
esac
