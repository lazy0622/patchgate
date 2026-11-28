#!/usr/bin/env bash
set -Eeuo pipefail

excluded_ids=()
while (( $# )); do
    if [[ "$1" != --exclude || ! "${2-}" =~ ^[A-Za-z0-9_-]+__[A-Za-z0-9_-]+-[0-9]+$ ]]; then
        printf 'Usage: %s [--exclude INSTANCE_ID]...\n' "$0" >&2
        exit 2
    fi
    excluded_ids+=("$2")
    shift 2
done
export VCA_IMAGE_EXCLUSIONS="${excluded_ids[*]}"

cd -- "$(dirname -- "$0")/.."
repo="$PWD"
python="$repo/.venv/bin/python"
work="$repo/runs/gold_20261126"
baseline="$repo/runs/local_qwen_base30"
logs="$(dirname "$repo")/logs"
status="$repo/runs/PIPELINE_STATUS.txt"
stamp="$(date +%Y%m%d-%H%M%S)"
log="$logs/vca-pipeline-$stamp.log"
mkdir -p -- "$logs" "$work"
exec >> "$log" 2>&1
export DOCKER_HOST="${DOCKER_HOST:-unix:///run/user/$(id -u)/docker.sock}"
export HF_DATASETS_CACHE="$work/hf-datasets" HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
export PYTHONUTF8=1 PYTHON_DOTENV_DISABLED=1 MSWEA_SILENT_STARTUP=1
export LITELLM_LOCAL_MODEL_COST_MAP=True NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
export VCA_GOLD_WORK="$work"
vllm_session=""
vllm_log="$logs/vca-vllm-$stamp.log"

timestamp() { date '+%Y-%m-%dT%H:%M:%S%z'; }

record() {
    printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$(timestamp)" "$3" "$4" >> "$status"
    printf '%s END %s rc=%s %s\n' "$(timestamp)" "$1" "$3" "$4"
}

step() {
    local name="$1" started rc
    shift
    started="$(timestamp)"
    printf '%s START %s\n' "$started" "$name"
    set +e
    "$@"
    rc=$?
    set -e
    record "$name" "$started" "$rc" "log=$log"
    return "$rc"
}

gpu_free_mib() {
    nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]'
}

cleanup_vllm() {
    local rc="$?" started before after cleanup_rc=0
    trap - EXIT
    if [[ -n "$vllm_session" ]]; then
        set +e
        started="$(timestamp)"
        before="$(gpu_free_mib)"
        if tmux has-session -t "$vllm_session" 2>/dev/null; then
            tmux send-keys -t "$vllm_session" C-c
            for _ in {1..20}; do
                tmux has-session -t "$vllm_session" 2>/dev/null || break
                sleep 1
            done
            if tmux has-session -t "$vllm_session" 2>/dev/null; then
                tmux kill-session -t "$vllm_session" || cleanup_rc=$?
            fi
        fi
        after="$(gpu_free_mib)"
        record vllm_stop "$started" "$cleanup_rc" "GPU0 free MiB before=$before after=$after"
    fi
    exit "$rc"
}
trap cleanup_vllm EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

step prefetch "$python" -u - <<'PY'
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import docker
import requests
from datasets import load_dataset
from vca.eval.grade import DATASET
from vca.eval.subset import load_registry, sample_subset

expected = {
    "astropy__astropy-14598": "sha256:decdcf88a35a2c12c96043250d1d191473312fcc647c33c337a02b71a6617ad2",
    "astropy__astropy-14995": "sha256:e915829a4346d3235210c1808763acd3c0a7b8d622192d564e540a9968574573",
    "django__django-11099": "sha256:b2ef446a617d9ae83dad07fcc470d745b2134d4b5a488438da5854cab2251b61",
    "django__django-11276": "sha256:0ca57ac477a422a977978ea7dcea8fcefb5ab8d8b8e2fe395bf3d86fa37a29da",
    "django__django-11451": "sha256:aad8f68c59b6dce0f5d2ec80cf617d4f8c9e44a11ea54d2043cfa6acda21ebf6",
    "django__django-12308": "sha256:e49ccb30fc6e1f2f5153b2472b4bfcbb6accc8346f9eb55b1c45c7fcf4828d3e",
    "django__django-12713": "sha256:025d9d3c1a49211a42d554f7aed70bb4e731323871b6a565fece76e5395f0d04",
    "django__django-13109": "sha256:f07d510a95590299d5ce8c02d761a33704c82e65f6b67e582f383fefe015e27b",
    "django__django-13112": "sha256:5b9f918f75545c96110d7fb663cfcd6f486322e5520cc58142ff5a9332c0f1dd",
    "django__django-13315": "sha256:93a3046edcb6ae41448c06d5cd73cce71ea49c5f13086a0bf8807785e00f8897",
    "django__django-13401": "sha256:fe9dff8a31b76e659487f557d549afa2762eefcf9151c8ff8a5132fe1ee2f16e",
    "django__django-13794": "sha256:71828caceb9e0bd93ce68518fb3174b449b1dd5e5d70d79e37ff7dcaf8de340c",
    "django__django-14631": "sha256:d8117c513c689dec4730707dde0b3ade0c4b1768d266208d3937e04ad37c4774",
    "django__django-15268": "sha256:d6f8a7aa1e47de97370a03fa3d4d7815fd96b27d8e6dd688f5336c2d3eedfcff",
    "django__django-15277": "sha256:54db236cd830d506e36bd83344777ff69479eff67645dde910ce3b5168c4ba45",
    "django__django-15278": "sha256:d6f8a7aa1e47de97370a03fa3d4d7815fd96b27d8e6dd688f5336c2d3eedfcff",
    "django__django-15315": "sha256:2e07d3afc906495f955de922f5b8a8743c294cd36683036e08fce71a5ae6c593",
    "django__django-15525": "sha256:837c7f8bc22765ac417b69ec0ff582fca636314db29cffcd09245b32154d77b8",
    "django__django-16333": "sha256:05f73fc5a9a204f68ff5cb1e5775bbfaff387040012948f3494d042b466e3d12",
    "django__django-16877": "sha256:7dda8ce8c8ef383021f4b506a36513fe69ac672b9272ff82fa4f69413c11a413",
    "matplotlib__matplotlib-22865": "sha256:c360512331dd3a9bb6053a0601eb348c7c56d6f65e793127864cba8da5ed6083",
    "matplotlib__matplotlib-25287": "sha256:0a721ca71f4cfd2858777c2a451a954e50fa78f2551661a4cbcd0a9d6aa71c73",
    "matplotlib__matplotlib-25332": "sha256:00d42a208a1bf1eed6ce2b3c82dfa8522ff5653df697a02f3433a99fdf181198",
    "psf__requests-1766": "sha256:04d36df979a3cc89ceba67df58abd56e975e3b43db54ef69e94ec1ff5223d020",
    "pydata__xarray-4075": "sha256:628bf1c639902fc6937a8947c2a78f59375f309e4f2ba19b5e2ee648c48870e6",
    "pydata__xarray-6721": "sha256:855880ce6241af2349762fe34b893eb277216c9d053d08e1372c8dd6eb066021",
    "pylint-dev__pylint-4604": "sha256:b5fac9ce8ae7da0c6ad028bce73932b257eb44656985e4f7c7d73d7dfc60dcf7",
    "pytest-dev__pytest-8399": "sha256:3c85fd166169c5582bd607e3b996512d2e98a5edc732ab18de0ae8fd0dffabf6",
    "scikit-learn__scikit-learn-12682": "sha256:a96877e56adac27bc829be89cc4fec3cb2544896852a52818a83942cb65af5a2",
    "scikit-learn__scikit-learn-14053": "sha256:471ba71bec40ea27c33cc0e3c65918bc555e1508bbe8429fd8713dd94ee8efed",
    "scikit-learn__scikit-learn-14983": "sha256:e1cb918d2aefa616c6167568a29b233e818df45d2200ce123fdb9d2308453a5f",
    "sphinx-doc__sphinx-7985": "sha256:d391c2941a2478cbeb23c2d6e762a0d1f73814f4f2bd3f304f330215ffaf17f1",
    "sphinx-doc__sphinx-8551": "sha256:e872fa399a9ce697eb4153beafa2c9b006f268ee342442b7497862e607aa47b6",
    "sphinx-doc__sphinx-9591": "sha256:2dca3f31f7195a925a7f0d48a0c6bbfc7d10a7f7b7d67af7c90e7863b5ae1529",
    "sympy__sympy-12489": "sha256:a8e8249d6252148720faa5b5ac2b4a8c29c03b2aab84e3fe093cbbfc951ed9aa",
    "sympy__sympy-16886": "sha256:ef6962cc38502486b14a8673524bd43e6a6a6547d02c4b7b1715e74458362366",
    "sympy__sympy-17655": "sha256:feca33d61c6c03da455247d0076e6583361b5d781fecb0cdf81e056c164aca18",
    "sympy__sympy-19637": "sha256:021e152255c56386157eae3ee9ace29256f4ed3255be5ba8a9632954d35b2466",
    "sympy__sympy-20916": "sha256:380e9476fed689db726857924769874eb8ebc4b46f9ba59146bd3c4640e8b6b9",
    "sympy__sympy-23950": "sha256:9e4d8f3e80220ede57d1e31e676d84c84d9dfa01b7200badf3e9b5b736c15e47",
}
work = Path(os.environ["VCA_GOLD_WORK"])
client = docker.from_env(timeout=60)
info = client.info()
if expected_root := os.environ.get("VCA_DOCKER_ROOT_DIR"):
    assert info["DockerRootDir"] == expected_root
assert any("rootless" in item for item in info["SecurityOptions"])
rows = list(load_dataset(DATASET, split="test").select_columns(["repo","instance_id","image"]))
ids = load_registry(work / "candidates40.json")
excluded = set(load_registry(Path("benchmarks/dev_pilot.json"))) | {"psf__requests-2317"}
assert ids == sample_subset(rows, 40, 20261126, excluded) and set(ids) == expected.keys()
image_exclusions = set(os.environ["VCA_IMAGE_EXCLUSIONS"].split())
if unknown := image_exclusions - set(ids):
    raise SystemExit(f"Exclusions outside the candidate registry: {', '.join(sorted(unknown))}")
ids = [i for i in ids if i not in image_exclusions]
print(f"Image exclusions: {', '.join(sorted(image_exclusions)) or 'none'}")
images = {row["instance_id"]: row["image"] for row in rows if row["instance_id"] in expected}
before = client.df()["LayersSize"]
print(f"Candidate count={len(ids)}; initial layers={before} bytes; mirrors={info['RegistryConfig']['Mirrors']}")
registries = ["docker.m.daocloud.io", "docker.1ms.run", "dockerproxy.net"]
accept = ", ".join([
    "application/vnd.oci.image.index.v1+json", "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])

def image_id(ref):
    try:
        return client.images.get(ref).id
    except docker.errors.ImageNotFound:
        return None

def get(session, url, **kwargs):
    response = session.get(url, timeout=(12, 75), **kwargs)
    response.raise_for_status()
    return response

def mirror_load(host, image, config_hash):
    repo, tag = image.rsplit(":", 1)
    base = f"https://{host}/v2/{repo}"
    with requests.Session() as session, tempfile.TemporaryDirectory(prefix="mirror-", dir=work) as tmp:
        session.trust_env = False
        url = base + "/manifests/" + tag
        headers = {"Accept": accept}
        response = session.get(url, headers=headers, timeout=(12, 30))
        if response.status_code == 401:
            challenge = response.headers.get("WWW-Authenticate", "")
            fields = dict(re.findall(r'(\w+)="([^"]+)"', challenge))
            realm = urlparse(fields.get("realm", ""))
            if realm.scheme != "https" or realm.hostname not in {*registries, "m.daocloud.io", "auth.docker.io", "auth.1ms.run"}:
                raise ValueError("Unrecognized public registry authentication realm")
            auth = get(session, realm.geturl(), params={
                "service": fields.get("service", host), "scope": f"repository:{repo}:pull",
            }).json()
            headers["Authorization"] = "Bearer " + (auth.get("token") or auth["access_token"])
            response = get(session, url, headers=headers)
        response.raise_for_status()
        manifest = response.json()
        if "manifests" in manifest:
            amd = next(m["digest"] for m in manifest["manifests"]
                       if m.get("platform", {}).get("architecture") == "amd64"
                       and m["platform"].get("os") == "linux")
            manifest = get(session, base + "/manifests/" + amd, headers=headers).json()
        if manifest["config"]["digest"] != config_hash:
            raise ValueError("Mirror image configuration digest differs from Docker Hub")

        entries = {}
        for item in [manifest["config"], *manifest["layers"]]:
            digest = item["digest"]
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                raise ValueError("Unexpected blob digest")
            if digest in entries:
                continue
            path = Path(tmp) / digest.split(":", 1)[1]
            hasher = hashlib.sha256()
            with get(session, base + "/blobs/" + digest, headers=headers, stream=True) as response:
                with path.open("wb") as file:
                    for chunk in response.iter_content(1024 * 1024):
                        file.write(chunk)
                        hasher.update(chunk)
            if hasher.hexdigest() != path.name or path.stat().st_size != item["size"]:
                raise ValueError("Mirror blob failed checksum or size verification")
            entries[digest] = path

        archive_manifest = json.dumps([{
            "Config": entries[config_hash].name, "RepoTags": [image],
            "Layers": [entries[layer["digest"]].name for layer in manifest["layers"]],
        }]).encode()
        with subprocess.Popen(["docker", "load", "--quiet"], stdin=subprocess.PIPE) as load:
            with tarfile.open(fileobj=load.stdin, mode="w|") as archive:
                for path in entries.values():
                    archive.add(path, arcname=path.name)
                entry = tarfile.TarInfo("manifest.json")
                entry.size = len(archive_manifest)
                archive.addfile(entry, io.BytesIO(archive_manifest))
            load.stdin.close()
            if load.wait(timeout=600):
                raise RuntimeError("Verified archive rejected by docker load")
        if image_id(image) != config_hash:
            raise RuntimeError("Loaded image does not match the official configuration digest")

failed = []
for index, i in enumerate(ids, 1):
    image = images[i]
    print(f"Prefetch {index}/{len(ids)} {i}")
    current = image_id(image)
    if current == expected[i]:
        print("Verified cached image")
        continue
    if current is not None:
        failed.append(i)
        print("Canonical tag already points to a different image ID")
        continue
    for host in registries:
        try:
            print(f"Registry attempt {host}")
            mirror_load(host, image, expected[i])
            registries = [host, *(h for h in registries if h != host)]
            break
        except (requests.RequestException, ValueError, KeyError, StopIteration, OSError,
                RuntimeError, subprocess.SubprocessError) as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            detail = str(error) if isinstance(error, (ValueError, RuntimeError)) else ""
            print(f"{host}: {type(error).__name__} {status or ''} {detail}")
    else:
        failed.append(i)
        print("Failed all configured registry routes")
after = client.df()["LayersSize"]
print(f"Image layers: total={after} bytes; new={after - before} bytes")
if failed:
    raise SystemExit("Prefetch failed for: " + ", ".join(failed))
PY

step gold "$python" -u - <<'PY'
import json
import os
import time
from pathlib import Path
from uuid import uuid4
from vca.eval.grade import grade
from vca.eval.subset import load_registry

work = Path(os.environ["VCA_GOLD_WORK"])
lock = work / ".vca.lock"
deadline = time.monotonic() + 1800
while lock.exists() and time.monotonic() < deadline:
    time.sleep(5)
if lock.exists():
    raise SystemExit(f"Existing grader still holds {lock}")
def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
smoke = read(work / "smoke/grade_gold.json")
previous = read(work / "grade_gold.json")
excluded = set(os.environ["VCA_IMAGE_EXCLUSIONS"].split())
pending = [i for i in load_registry(work / "candidates40.json") if i not in excluded and i not in smoke and i not in previous]
print(f"Gold remaining={len(pending)}, previous={len(set(smoke) | set(previous))}, max_workers=4")
if pending:
    grade(work, run_id=f"vca-gold-{uuid4().hex[:12]}", gold=True, ids=pending, workers=4)
PY

step register_eval30 "$python" -u - <<'PY'
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from datasets import load_dataset
from vca.eval.grade import DATASET
from vca.eval.subset import load_registry, sample_subset, write_registry

work = Path(os.environ["VCA_GOLD_WORK"])
ids = load_registry(work / "candidates40.json")
exclusions = {
    i: "Official image could not be downloaded from the available registries"
    for i in sorted(set(os.environ["VCA_IMAGE_EXCLUSIONS"].split()))
}
eligible = set(ids) - exclusions.keys()
rows = list(load_dataset(DATASET, split="test").select_columns(["repo","instance_id"]))
repos = {r["instance_id"]:r["repo"] for r in rows}
grades = {}
for path in (work / "smoke/grade_gold.json", work / "grade_gold.json"):
    if path.exists():
        grades.update(json.loads(path.read_text(encoding="utf-8")))
if missing := eligible - grades.keys():
    raise SystemExit(f"Missing gold reports: {', '.join(sorted(missing))}")
passed = {i for i in eligible if grades[i]["resolved"]}
table = ["instance_id\trepo\tstatus\treason"]
for i in ids:
    if i in exclusions:
        table.append(f"{i}\t{repos[i]}\texcluded\t{exclusions[i]}")
        continue
    g = grades[i]
    reason = g.get("failure_reason") or " / ".join(
        f"{kind}: {', '.join(g[key])}" for key,kind in [("f2p_failed","FAIL_TO_PASS"),("p2p_failed","PASS_TO_PASS")]
        if g.get(key)
    )
    if not g["resolved"] and not reason:
        reason = f"Inspect official logs for run {g['run_id']}"
    table.append(f"{i}\t{repos[i]}\t{g['status']}\t{' '.join(reason.split())}")
(work / "gold_results.tsv").write_text("\n".join(table) + "\n", encoding="utf-8")
print(f"Gold resolved {len(passed)}/{len(eligible)} eligible candidates; full table at {work / 'gold_results.tsv'}")
if len(passed) < 30:
    raise SystemExit("Fewer than 30 gold-resolved candidates")
seed = 20261126
selected = sample_subset(rows, 30, seed, set(repos) - passed)
path = Path("benchmarks/eval30.json")
excluded_instances = [{"instance_id": i, "reason": reason} for i, reason in exclusions.items()]
if path.exists():
    assert load_registry(path) == selected, "Existing eval30 revision differs"
    assert json.loads(path.read_text(encoding="utf-8")).get("excluded_instances", []) == excluded_instances, \
        "Existing eval30 exclusions differ"
else:
    with TemporaryDirectory(dir=path.parent) as temp:
        draft = Path(temp) / path.name
        registry = write_registry(
            draft, selected, dataset=DATASET, split="test", seed=seed,
            note=f"Stratified 30 from {len(passed)} gold-resolved candidates after {len(exclusions)} image exclusions",
        )
        registry["excluded_instances"] = excluded_instances
        draft.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        draft.replace(path)
registry = json.loads(path.read_text(encoding="utf-8"))
print(f"eval30 sha256={registry['sha256']} repositories={dict(sorted(Counter(repos[i] for i in selected).items()))}")
PY

started="$(timestamp)"
if ! free="$(gpu_free_mib)" || [[ ! "$free" =~ ^[0-9]+$ ]]; then
    record gpu0_preflight "$started" 1 "Could not read GPU0 free memory"
    exit 1
fi
if (( free < 33792 )); then
    record baseline_skip "$started" 0 "GPU0 free $free MiB; requires 33792 MiB (33 GiB)"
    exit 0
fi
record gpu0_preflight "$started" 0 "GPU0 free $free MiB"

start_vllm() {
    local model_script="$(dirname "$repo")/serve_qwen36.sh"
    local model_path="$(dirname "$repo")/venv/bin"
    if tmux has-session -t '=vca-vllm' 2>/dev/null; then
        printf 'A vca-vllm session already exists\n' >&2
        return 1
    fi
    if curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
        printf 'Port 8000 already serves a model\n' >&2
        return 1
    fi
    [[ -f "$model_script" && -x "$model_path/vllm" ]] || return 1
    local command
    printf -v command 'export PATH=%q:$PATH VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1; exec bash %q >> %q 2>&1' \
        "$model_path" "$model_script" "$vllm_log"
    vllm_session="$(tmux new-session -d -P -F '#{session_id}' -s vca-vllm "$command")" || return 1
    for _ in {1..120}; do
        tmux has-session -t "$vllm_session" 2>/dev/null || { tail -30 "$vllm_log"; return 1; }
        if curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:8000/v1/models |
            "$python" -c 'import json,sys; sys.exit(not any(m["id"] == "qwen3.6-35b-a3b" for m in json.load(sys.stdin)["data"]))' 2>/dev/null; then
            return 0
        fi
        sleep 5
    done
    printf 'Timed out waiting for vLLM; see %s\n' "$vllm_log" >&2
    return 1
}

step vllm_start start_vllm
step runner "$python" -m vca.eval.runner --registry benchmarks/eval30.json --config configs/local_qwen.yaml \
    --output "$baseline" --workers 4 --run-label local_qwen_base30
step official_grade "$python" -m vca.eval.grade --run-dir "$baseline" --workers 4

attribute() {
    "$python" - "$baseline" <<'PY'
import json
import sys
from pathlib import Path
from datasets import load_dataset
from vca.eval.grade import DATASET
from vca.eval.subset import load_registry

run = Path(sys.argv[1])
ids = set(load_registry(Path("benchmarks/eval30.json")))
data = load_dataset(DATASET, split="test").select_columns(["instance_id","patch"])
meta = {row["instance_id"]: {"patch": row["patch"]} for row in data if row["instance_id"] in ids}
assert meta.keys() == ids
(run / "gold_meta.json").write_text(json.dumps(meta), encoding="utf-8")
PY
    local rc=$?
    (( rc == 0 )) || return "$rc"
    "$python" -m vca.attribution "$baseline" --gold-meta "$baseline/gold_meta.json" |
        tee "$baseline/attribution.md" || return $?
    "$python" -m vca.eval.metrics "$baseline" --markdown | tee "$baseline/metrics.md"
}

step attribution attribute

