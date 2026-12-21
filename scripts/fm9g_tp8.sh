# Source only from a dedicated FM9G TP8 process. The local profile is pinned
# at installation, not discovered by scanning for the newest build.
fm9g_tp8_profile() {
    local dir="$1" target
    target=$(realpath -e "$dir") || return 1
    [[ "$target" == "$(dirname "$dir")/"* && -f "$dir.runtime.sha256" ]] || return 1
    [[ $(cat "$DTK_ROOT/.info/version-dev") == 26.10 ]] || return 1
    sha256sum -c --quiet "$dir.runtime.sha256" || return 1
    # A pointer to a different build must be repinned explicitly.
    grep -Fqx "$(sha256sum "$target/activate.sh")" "$dir.runtime.sha256" || return 1
    grep -Fqx "$(sha256sum "$target/inputs.sha256")" "$dir.runtime.sha256" || return 1
    python -B -c 'import torch,sys
sys.exit(0 if torch.cuda.device_count()==8 and all(
    torch.cuda.get_device_properties(i).gcnArchName.split(":")[0]=="gfx936"
    for i in range(8)) else 1)' || return 1
    # The profile checks the FM9G source and extension digests before export.
    source "$target/activate.sh" || return 1
    [[ "$INFINILM_FM4_NATIVE" == "$target" ]]
}
