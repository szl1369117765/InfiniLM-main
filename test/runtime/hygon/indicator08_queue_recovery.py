"""Continue a failed timing campaign without treating aborted runs as samples."""

import json
import shutil


def restore_wave_group(origin, output, scope, tag, mode, dma, log):
    if origin is None:
        return None
    state = json.loads((origin / "run_state.json").read_bytes())
    if state["scope"] != scope:
        raise ValueError("Cannot resume from an incompatible measurement scope")
    guards = {rec["name"]: rec["guard"] for rec in state["history"] if rec["rc"] == 0}
    if tag not in guards:
        return None
    source = origin / "requests"
    target = output / "requests"
    artifacts = {f"{tag}.json": f"native-{mode}.json",
                 f"{tag}-trace.json": f"native-{mode}-request-trace.json"}
    if dma:
        artifacts[f"{tag}-dma-trace.json"] = f"native-{mode}-dma-trace.json"
    for name, dest in artifacts.items():
        shutil.copyfile(source / name, target / dest)
    log.write(f"Recovered previously completed {tag} from {origin}\n")
    return guards[tag]


def run_or_resume(guarded_run, sample, args, cwd, env, log, timeout, status_path, *,
                  tag, mode, out, dma, origin, scope):
    recovered = restore_wave_group(origin, out, scope, tag, mode, dma, log)
    if recovered is not None:
        return 0, recovered
    rc, guard = guarded_run(args, cwd, env, log, timeout, status_path, sample=sample)
    if rc != -11:
        return rc, guard
    # The first attempt exited before producing a complete audited round.
    # Retain its partial artifacts and retry the same load exactly once.
    attempt = out / "aborted" / tag
    attempt.mkdir(parents=True, exist_ok=False)
    for path in (cwd / f"native-{mode}.json", cwd / f"native-{mode}-request-trace.json",
                 cwd / f"native-{mode}-dma-trace.json", status_path):
        if path.is_file():
            path.rename(attempt / path.name)
    log.write(f"\n{tag} exited -11. Retrying the same worker and measurement protocol.\n")
    log.flush()
    return guarded_run(args, cwd, env, log, timeout, status_path, sample=sample)
