"""Command-line entry point (stdlib argparse, no extra dependency).

Exit codes: 0 success / valid, 1 verification failure or divergence, 2 usage or input error.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from merkletape._version import __version__
from merkletape.core import signing
from merkletape.core.canonical import CanonicalizationError, loads
from merkletape.core.store.bundle import BundleError, DirBundle, open_bundle, pack, unpack
from merkletape.core.store.index import reindex
from merkletape.core.verify import load_events, verify_run_full
from merkletape.runtime.session import NotReplayableError

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2

Handler = Callable[[argparse.Namespace], int]


class CliError(Exception):
    """A user-facing error reported with exit code 2."""


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False))


# keys ---------------------------------------------------------------------------------------


def cmd_keys_generate(args: argparse.Namespace) -> int:
    key = signing.generate()
    priv, pub = signing.save(key, args.output, overwrite=args.force)
    print(f"private key: {priv}")
    print(f"public key:  {pub}")
    print(f"key_id:      {key.key_id}")
    return EXIT_OK


def cmd_keys_inspect(args: argparse.Namespace) -> int:
    pub = signing.load_public(args.path)
    info = {"key_id": signing.key_id_for(signing.b64u_decode(pub)), "public_key": pub}
    if args.json:
        _print_json(info)
    else:
        print(f"key_id:     {info['key_id']}")
        print(f"public_key: {info['public_key']}")
    return EXIT_OK


# verify / inspect -----------------------------------------------------------------------------


def _run_ids(bundle_path: str, run: str | None) -> tuple[Any, list[str]]:
    bundle = open_bundle(bundle_path)
    ids = [run] if run else bundle.run_ids()
    if not ids:
        raise CliError(f"{bundle_path} contains no runs")
    return bundle, ids


def _expected_key_id(args: argparse.Namespace) -> str | None:
    if getattr(args, "trusted_key", None):
        pub = signing.load_public(args.trusted_key)
        return signing.key_id_for(signing.b64u_decode(pub))
    value: str | None = getattr(args, "expect_key_id", None)
    return value


def cmd_verify(args: argparse.Namespace) -> int:
    bundle, ids = _run_ids(args.bundle, args.run)
    expected = _expected_key_id(args)
    results = [
        verify_run_full(
            bundle, rid, require_signed=args.require_signed, expected_key_id=expected
        ).result
        for rid in ids
    ]
    if args.json:
        _print_json([r.to_dict() for r in results])
    else:
        for r in results:
            line = f"{r.run_id}: {r.summary()}"
            if r.ok:
                line += f"  events={r.event_count} root={r.root_hash}"
                if r.key_id:
                    line += f" key_id={r.key_id}"
                if r.redacted_events:
                    line += f" redacted={r.redacted_events}"
            elif r.detail:
                line += f"  ({r.detail})"
            print(line)
    return EXIT_OK if all(r.ok for r in results) else EXIT_FAIL


def _short(digest: str | None) -> str:
    return (digest or "-")[7:19] if digest else "-"


def cmd_inspect(args: argparse.Namespace) -> int:
    bundle, ids = _run_ids(args.bundle, args.run)
    report = []
    for rid in ids:
        manifest = bundle.manifest(rid)
        events = load_events(bundle, rid)
        report.append({"run_id": rid, "manifest": manifest, "events": events})
    if args.json:
        _print_json(report)
        return EXIT_OK
    print(f"bundle: {args.bundle}")
    for item in report:
        m = item["manifest"] or {}
        fo = m.get("fork_origin")
        print(f"run {item['run_id']}")
        print(f"  events:   {len(item['events'])} (manifest: {m.get('event_count', '-')})")
        print(f"  root:     {m.get('root_hash', '-')}")
        print(f"  signed:   {m.get('key_id') or 'no (signature: null)'}")
        if fo:
            print(f"  fork of:  {fo['source_run_id']} at seq {fo['source_seq']}")
        if args.events:
            hdr = ("seq", "event_type", "actor", "call_id", "effect")
            print(f"  {hdr[0]:>4}  {hdr[1]:<15} {hdr[2]:<28} {hdr[3]:<8} {hdr[4]:<13} hash")
            for e in item["events"]:
                actor = e.get("actor") or {}
                name = f"{actor.get('component')}:{actor.get('name')}"
                print(
                    f"  {e.get('seq'):>4}  {e.get('event_type', ''):<15} {name[:28]:<28} "
                    f"{actor.get('call_id') or '-':<8} {e.get('side_effect_class') or '-':<13} "
                    f"{_short(e.get('event_hash'))}"
                )
    return EXIT_OK


# pack / unpack / reindex --------------------------------------------------------------------


def cmd_pack(args: argparse.Namespace) -> int:
    out = pack(args.src, args.out)
    print(f"packed {args.src} -> {out}")
    return EXIT_OK


def cmd_unpack(args: argparse.Namespace) -> int:
    out = unpack(args.src, args.out)
    print(f"unpacked {args.src} -> {out}")
    return EXIT_OK


def cmd_reindex(args: argparse.Namespace) -> int:
    bundle = open_bundle(args.bundle)
    if not isinstance(bundle, DirBundle):
        raise CliError("reindex needs a directory bundle")
    print(f"index written to {reindex(bundle)}")
    return EXIT_OK


# record / replay / verify-cert -----------------------------------------------------------


def load_agent(ref: str) -> Callable[..., Any]:
    """Resolve 'package.module:function' or 'path/to/file.py:function'."""
    target, sep, name = ref.rpartition(":")
    if not sep or not target or not name:
        raise CliError("--agent must look like module:function or path/to/file.py:function")
    if target.endswith(".py"):
        path = os.path.abspath(target)
        mod_name = "merkletape_agent_" + os.path.splitext(os.path.basename(path))[0]
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise CliError(f"cannot load {target}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
    else:
        if os.getcwd() not in sys.path:
            sys.path.insert(0, os.getcwd())
        module = importlib.import_module(target)
    fn = getattr(module, name, None)
    if not callable(fn):
        raise CliError(f"{ref} is not a callable")
    return fn


def _task_input(args: argparse.Namespace) -> Any:
    if args.input_file:
        with open(args.input_file, "rb") as fh:
            return loads(fh.read())
    if args.input is not None:
        return loads(args.input)
    return None


def _key(args: argparse.Namespace) -> signing.SigningKey | None:
    return signing.load(args.key) if args.key else None


def cmd_record(args: argparse.Namespace) -> int:
    from merkletape.runtime.recorder import run

    agent = load_agent(args.agent)
    guard = None if args.guard == "off" else args.guard
    res = run(args.output, agent, _task_input(args), signing_key=_key(args), guard=guard)
    m = res.manifest
    print(f"recorded run {res.run_id} -> {res.path}")
    print(f"  events: {m['event_count']}  root: {m['root_hash']}")
    print(f"  signed: {m['key_id'] or 'no (signature: null)'}")
    for w in res.warnings:
        print(f"  warning: {w}")
    if res.guard_detections:
        sources = sorted({d.source for d in res.guard_detections})
        print(f"  warning: {len(res.guard_detections)} direct nondeterministic read(s): {sources}")
    return EXIT_OK


def _print_divergence(div: dict[str, Any]) -> None:
    print(f"  first_divergent_seq: {div['first_divergent_seq']}")
    print(f"  reason:              {div['divergence_reason']}")
    if div["contributing"]:
        print(f"  contributing:        {', '.join(div['contributing'])}")
    print(f"  expected:            {div['expected_event_type']} {div['expected_hash']}")
    print(f"  actual:              {div['actual_event_type']} {div['actual_hash']}")
    for d in div["field_diffs"][:20]:
        print(f"  diff:                {d['pointer']}")


def cmd_replay(args: argparse.Namespace) -> int:
    from merkletape.runtime.replayer import replay

    agent = load_agent(args.agent)
    res = replay(
        args.bundle,
        agent,
        run_id=args.run,
        signing_key=_key(args),
        guard=args.guard,
        store=not args.no_store,
        cert_path=args.cert,
    )
    cert = res.certificate.data
    if args.json:
        _print_json(cert)
    else:
        sig = cert["verifier_key_id"] or "unsigned"
        print(f"{cert['subject']['run_id']}: {cert['verdict']} ({sig})")
        print(f"  events compared: {cert['replay']['events_compared']}")
        if cert["divergence"]:
            _print_divergence(cert["divergence"])
        if res.cert_path:
            print(f"  certificate: {res.cert_path}")
    return EXIT_OK if res.matched else EXIT_FAIL


def cmd_verify_cert(args: argparse.Namespace) -> int:
    from merkletape.core.certificate import verify_certificate

    with open(args.cert, "rb") as fh:
        cert = loads(fh.read())
    if not isinstance(cert, dict):
        raise CliError("certificate is not a JSON object")
    bundle = open_bundle(args.bundle)
    check = verify_certificate(cert, bundle, expected_verifier_key_id=args.expect_key_id)
    if args.json:
        _print_json({"ok": check.ok, "verdict": check.verdict, "signed": check.signed,
                     "problem": check.problem.value if check.problem else None,
                     "detail": check.detail})
    else:
        print(check.summary())
    if not check.ok:
        return EXIT_FAIL
    if args.require_match and check.verdict != "MATCH":
        return EXIT_FAIL
    return EXIT_OK


# fork / diff / shadow / chaos -----------------------------------------------------------------


def _parse_value(text: str) -> Any:
    if text.startswith("@"):
        with open(text[1:], "rb") as fh:
            return loads(fh.read())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _parse_sets(items: Sequence[str]) -> tuple[tuple[str, Any], ...]:
    out = []
    for item in items:
        pointer, sep, value = item.partition("=")
        if not sep:
            raise CliError(f"--set expects POINTER=VALUE, got {item!r}")
        out.append((pointer, _parse_value(value)))
    return tuple(out)


def _parse_params(items: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise CliError(f"--param expects NAME=VALUE, got {item!r}")
        out[key] = int(value) if value.lstrip("-").isdigit() else value
    return out


def _guard_policy(args: argparse.Namespace) -> Any:
    from merkletape.runtime.guard import GuardPolicy, StalePolicy

    return GuardPolicy(
        live_reads=args.live_reads,
        allow_live=frozenset(args.allow_live or ()),
        stale_policy=StalePolicy(args.stale_policy),
    )


def _print_guard(guard: dict[str, Any]) -> None:
    live = guard.get("live_tool_calls") or {}
    print(f"  guard: {guard['violations']} blocked, {guard['stale_state_flags']} stale-state "
          f"flag(s), live tool calls {live or 'none'}")
    for d in guard.get("decisions", []):
        if d["action"] == "BLOCKED":
            print(f"    blocked seq {d['seq']} {d['tool']} [{d['effect']}]: {d['reason']}")


def cmd_fork(args: argparse.Namespace) -> int:
    from merkletape.core.verify import lineage_events
    from merkletape.runtime.forker import fork, single_run_id, writable_bundle
    from merkletape.runtime.guarded import Intervention

    bundle = writable_bundle(args.bundle)
    run_id = single_run_id(bundle, args.run)
    if args.fault:
        if args.set:
            raise CliError("use either --set or --fault")
        iv = Intervention.fault(args.fault, _parse_params(args.param or []), seed=args.seed)
    elif args.set:
        lineage = lineage_events(bundle, run_id)
        if not 0 <= args.at < len(lineage):
            raise CliError(f"--at must be within 0..{len(lineage) - 1}")
        target = lineage[args.at]["event_type"]
        kinds = {"TOOL_RESULT": "tool_result", "LLM_RESPONSE": "llm_response"}
        if target not in kinds:
            raise CliError(f"--set needs a TOOL_RESULT or LLM_RESPONSE at seq {args.at}, "
                           f"found {target}")
        iv = Intervention(kinds[target], _parse_sets(args.set), llm_policy=args.policy)
    else:
        iv = Intervention("identity", llm_policy=args.policy)
    res = fork(
        args.bundle, load_agent(args.agent), at=args.at, run_id=run_id, intervention=iv,
        policy=_guard_policy(args), llm_policy=args.policy, seed=args.seed,
        signing_key=_key(args),
    )
    if args.json:
        _print_json(res.to_dict())
        return EXIT_OK
    print(f"fork {res.run_id} of {res.source_run_id} at seq {res.at} "
          f"({iv.kind}, intervention {res.fork_origin['intervention_digest']})")
    print(f"  status: {res.status}  output: {json.dumps(res.output, sort_keys=True)}")
    for f in res.faults:
        print(f"  fault injected: {f['fault_type']} {json.dumps(f['params'], sort_keys=True)}")
    _print_guard(res.guard)
    print(f"  verify: {verify_run_full(bundle, res.run_id).result.summary()}")
    return EXIT_OK


def cmd_diff(args: argparse.Namespace) -> int:
    from merkletape.runtime.diff import diff_runs

    report = diff_runs(open_bundle(args.bundle), args.run_a, args.run_b)
    fmt = "json" if args.json else args.format
    if fmt == "json":
        _print_json(report.to_dict())
    elif fmt == "md":
        print(report.render_md())
    else:
        print(report.render_text())
    return EXIT_OK if report.identical else EXIT_FAIL


def cmd_shadow(args: argparse.Namespace) -> int:
    from merkletape.runtime.shadow import shadow

    res = shadow(
        args.bundle, load_agent(args.agent), run_id=args.run, policy=_guard_policy(args),
        signing_key=_key(args), cert_path=args.cert, store=not args.no_store,
    )
    cert = res.certificate.data
    if args.json:
        _print_json({"certificate": cert, "shadow_run_id": res.shadow_run_id,
                     "guard": res.guard, "status": res.status})
    else:
        print(f"{cert['subject']['run_id']}: {cert['verdict']} (LIVE_SHADOW, shadow run "
              f"{res.shadow_run_id})")
        if cert["divergence"]:
            _print_divergence(cert["divergence"])
        _print_guard(res.guard)
        if res.cert_path:
            print(f"  certificate: {res.cert_path}")
    return EXIT_OK if res.matched else EXIT_FAIL


def cmd_bench(args: argparse.Namespace) -> int:
    from merkletape.bench.harness import SUITES, BenchConfig, run_bench
    from merkletape.bench.workloads import WORKLOADS

    suites = SUITES if not args.suite or "all" in args.suite else tuple(args.suite)
    sign = not args.no_sign
    if sign:
        try:
            import cryptography  # noqa: F401
        except ImportError:
            sign = False
    cfg = BenchConfig(
        suites=suites,
        frameworks=tuple(args.framework or ("mcp", "langgraph", "openai_agents")),
        workloads=tuple(args.workload or WORKLOADS),
        overhead_trials=5 if args.quick else args.overhead_trials,
        warmup=1 if args.quick else args.warmup,
        fidelity_runs=2 if args.quick else args.fidelity_runs,
        chaos_trials=2 if args.quick else args.chaos_trials,
        bootstrap_resamples=200 if args.quick else args.bootstrap,
        seed=args.seed, sign=sign, out=Path(args.out) if args.out else None,
        progress=None if args.json else (lambda msg: print(f"  {msg}", file=sys.stderr)),
    )
    res = run_bench(cfg)
    if args.json:
        _print_json(res["headline"])
    else:
        print(json.dumps(res["headline"], indent=2, sort_keys=True))
        if cfg.out:
            print(f"results: {cfg.out}/results.json, {cfg.out}/summary.md")
    return 0


def cmd_chaos(args: argparse.Namespace) -> int:
    from merkletape.chaos.faults import FAULT_TYPES, FaultSpec
    from merkletape.chaos.plan import Plan
    from merkletape.chaos.runner import run_experiment

    if args.plan:
        with open(args.plan, "rb") as fh:
            data = loads(fh.read())
        if not isinstance(data, dict):
            raise CliError("plan is not a JSON object")
        plan = Plan.from_json(data)
    elif args.fault:
        plan = Plan(faults=(FaultSpec(args.fault, _parse_params(args.param or [])),),
                    targets="all" if args.sweep or args.k is None else tuple(args.k))
    elif args.sweep:
        plan = Plan.sweep(FAULT_TYPES, targets="all" if args.k is None else args.k)
    else:
        raise CliError("give --plan, --fault or --sweep")
    overrides: dict[str, Any] = {}
    if args.trials is not None:
        overrides["trials"] = args.trials
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.policy is not None:
        overrides["llm_policy"] = args.policy
    if args.bootstrap is not None:
        overrides["bootstrap_resamples"] = args.bootstrap
    if overrides:
        plan = Plan.from_json({**plan.to_json(), **overrides})
    oracle = load_agent(args.oracle) if args.oracle else None
    report = run_experiment(
        args.bundle, load_agent(args.agent), plan, run_id=args.run, oracle=oracle,
        policy=_guard_policy(args), signing_key=_key(args),
        progress=None if args.json else (lambda msg: print(f"  {msg}", file=sys.stderr)),
    )
    if args.json:
        out = report.to_dict(include_trials=False)
        out["results_path"] = str(report.results_path)
        _print_json(out)
    else:
        print(report.render_table())
        print(f"raw per-trial outcomes: {report.results_path}")
    return EXIT_OK


def _add_guard_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--live-reads", action="store_true",
                   help="HYBRID_FORK: run READ_ONLY tools live (staleness-checked)")
    p.add_argument("--allow-live", action="append", metavar="TOOL",
                   help="allow an IDEMPOTENT tool (recorded key) to run live; IRREVERSIBLE never")
    p.add_argument("--stale-policy", choices=["warn", "serve_recorded", "fail"], default="warn")


# parser -------------------------------------------------------------------------------------


def _add_verify_trust(p: argparse.ArgumentParser) -> None:
    p.add_argument("--require-signed", action="store_true", help="fail if not Ed25519-signed")
    p.add_argument("--expect-key-id", help="fail unless signed by this key_id")
    p.add_argument("--trusted-key", help="fail unless signed by the key in this file")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="merkletape",
        description="Verifiable deterministic replay for tool-using LLM agents.",
    )
    parser.add_argument("--version", action="version", version=f"merkletape {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    keys = sub.add_parser("keys", help="manage Ed25519 keys")
    ksub = keys.add_subparsers(dest="keys_command", metavar="ACTION", required=True)
    gen = ksub.add_parser("generate", aliases=["gen"], help="generate a key pair")
    gen.add_argument("-o", "--output", default=str(signing.DEFAULT_KEY_PATH))
    gen.add_argument("--force", action="store_true", help="overwrite an existing key")
    gen.set_defaults(func=cmd_keys_generate)
    ins = ksub.add_parser("inspect", aliases=["show"], help="show key_id and public key")
    ins.add_argument("path")
    ins.add_argument("--json", action="store_true")
    ins.set_defaults(func=cmd_keys_inspect)

    ver = sub.add_parser("verify", help="verify chain, manifest, signature and ancestry")
    ver.add_argument("bundle")
    ver.add_argument("--run", help="verify only this run_id")
    ver.add_argument("--json", action="store_true")
    _add_verify_trust(ver)
    ver.set_defaults(func=cmd_verify)

    insp = sub.add_parser("inspect", help="show runs and events")
    insp.add_argument("bundle")
    insp.add_argument("--run")
    insp.add_argument("--events", action="store_true", help="list every event")
    insp.add_argument("--json", action="store_true")
    insp.set_defaults(func=cmd_inspect)

    pk = sub.add_parser("pack", help="pack a directory bundle into a reproducible archive")
    pk.add_argument("src")
    pk.add_argument("out")
    pk.set_defaults(func=cmd_pack)
    up = sub.add_parser("unpack", help="unpack an archive into a directory bundle")
    up.add_argument("src")
    up.add_argument("out")
    up.set_defaults(func=cmd_unpack)
    rec = sub.add_parser("record", help="record an agent function into a bundle")
    rec.add_argument("-o", "--output", required=True, help="bundle directory (.mtape)")
    rec.add_argument("--agent", required=True, help="module:function or file.py:function")
    rec.add_argument("--input", help="task input as JSON text")
    rec.add_argument("--input-file", help="task input JSON file")
    rec.add_argument("--key", help="Ed25519 private key file used to sign the manifest")
    rec.add_argument("--guard", choices=["off", "lenient", "strict"], default="off")
    rec.set_defaults(func=cmd_record)

    rep = sub.add_parser("replay", help="offline replay plus a Replay Certificate")
    rep.add_argument("bundle")
    rep.add_argument("--agent", required=True, help="module:function or file.py:function")
    rep.add_argument("--run", help="run_id (required when the bundle has several runs)")
    rep.add_argument("--cert", help="also write the certificate to this path")
    rep.add_argument("--key", help="verifier's Ed25519 private key used to sign the certificate")
    rep.add_argument("--guard", choices=["off", "lenient", "strict"], default="lenient")
    rep.add_argument("--no-store", action="store_true", help="do not store it under certs/")
    rep.add_argument("--json", action="store_true")
    rep.set_defaults(func=cmd_replay)

    vc = sub.add_parser("verify-cert", help="check a Replay Certificate against a bundle")
    vc.add_argument("cert")
    vc.add_argument("bundle")
    vc.add_argument("--expect-key-id", help="fail unless signed by this verifier key_id")
    vc.add_argument("--require-match", action="store_true", help="fail unless verdict is MATCH")
    vc.add_argument("--json", action="store_true")
    vc.set_defaults(func=cmd_verify_cert)

    fk = sub.add_parser("fork", help="branch a run at a seq with an intervention (HYBRID_FORK)")
    fk.add_argument("bundle")
    fk.add_argument("--at", type=int, required=True, help="seq of the event to intervene on")
    fk.add_argument("--agent", required=True, help="module:function or file.py:function")
    fk.add_argument("--run", help="source run_id (required when the bundle has several runs)")
    fk.add_argument("--set", action="append", metavar="POINTER=VALUE",
                    help="override the recorded TOOL_RESULT/LLM_RESPONSE at --at, e.g. "
                         "/payload/result=@file.json or /payload/result/amount=10")
    fk.add_argument("--fault", help="inject a fault into the TOOL_RESULT at --at")
    fk.add_argument("--param", action="append", metavar="NAME=VALUE", help="fault parameter")
    fk.add_argument("--mode", choices=["hybrid"], default="hybrid")
    fk.add_argument("--policy", choices=["recorded_then_live", "live"],
                    default="recorded_then_live", help="model calls after the fork point")
    fk.add_argument("--seed", type=int, default=0)
    fk.add_argument("--key", help="Ed25519 private key used to sign the child manifest")
    fk.add_argument("--json", action="store_true")
    _add_guard_flags(fk)
    fk.set_defaults(func=cmd_fork)

    df = sub.add_parser("diff", help="trajectory diff of two runs")
    df.add_argument("bundle")
    df.add_argument("run_a")
    df.add_argument("run_b")
    df.add_argument("--format", choices=["text", "json", "md"], default="text")
    df.add_argument("--json", action="store_true", help="same as --format json")
    df.set_defaults(func=cmd_diff)

    sh = sub.add_parser("shadow", help="run live next to a recording (LIVE_SHADOW) and certify")
    sh.add_argument("bundle")
    sh.add_argument("--agent", required=True)
    sh.add_argument("--run")
    sh.add_argument("--cert", help="also write the certificate to this path")
    sh.add_argument("--key", help="Ed25519 key that signs the shadow run and the certificate")
    sh.add_argument("--no-store", action="store_true")
    sh.add_argument("--json", action="store_true")
    _add_guard_flags(sh)
    sh.set_defaults(func=cmd_shadow)

    ch = sub.add_parser("chaos", help="paired fault-injection experiment at tool boundaries")
    ch.add_argument("bundle")
    ch.add_argument("--agent", required=True)
    ch.add_argument("--run")
    ch.add_argument("--plan", help="plan JSON file")
    ch.add_argument("--fault", help="single fault type (default parameters plus --param)")
    ch.add_argument("--param", action="append", metavar="NAME=VALUE")
    ch.add_argument("--k", type=int, action="append", help="tool boundary index (repeatable)")
    ch.add_argument("--sweep", action="store_true",
                    help="every boundary (and every fault type unless --fault is given)")
    ch.add_argument("-n", "--trials", type=int, help="paired trials per cell")
    ch.add_argument("--seed", type=int)
    ch.add_argument("--policy", choices=["recorded_then_live", "live"])
    ch.add_argument("--bootstrap", type=int, help="bootstrap resamples (default 10000)")
    ch.add_argument("--oracle", help="module:function deciding success (default: status)")
    ch.add_argument("--key", help="Ed25519 key that signs every trial manifest")
    ch.add_argument("--json", action="store_true")
    _add_guard_flags(ch)
    ch.set_defaults(func=cmd_chaos)

    bn = sub.add_parser("bench", help="run the reproducible systems benchmark")
    bn.add_argument("--suite", action="append", choices=["all", "overhead", "fidelity",
                                                          "breakers", "chaos"],
                    help="suite to run (repeatable; default all)")
    bn.add_argument("--framework", action="append", choices=["mcp", "langgraph",
                                                              "openai_agents"],
                    help="framework adapter (repeatable; default all three)")
    bn.add_argument("--workload", action="append",
                    choices=["w1_retrieval", "w2_refund", "w3_parallel"])
    bn.add_argument("--overhead-trials", type=int, default=50)
    bn.add_argument("--warmup", type=int, default=3)
    bn.add_argument("--fidelity-runs", type=int, default=20)
    bn.add_argument("--chaos-trials", type=int, default=20)
    bn.add_argument("--bootstrap", type=int, default=2000)
    bn.add_argument("--seed", type=int, default=0)
    bn.add_argument("--no-sign", action="store_true", help="skip the signed overhead arm")
    bn.add_argument("--quick", action="store_true",
                    help="small trial counts for a smoke run (5/2/2/2)")
    bn.add_argument("--out", help="directory for results.json and summary.md")
    bn.add_argument("--json", action="store_true", help="print the headline as JSON")
    bn.set_defaults(func=cmd_bench)

    ri = sub.add_parser("reindex", help="rebuild the derived index.sqlite")
    ri.add_argument("bundle")
    ri.set_defaults(func=cmd_reindex)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func: Handler | None = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return EXIT_OK
    try:
        return func(args)
    except (
        CliError,
        BundleError,
        CanonicalizationError,
        signing.SigningUnavailableError,
        FileExistsError,
        FileNotFoundError,
        NotReplayableError,
        ValueError,
        RuntimeError,
    ) as exc:
        print(f"merkletape: error: {exc}", file=sys.stderr)
        return EXIT_USAGE


__all__ = ["build_parser", "main"]
