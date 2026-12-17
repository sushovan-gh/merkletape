"""Command-line entry point (stdlib argparse, no extra dependency).

Exit codes: 0 success / valid, 1 verification failure or divergence, 2 usage or input error.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from typing import Any

from merkletape._version import __version__
from merkletape.core import signing
from merkletape.core.canonical import CanonicalizationError
from merkletape.core.store.bundle import BundleError, DirBundle, open_bundle, pack, unpack
from merkletape.core.store.index import reindex
from merkletape.core.verify import load_events, verify_run_full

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
        ValueError,
    ) as exc:
        print(f"merkletape: error: {exc}", file=sys.stderr)
        return EXIT_USAGE


__all__ = ["build_parser", "main"]
