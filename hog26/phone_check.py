"""USB + APK preflight helper for the Redmi 12 5G before a live Null's Royale match.

Checks, in order:

1. ``adb devices -l`` — the Redmi (serial from $ANDROID_SERIAL, or any attached device) must be present and
   authorized (``device``, not ``unauthorized``/``offline``).
2. Installed Null's Royale package(s) — package name, ``versionName``/``versionCode``, and
   whether rb-build supports that version (16.635.1 / 15.535.13).
3. ``artifacts/nulls-royalebot.apk`` (if it exists) — its package name (heuristic AXML string
   scan; use ``aapt dump badging`` for certainty) compared against what is installed, and the
   exact ``adb install`` command, with an ``INSTALL_FAILED_UPDATE_INCOMPATIBLE`` warning when
   the prepared APK is signed with a different key than the installed Null's Royale (rb-build
   re-signs, so this is the expected case).

Run from the repository root::

    .venv/bin/python -m hog26.phone_check
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

DEFAULT_ADB = Path.home() / "Library/Android/platform-tools/adb"
EXPECTED_SERIAL = os.environ.get("ANDROID_SERIAL", "")  # empty = accept any attached device
EXPECTED_MODEL = os.environ.get("EXPECTED_MODEL", "")
RB_BUILD_SUPPORTED = {"16.635.1", "15.535.13"}
APK_PATH = Path("artifacts/nulls-royalebot.apk")
PKG_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]*(?:\.[a-zA-Z][a-zA-Z0-9_]*)+$")


def find_adb() -> str:
    override = os.environ.get("ROYALEBOT_ADB") or os.environ.get("ROYALEBOT_ADB_PATH")
    if override and Path(override).is_file():
        return override
    if DEFAULT_ADB.is_file():
        return str(DEFAULT_ADB)
    found = subprocess.run(["which", "adb"], capture_output=True, text=True).stdout.strip()
    if found:
        return found
    print("adb not found. Set ROYALEBOT_ADB or install Android platform-tools.", file=sys.stderr)
    raise SystemExit(2)


def adb(adb_path: str, *args: str, timeout: int = 30) -> str:
    result = subprocess.run([adb_path, *args], capture_output=True, text=True, timeout=timeout)
    return (result.stdout + result.stderr).strip()


def check_device(adb_path: str, serial: str) -> bool:
    print(f"== adb devices ==")
    out = adb(adb_path, "devices", "-l")
    print(out)
    lines = [l.split() for l in out.splitlines()[1:] if l.strip()]
    match = next((l for l in lines if l and l[0] == serial), None)
    if match is None:
        if lines:
            print(f"FAIL: {serial} not attached. Attached: {[l[0] for l in lines]}", file=sys.stderr)
        else:
            print(
                "FAIL: no devices. Enable USB debugging on the Redmi "
                "(Settings > Additional settings > Developer options), set USB mode to "
                "File Transfer, and accept the RSA prompt on the phone.",
                file=sys.stderr,
            )
        return False
    state = match[1] if len(match) > 1 else "?"
    if state != "device":
        print(f"FAIL: {serial} is '{state}'. "
              + ("Revoke USB debugging authorizations and re-accept the prompt."
                 if state == "unauthorized" else "Re-plug the USB cable."), file=sys.stderr)
        return False
    model = adb(adb_path, "-s", serial, "shell", "getprop", "ro.product.model")
    android = adb(adb_path, "-s", serial, "shell", "getprop", "ro.build.version.release")
    print(f"OK: {serial} authorized ({model}, Android {android}).")
    return True


def check_nulls_packages(adb_path: str, serial: str) -> list[str]:
    print(f"\n== installed Null's Royale packages ==")
    listing = adb(adb_path, "-s", serial, "shell", "pm", "list", "packages")
    nulls = [l.removeprefix("package:") for l in listing.splitlines()
             if "null" in l.lower() or "royale" in l.lower()]
    if not nulls:
        print("FAIL: no Null's Royale package found. Install it from nulls.gg first.", file=sys.stderr)
        return []
    installed: list[str] = []
    for pkg in nulls:
        dump = adb(adb_path, "-s", serial, "shell", "dumpsys", "package", pkg)
        name_m = re.search(r"versionName=(\S+)", dump)
        code_m = re.search(r"versionCode=(\d+)", dump)
        name = name_m.group(1) if name_m else "?"
        code = code_m.group(1) if code_m else "?"
        if pkg == "com.supercell.clashroyale":
            print(f"INFO: {pkg} versionName={name} versionCode={code}  <- official game; RoyaleBot refuses it")
        elif pkg.startswith("nullsroyale"):
            installed.append(pkg)
            if name in RB_BUILD_SUPPORTED:
                print(f"OK: {pkg} versionName={name} versionCode={code} — rb-build supports it.  <- Null's Royale")
            else:
                print(f"WARN: {pkg} versionName={name} — rb-build supports {sorted(RB_BUILD_SUPPORTED)} "
                      f"only. Update Null's Royale or wait for a newer rb-build.  <- Null's Royale")
        else:
            print(f"INFO: {pkg} versionName={name} versionCode={code}")
    return installed


def apk_package_names(apk: Path) -> list[str]:
    """Heuristic: plausible package-name strings from the binary manifest's string pool."""
    try:
        with zipfile.ZipFile(apk) as zf:
            data = zf.read("AndroidManifest.xml")
    except (OSError, KeyError, zipfile.BadZipFile) as e:
        print(f"cannot read {apk}: {e}", file=sys.stderr)
        return []
    strings: list[str] = []
    # UTF-16LE and UTF-8 runs in the AXML string pool.
    for encoding in ("utf-16-le", "utf-8"):
        try:
            text = data.decode(encoding, errors="ignore")
        except LookupError:
            continue
        strings += re.findall(r"[a-zA-Z][a-zA-Z0-9_]*(?:\.[a-zA-Z0-9_]+){1,4}", text)
    seen: list[str] = []
    for s in strings:
        if PKG_RE.match(s) and s not in seen and not s.endswith((".RECEIVE", ".SEND", ".DATA")):
            seen.append(s)
    return seen


def check_apk(adb_path: str, serial: str, installed: list[str]) -> None:
    print(f"\n== prepared APK ({APK_PATH}) ==")
    if not APK_PATH.is_file():
        print("not present yet. One-time, on a Windows machine:")
        print("  1. rb-build.exe check nulls-royale.apk")
        print("  2. rb-build.exe build nulls-royale.apk --out nulls-royalebot.apk")
        print(f"  3. copy it to {APK_PATH} on this Mac, then re-run this check.")
        return
    candidates = apk_package_names(APK_PATH)
    print(f"package-name candidates in the APK manifest (heuristic): {candidates[:6] or 'none found'}")
    for pkg in installed:
        if pkg in candidates:
            print(f"\nThe prepared APK shares the installed package '{pkg}'. rb-build re-signs the "
                  "APK, so the signature will differ from the installed one:")
            print(f"  adb install -r {APK_PATH}   -> likely INSTALL_FAILED_UPDATE_INCOMPATIBLE")
            print(f"Exact safe sequence (WARNING: uninstall wipes game data; sign in to Nulls again):")
            print(f"  {adb_path} -s {serial} uninstall {pkg}")
            print(f"  {adb_path} -s {serial} install {APK_PATH}")
            return
    print("\nThe prepared APK's package differs from the installed Null's Royale package(s) — "
          "they can coexist. Install with:")
    print(f"  {adb_path} -s {serial} install {APK_PATH}")


def main() -> int:
    parser = argparse.ArgumentParser(prog="phone_check", description="USB + APK preflight for Null's Royale live play.")
    parser.add_argument("--serial", default=EXPECTED_SERIAL, help=f"device serial (default: {EXPECTED_SERIAL})")
    args = parser.parse_args()

    adb_path = find_adb()
    print(f"adb: {adb_path}\n")
    if not check_device(adb_path, args.serial):
        return 1
    installed = check_nulls_packages(adb_path, args.serial)
    check_apk(adb_path, args.serial, installed)
    print("\npreflight done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())