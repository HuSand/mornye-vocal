#!/usr/bin/env bash
# Signs an APK with the release key and checks the result. Used by release.yml.
#   SIGNING_KEYSTORE=<base64 of the keystore> SIGNING_PASSWORD=<password> tools/sign_apk.sh in.apk out.apk
set -euo pipefail

# Fingerprint of the release certificate (not a secret). An APK signed with another key cannot update an installed app.
cert=c7aef206d2015297654204c6e32a9152e8cefe2092e63f03de4f0d509d7c8f30

: "${SIGNING_KEYSTORE:?Missing SIGNING_KEYSTORE}" "${SIGNING_PASSWORD:?Missing SIGNING_PASSWORD}"
export SIGNING_PASSWORD
in=$1 out=$2
apksigner="$ANDROID_HOME/build-tools/$(ls "$ANDROID_HOME/build-tools" | sort -V | tail -1)/apksigner"

umask 077
key=$(mktemp -d)
trap 'rm -rf "$key"' EXIT
printf %s "$SIGNING_KEYSTORE" | base64 --decode > "$key/release.keystore"

mkdir -p "$(dirname "$out")"
"$apksigner" sign --ks "$key/release.keystore" --ks-key-alias androiddebugkey \
  --ks-pass env:SIGNING_PASSWORD --key-pass env:SIGNING_PASSWORD --v4-signing-enabled false --out "$out" "$in"

report=$("$apksigner" verify --print-certs "$out")
echo "$report"
if ! grep -q "SHA-256 digest: $cert" <<< "$report"; then
  echo "::error title=Wrong signing key::The APK is not signed with the release certificate" >&2
  rm -f "$out"
  exit 1
fi
