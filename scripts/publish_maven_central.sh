#!/usr/bin/env bash
# Validate and upload a signed LMFlow Android Maven Central Portal bundle zip.
#
# Prerequisites:
#   1. Build with PGP signing enabled:
#      ORG_GRADLE_PROJECT_signingInMemoryKey="..." \
#      ORG_GRADLE_PROJECT_signingInMemoryKeyPassword="..." \
#      ./scripts/build_android_aar.sh --version 0.10.0
#   2. Export Sonatype Central Portal user token credentials:
#      export MAVEN_CENTRAL_USERNAME="..."
#      export MAVEN_CENTRAL_PASSWORD="..."
#   3. Run:
#      ./scripts/publish_maven_central.sh dist/android/lmflow-android-v0.10.0-maven.zip
#      (add --dry-run to validate bundle layout and signatures without uploading)
set -euo pipefail

BUNDLE=""
PUBLISHING_TYPE="AUTOMATIC"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --publishing-type) PUBLISHING_TYPE="$2"; shift 2 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    -*) echo "Unknown argument: $1" >&2; exit 2 ;;
    *) BUNDLE="$1"; shift ;;
  esac
done

if [[ -z "$BUNDLE" || ! -f "$BUNDLE" ]]; then
  echo "ERROR: Maven bundle zip not found: '${BUNDLE}'" >&2
  exit 2
fi

python3 - "$BUNDLE" <<'PY'
import sys, zipfile

bundle = sys.argv[1]
with zipfile.ZipFile(bundle) as zf:
    names = sorted(zf.namelist())

required_suffixes = (".aar", ".pom", "-sources.jar", "-javadoc.jar")
artifacts = [n for n in names if n.endswith(required_suffixes)]
missing_kinds = [s for s in required_suffixes if not any(a.endswith(s) for a in artifacts)]
if missing_kinds:
    raise SystemExit(f"ERROR: Maven Central bundle missing required artifact types: {missing_kinds}")

missing_meta = []
for art in artifacts:
    for ext in (".asc", ".md5", ".sha1"):
        if (art + ext) not in names:
            missing_meta.append(art + ext)
if missing_meta:
    raise SystemExit(
        "ERROR: Maven Central bundle is missing required signature/checksum files "
        f"(pass ORG_GRADLE_PROJECT_signingInMemoryKey when building): {missing_meta}"
    )

print(f"Verified Maven Central bundle {bundle}: {len(artifacts)} signed artifacts ({len(names)} entries)")
PY

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "==> Dry run complete; skipping upload."
  exit 0
fi

: "${MAVEN_CENTRAL_USERNAME:?Set MAVEN_CENTRAL_USERNAME to your Sonatype Central Portal token username}"
: "${MAVEN_CENTRAL_PASSWORD:?Set MAVEN_CENTRAL_PASSWORD to your Sonatype Central Portal token password}"

AUTH_B64="$(printf '%s:%s' "$MAVEN_CENTRAL_USERNAME" "$MAVEN_CENTRAL_PASSWORD" | base64 | tr -d '\n')"
DEPLOY_NAME="$(basename "$BUNDLE" .zip)"
ENDPOINT="https://central.sonatype.com/api/v1/publisher/upload?name=${DEPLOY_NAME}&publishingType=${PUBLISHING_TYPE}"

echo "==> Uploading ${BUNDLE} to Sonatype Central Portal (${PUBLISHING_TYPE})..."
DEPLOYMENT_ID="$(curl -fsSL -X POST "$ENDPOINT" \
  -H "Authorization: Bearer ${AUTH_B64}" \
  -F "bundle=@${BUNDLE}")"
echo "==> Uploaded Maven Central deployment ID: ${DEPLOYMENT_ID}"
