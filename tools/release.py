"""Release helper for GitHub Actions. The newest section of CHANGELOG.md names the version, 5.6.1-vocal.1: our first release
on the official 5.6.1, which must be the version in pubspec.yaml.

  python tools/release.py check   CI: the newest version must be ready to release
  python tools/release.py tag     Release: the tag to release, as version=v5.6.1-vocal.1; stops when it does not fit this commit
  python tools/release.py notes   Release: the text of the GitHub release
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION = r'\d+\.\d+\.\d+-vocal\.\d+'
OFFICIAL = 'https://github.com/mornyeapp/Mornye/releases/tag/v'


def git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, check=True, capture_output=True, text=True, encoding='utf-8').stdout


def stop(message):
    print(f'::error title=Release::{message}', file=sys.stderr)
    sys.exit(1)


def official(pubspec):
    """The official version and build number we are based on."""
    m = re.search(r'^version:\s*(\d+\.\d+\.\d+)\+(\d+)\s*$', pubspec, re.M)
    if not m:
        stop('pubspec.yaml needs a version such as 5.6.1+185')
    return m[1], int(m[2])


def newest():
    """Version and changes of the newest section in CHANGELOG.md."""
    text = (ROOT / 'CHANGELOG.md').read_text(encoding='utf-8')
    m = re.search(r'^## (.*?)$\n(.*?)(?=^## |\Z)', text, re.M | re.S)
    head = m and re.fullmatch(rf'({VERSION}) - \d{{4}}-\d\d-\d\d', m[1].strip())
    if not head or not m[2].strip():
        stop('CHANGELOG.md must start with a section "## 5.6.1-vocal.1 - YYYY-MM-DD" with the changes')
    return head[1], m[2].strip()


def key(version):
    return tuple(int(n) for n in re.findall(r'\d+', version))


def released():
    """Our versions that already have a tag, oldest first. Official tags do not count."""
    return sorted((t[1:] for t in git('tag', '--list', 'v*').split() if re.fullmatch(f'v{VERSION}', t)), key=key)


def check():
    """Stops unless the newest version is already released or can be released from here."""
    version, _ = newest()
    base, code = official((ROOT / 'pubspec.yaml').read_text(encoding='utf-8'))
    if version.split('-')[0] != base:
        stop(f'pubspec.yaml is on the official {base}, so CHANGELOG.md needs a section "## {base}-vocal.1 - YYYY-MM-DD"')
    tags = [t for t in released() if t != version]
    if tags:
        if key(version) < key(tags[-1]):
            stop(f'Version {version} is older than the last release, {tags[-1]}')
        _, last_code = official(git('show', f'v{tags[-1]}:pubspec.yaml'))
        if code < last_code:
            stop(f'The number after + in pubspec.yaml must be at least {last_code}, or phones refuse the update')


def tag():
    version, _ = newest()
    name = f'v{version}'
    if os.environ.get('GITHUB_REF_TYPE') == 'tag' and os.environ['GITHUB_REF_NAME'] != name:
        stop(f"Tag {os.environ['GITHUB_REF_NAME']} does not match version {version} in CHANGELOG.md")
    if version in released() and git('rev-list', '-n', '1', name) != git('rev-parse', 'HEAD'):
        stop(f'{name} is already tagged on another commit. Add a newer version to CHANGELOG.md')
    check()
    print(f'version={name}')


def notes():
    version, changes = newest()
    base = version.split('-')[0]
    older = [t for t in released() if key(t) < key(version)]
    repo = f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{os.environ.get('GITHUB_REPOSITORY', 'HuSand/mornye-vocal')}"
    print(f"## What's New\n\n{changes}\n\nIncludes everything in the official [Mornye {base}]({OFFICIAL}{base}).\n")
    if older:
        print(f'**Full Changelog**: [v{older[-1]}...v{version}]({repo}/compare/v{older[-1]}...v{version})\n')
    print(f'''---

### Downloads

- **Android 7 and newer (arm64)**: `mornye-v{version}-arm64.apk`
- **Windows, 64-bit Intel and AMD**: `mornye-v{version}-windows-x64.zip`
- `SHA256SUMS.txt` holds their checksums

### Installation

- **Android**: open the APK on the phone. It installs over an older version of this app and keeps the data.
- **Windows**: unpack the zip and start `mornye.exe` in it. There is no installer. The app is not signed, so Windows may warn about an unknown publisher. For an update, close the app and unpack the new version into a new folder; settings and data are stored elsewhere and stay.

The official Mornye stays untouched next to it.''')


if __name__ == '__main__':
    command = {'check': check, 'tag': tag, 'notes': notes}.get(sys.argv[1] if len(sys.argv) == 2 else '')
    if not command:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding='utf-8')
    command()
