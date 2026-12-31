"""python -m unittest discover -s tools -p test_release.py"""
import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import release


class ReleaseTest(unittest.TestCase):
    """Runs the script on a small repository of its own."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for patch in (mock.patch.object(release, 'ROOT', self.root), mock.patch.dict(os.environ)):
            patch.start()
            self.addCleanup(patch.stop)
        for name in ('GITHUB_REF_TYPE', 'GITHUB_REF_NAME', 'GITHUB_REPOSITORY', 'GITHUB_SERVER_URL'):
            os.environ.pop(name, None)
        self.git('init', '-q')
        self.commit('1.0.0-vocal.1', '1.0.0+7')
        self.git('tag', 'v1.0.0-vocal.1')
        self.git('tag', 'v9.9.9')  # an official tag

    def git(self, *args):
        subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com', '-c', 'commit.gpgsign=false', '-c', 'tag.gpgsign=false', *args], cwd=self.root, check=True, capture_output=True)

    def commit(self, version, pubspec, changelog=None):
        (self.root / 'pubspec.yaml').write_text(f'name: x\nversion: {pubspec}\n', encoding='utf-8')
        log = f'# Changelog\n\n## {version} - 2026-01-01\n\n- Something new.\n\n## 0.1.0-vocal.1 - 2025-01-01\n\n- Old.\n' if changelog is None else changelog
        (self.root / 'CHANGELOG.md').write_text(log, encoding='utf-8')
        self.git('add', '.')
        self.git('commit', '-q', '--allow-empty', '-m', version)

    def run_command(self, command):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                command()
            except SystemExit:
                return 'STOP ' + err.getvalue()
        return out.getvalue()

    def test_second_release_on_the_same_official_version_passes(self):
        self.commit('1.0.0-vocal.2', '1.0.0+7')
        self.assertEqual(self.run_command(release.check), '')
        self.assertEqual(self.run_command(release.tag), 'version=v1.0.0-vocal.2\n')

    def test_ten_comes_after_nine(self):
        self.git('tag', 'v1.0.0-vocal.9')
        self.commit('1.0.0-vocal.10', '1.0.0+7')
        self.assertEqual(self.run_command(release.tag), 'version=v1.0.0-vocal.10\n')

    def test_new_official_version_needs_its_own_section(self):
        self.commit('1.0.0-vocal.2', '1.1.0+8')
        self.assertIn('needs a section "## 1.1.0-vocal.1', self.run_command(release.check))
        self.commit('1.1.0-vocal.1', '1.1.0+8')
        self.assertEqual(self.run_command(release.check), '')

    def test_changes_after_a_release_pass_ci_but_cannot_be_released_again(self):
        self.commit('1.0.0-vocal.1', '1.0.0+7')
        self.assertEqual(self.run_command(release.check), '')
        self.assertIn('already tagged on another commit', self.run_command(release.tag))

    def test_a_failed_release_can_run_again_on_its_tag(self):
        os.environ.update(GITHUB_REF_TYPE='tag', GITHUB_REF_NAME='v1.0.0-vocal.1')
        self.assertEqual(self.run_command(release.tag), 'version=v1.0.0-vocal.1\n')

    def test_tag_must_match_the_version(self):
        os.environ.update(GITHUB_REF_TYPE='tag', GITHUB_REF_NAME='v1.0.0-vocal.3')
        self.assertIn('does not match version 1.0.0-vocal.1', self.run_command(release.tag))

    def test_missing_changelog_stops(self):
        for log in ('# Changelog\n', '# Changelog\n\n## 1.0.0 - 2026-01-01\n\n- Official.\n', '# Changelog\n\n## 1.0.0-vocal.2 - 2026-01-01\n'):
            self.commit('x', '1.0.0+7', changelog=log)
            self.assertIn('CHANGELOG.md must start with a section', self.run_command(release.check))

    def test_build_number_must_not_fall(self):
        self.commit('1.1.0-vocal.1', '1.1.0+6')
        self.assertIn('must be at least 7', self.run_command(release.check))

    def test_older_version_stops(self):
        self.commit('0.9.0-vocal.1', '0.9.0+8')
        self.assertIn('older than the last release', self.run_command(release.check))

    def test_notes(self):
        self.commit('1.1.0-vocal.1', '1.1.0+8')
        text = self.run_command(release.notes)
        for part in ('- Something new.', '[Mornye 1.1.0]', 'compare/v1.0.0-vocal.1...v1.1.0-vocal.1', 'mornye-v1.1.0-vocal.1-arm64.apk',
                     'mornye-v1.1.0-vocal.1-windows-x64.zip'):
            self.assertIn(part, text)
        self.assertNotIn('- Old.', text)


if __name__ == '__main__':
    unittest.main()
