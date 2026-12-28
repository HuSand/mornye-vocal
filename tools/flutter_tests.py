#!/usr/bin/env python3
"""Runs the Flutter tests and fails on every failure that is not in the known list.

  python3 tools/flutter_tests.py [--shard 1/4]

The official version has failing tests of its own. .github/known-test-failures.txt names them, so
that a new failure still stands out. They run all the same: a known test that fails is a warning,
and one that passes is reported so its line can be deleted.

Some official tests depend on timing and fail now and then on a busy machine. So a file with a new
failure runs once more, alone. What passes then is a warning, what fails again fails the run.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KNOWN = Path('.github') / 'known-test-failures.txt'
NOT_LOADED = 'the file does not load'
# More files than this are no accident of timing.
MOST_REPEATED = 3


def read_known(text):
    lines = (line.strip() for line in text.splitlines())
    return {line for line in lines if line and not line.startswith('#')}


def shard(files, index, total):
    """Spreads the files by size, so that every part takes about as long."""
    parts = [[0, []] for _ in range(total)]
    for size, name in sorted(files, key=lambda file: (-file[0], file[1])):
        part = min(parts, key=lambda part: part[0])
        part[0] += size
        part[1].append(name)
    return sorted(parts[index - 1][1])


def read_results(lines):
    """Returns {'test/file.dart: name': passed}, the files that ran and whether the run ended."""
    paths, names, results, ended = {}, {}, {}, False
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get('type')
        if kind == 'suite':
            path = event['suite']['path'].replace('\\', '/')
            paths[event['suite']['id']] = path[path.rfind('/test/') + 1:]
        elif kind == 'testStart':
            test = event['test']
            name = test['name']
            if name.startswith('loading ') and test.get('line') is None:
                name = NOT_LOADED
            names[test['id']] = f"{paths[test['suiteID']]}: {name}"
        elif kind == 'testDone':
            name = names[event['testID']]
            if event['result'] != 'success':
                results[name] = False
            elif not event.get('hidden') and not event.get('skipped'):
                results.setdefault(name, True)
        elif kind == 'done':
            ended = True
    return results, set(paths.values()), ended


def judge(results, ran, ended, exit_code, files, known):
    """Returns the problems that fail the run, the known failures and the known tests that pass."""
    failed = {name for name, passed in results.items() if not passed}
    problems = [f'New failure: {name}' for name in sorted(failed - known)]
    if not ended:
        problems.append('The test run stopped before its end.')
    problems += [f'Did not run: {name}' for name in sorted(set(files) - ran)]
    if exit_code and not failed:
        problems.append(f'flutter test ended with code {exit_code}, but names no failed test.')
    passing = sorted(name for name in known if results.get(name))
    return problems, sorted(failed & known), passing


def to_repeat(results, ended, known):
    """Returns the files with a new failure, or none when the run stopped early or too many failed."""
    files = {name.split(': ')[0] for name, passed in results.items() if not passed and name not in known}
    return sorted(files) if ended and len(files) <= MOST_REPEATED else []


def passed_alone(results, file, again, known):
    """Returns the new failures of a file when its second run, given like judge's arguments, clears all of them."""
    failed = {name for name, passed in results.items()
              if not passed and name not in known and name.split(': ')[0] == file}
    second, ran, ended, exit_code = again
    problems = judge(second, ran, ended, exit_code, [file], known)[0]
    unloaded = f'{file}: {NOT_LOADED}'
    cleared = all(any(second.values()) if name == unloaded else second.get(name) for name in failed)
    return failed if cleared and not problems else set()


def run(files):
    """Runs the files and returns their results, the files that ran, whether the run ended and the exit code."""
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / 'report.json'
        code = subprocess.run(['flutter', 'test', f'--file-reporter=json:{report}', *files], cwd=ROOT).returncode
        lines = report.read_text(encoding='utf-8').splitlines() if report.exists() else []
    return *read_results(lines), code


def annotate(level, title, text):
    if os.environ.get('GITHUB_ACTIONS'):
        text = text.replace('%', '%25').replace('\n', '%0A')
        print(f'::{level} title={title}::{text}')
    else:
        print(f'{title}: {text}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--shard', default='1/1', help='which part to run, for example 1/4')
    index, total = map(int, parser.parse_args().shard.split('/'))
    if not 1 <= index <= total:
        parser.error('the part must lie between 1 and the number of parts')

    every = [(path.stat().st_size, path.relative_to(ROOT).as_posix())
             for path in (ROOT / 'test').rglob('*_test.dart')]
    files = shard(every, index, total)
    known = read_known((ROOT / KNOWN).read_text(encoding='utf-8'))
    results, ran, ended, code = run(files)
    unsteady = set()
    for file in to_repeat(results, ended, known):
        print(f'\nNew failure in {file}, running it once more, alone', flush=True)
        unsteady |= passed_alone(results, file, run([file]), known)
    results.update(dict.fromkeys(unsteady, True))
    # The exit code belongs to the failures that are cleared now.
    code = 0 if unsteady else code
    problems, still_failing, passing = judge(results, ran, ended, code, files, known)
    passed = sum(results.values())
    print(f'\n{passed} passed, {len(problems)} new problems, {len(still_failing)} known failures')
    for name in sorted(name for name in known if name.split(': ')[0] not in {file for _, file in every}):
        annotate('notice', 'Known failure without a file, delete its line', name)
    if passing:
        annotate('notice', 'Known failures that pass here', '\n'.join(passing))
    if still_failing:
        annotate('warning', f'{len(still_failing)} known failures of the official version', '\n'.join(still_failing))
    if unsteady:
        annotate('warning', f'{len(unsteady)} tests passed only when repeated', '\n'.join(sorted(unsteady)))
    for problem in problems:
        annotate('error', 'Flutter tests', problem)

    if summary := os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(summary, 'a', encoding='utf-8') as out:
            out.write(f'### Flutter tests {index}/{total}\n\n{passed} passed\n')
            for title, items in (('New problems', problems), ('Passed only when repeated', sorted(unsteady)),
                                 ('Known failures of the official version', still_failing),
                                 ('Known failures that pass here', passing)):
                if items:
                    out.write(f'\n**{title}: {len(items)}**\n\n' + ''.join(f'- `{item}`\n' for item in items))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
