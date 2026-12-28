"""python -m unittest discover -s tools -p test_flutter_tests.py"""
import json
import unittest

import flutter_tests

FILE = 'test/a_test.dart'


def report(*tests, ended=True, path='/work/app/test/a_test.dart'):
    events = [{'type': 'suite', 'suite': {'id': 0, 'path': path}}]
    for number, (name, done) in enumerate(tests, 1):
        line = None if name.startswith('loading ') else 5
        events.append({'type': 'testStart', 'test': {'id': number, 'name': name, 'suiteID': 0, 'line': line}})
        events.append({'type': 'testDone', 'testID': number, 'hidden': False, 'skipped': False, **done})
    if ended:
        events.append({'type': 'done', 'success': True})
    return ['', '[{"event":"test.startedProcess"}]', *map(json.dumps, events)]


def judge(lines, code=0, files=(FILE,), known=()):
    return flutter_tests.judge(*flutter_tests.read_results(lines), code, files, set(known))


OK, BAD = {'result': 'success'}, {'result': 'failure'}


class FlutterTestsTest(unittest.TestCase):
    def test_all_pass(self):
        self.assertEqual(judge(report(('works', OK))), ([], [], []))

    def test_a_new_failure_fails_the_run(self):
        self.assertEqual(judge(report(('works', BAD)), 1)[0], [f'New failure: {FILE}: works'])

    def test_an_error_counts_as_a_failure(self):
        self.assertTrue(judge(report(('works', {'result': 'error'})), 1)[0])

    def test_a_known_failure_does_not(self):
        self.assertEqual(judge(report(('works', BAD)), 1, known=[f'{FILE}: works']), ([], [f'{FILE}: works'], []))

    def test_a_known_failure_does_not_hide_a_new_one(self):
        problems = judge(report(('works', BAD), ('works too', BAD)), 1, known=[f'{FILE}: works'])[0]
        self.assertEqual(problems, [f'New failure: {FILE}: works too'])

    def test_a_known_failure_that_passes_is_reported(self):
        self.assertEqual(judge(report(('works', OK)), known=[f'{FILE}: works']), ([], [], [f'{FILE}: works']))

    def test_a_skipped_test_does_not_count_as_passing(self):
        lines = report(('works', {**OK, 'skipped': True}))
        self.assertEqual(judge(lines, known=[f'{FILE}: works']), ([], [], []))

    def test_a_file_that_does_not_load_fails_the_run(self):
        lines = report(('loading /work/app/test/a_test.dart', {'result': 'error'}))
        self.assertEqual(judge(lines, 1)[0], [f'New failure: {FILE}: the file does not load'])

    def test_a_run_that_stops_early_fails(self):
        self.assertTrue(judge(report(('works', OK), ended=False))[0])

    def test_no_report_fails(self):
        self.assertTrue(judge([], 1)[0])

    def test_a_file_that_did_not_run_fails(self):
        self.assertEqual(judge(report(('works', OK)), files=(FILE, 'test/b_test.dart'))[0],
                         ['Did not run: test/b_test.dart'])

    def test_an_unexplained_exit_code_fails(self):
        self.assertTrue(judge(report(('works', OK)), 1)[0])

    def test_windows_paths(self):
        self.assertEqual(judge(report(('works', OK), path='C:\\app\\test\\a_test.dart')), ([], [], []))

    def test_every_file_is_in_one_shard(self):
        files = [(number * 7 % 50, f'test/{number}_test.dart') for number in range(101)]
        parts = [flutter_tests.shard(files, index, 4) for index in range(1, 5)]
        self.assertEqual(sorted(sum(parts, [])), sorted(name for _, name in files))

    def test_the_list(self):
        known = flutter_tests.read_known((flutter_tests.ROOT / flutter_tests.KNOWN).read_text(encoding='utf-8'))
        self.assertTrue(known)
        for name in known:
            file = name.split(': ')[0]
            self.assertTrue((flutter_tests.ROOT / file).is_file(), name)
            self.assertNotIn('vocal', file, 'our own tests must pass')


if __name__ == '__main__':
    unittest.main()
