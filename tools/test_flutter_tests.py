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

    def repeat(self, first, second, code=0, known=()):
        results = flutter_tests.read_results(first)[0]
        return flutter_tests.passed_alone(results, FILE, (*flutter_tests.read_results(second), code), set(known))

    def test_a_failure_that_passes_alone_is_cleared(self):
        first = report(('works', BAD), ('works too', OK))
        self.assertEqual(self.repeat(first, report(('works', OK), ('works too', OK))), {f'{FILE}: works'})

    def test_a_failure_that_fails_again_is_not(self):
        self.assertFalse(self.repeat(report(('works', BAD)), report(('works', BAD)), 1))

    def test_another_failure_in_the_second_run_clears_nothing(self):
        first = report(('works', BAD), ('works too', OK))
        self.assertFalse(self.repeat(first, report(('works', OK), ('works too', BAD)), 1))

    def test_a_known_failure_in_the_second_run_does_not_matter(self):
        first = report(('works', BAD), ('works too', BAD))
        second = report(('works', OK), ('works too', BAD))
        self.assertEqual(self.repeat(first, second, 1, [f'{FILE}: works too']), {f'{FILE}: works'})

    def test_a_failure_the_second_run_skips_or_lacks_is_not_cleared(self):
        first = report(('works', BAD))
        self.assertFalse(self.repeat(first, report(('works', {**OK, 'skipped': True}))))
        self.assertFalse(self.repeat(first, report(('works too', OK))))

    def test_a_second_run_that_stops_early_clears_nothing(self):
        self.assertFalse(self.repeat(report(('works', BAD)), report(('works', OK), ended=False)))
        self.assertFalse(self.repeat(report(('works', BAD)), [], 1))

    def test_a_file_that_loads_the_second_time_is_cleared(self):
        first = report(('loading /work/app/test/a_test.dart', {'result': 'error'}))
        self.assertEqual(self.repeat(first, report(('works', OK))), {f'{FILE}: the file does not load'})
        self.assertFalse(self.repeat(first, first, 1))

    def test_only_a_few_files_with_new_failures_are_repeated(self):
        def failed(count):
            return {f'test/{number}_test.dart: works': False for number in range(count)}
        most = flutter_tests.MOST_REPEATED
        self.assertEqual(flutter_tests.to_repeat({**failed(1), f'{FILE}: works': True}, True, set()), ['test/0_test.dart'])
        self.assertEqual(len(flutter_tests.to_repeat(failed(most), True, set())), most)
        self.assertEqual(flutter_tests.to_repeat(failed(most + 1), True, set()), [])
        self.assertEqual(flutter_tests.to_repeat(failed(1), False, set()), [])
        self.assertEqual(flutter_tests.to_repeat(failed(1), True, set(failed(1))), [])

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
