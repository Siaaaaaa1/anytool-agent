"""Offline checks for the curated task contracts, using invented records."""

from copy import deepcopy
import unittest

from runtime.anytool.outcomes import fingerprints, matches, request_evidence


def outcomes(changes, answer=None, reads=()):
    state = fingerprints(changes)
    rules = {"critical_changes": state, "answer": answer}
    result = dict(verified_state=deepcopy(state), answer=answer, task_completed=True, reads=list(reads))
    return rules, result


class CuratedTests(unittest.TestCase):
    def test_answer_requires_supporting_reads_without_environment_edits(self):
        rules, actual = outcomes({}, 7, ["/a/notes", "/b/transactions"])
        rules["read_groups"] = [["/a/notes", "/a/notes/{}"], ["/b/transactions"]]
        self.assertTrue(matches(rules, actual))
        self.assertFalse(matches(rules, dict(actual, reads=["/a/notes"])))
        self.assertFalse(matches(rules, dict(actual, reads=[])))
        self.assertFalse(matches(rules, dict(actual, answer=True)))
        self.assertFalse(matches(rules, dict(actual, answer=7.001)))
        self.assertFalse(matches(rules, dict(actual, task_completed=False)))
        self.assertFalse(matches(rules, dict(actual, verified_state={"extra": {}})))
        self.assertFalse(matches(rules, dict(actual, error="missing state")))

    def test_mixed_goals_and_unexpected_writes(self):
        changes = {"app.Item": {"updated": [{"id": 5, "value": 11}]}}
        rules, actual = outcomes(changes, 1, ["/app/items"])
        rules["read_groups"] = [["/app/items"]]
        self.assertTrue(matches(rules, actual))
        self.assertFalse(matches(rules, dict(actual, answer=None)))
        self.assertFalse(matches(rules, dict(actual, answer=True)))
        self.assertFalse(matches(rules, dict(actual, verified_state={})))
        for extra in ({"added": [{"id": 7}]}, {"removed": [{"id": 9}]}):
            modified = deepcopy(changes)
            modified["app.Item"].update(extra)
            self.assertFalse(matches(rules, dict(actual, verified_state=fingerprints(modified))))
        changes["app.Item"]["updated"][0]["id"] = 6
        self.assertFalse(matches(rules, dict(actual, verified_state=fingerprints(changes))))

    def test_added_records_preserve_multiplicity_and_foreign_keys(self):
        def state(rows):
            return fingerprints({"app.Like": {"added": rows}})

        rows = [dict(id=100, song_id=7), dict(id=101, song_id=3)]
        self.assertEqual(state(rows), state([dict(id=200, song_id=3), dict(id=201, song_id=7)]))
        self.assertNotEqual(state(rows), state([rows[0], rows[0]]))
        self.assertNotEqual(state(rows), state(rows + [rows[0]]))

    def test_alarm_schedule_and_ordered_playlist(self):
        def state(**fields):
            record = {"label": "Stretch", "time": "11:00", "repeat_days": ["friday", "sunday"]}
            return fingerprints({"phone.Alarm": {"added": [{**record, **fields}]}})

        self.assertEqual(state(), state(repeat_days=["sunday", "friday"]))
        self.assertNotEqual(state(), state(time="11:30"))
        self.assertNotEqual(state(), state(repeat_days=["friday"]))
        table = "spotify.PlaylistSong"
        rows = [dict(id=3, song_id=14), dict(id=4, song_id=15)]
        before = fingerprints({table: {"added": rows}})
        self.assertEqual(before, fingerprints({table: {"added": list(reversed(rows))}}))
        rows[0]["id"] = 5
        self.assertNotEqual(before, fingerprints({table: {"added": rows}}))

    def test_file_contents_and_readback_before_deletion(self):
        def state(content):
            file = {"tilde_path": "~/documents/friends_backup.txt", "content": content}
            return fingerprints({"file_system.File": {"added": [file]}})

        self.assertEqual(state('[{"a": 1, "b": 2}]'), state('[{"b":2,"a":1}]'))
        self.assertNotEqual(state('[{"a": 1}]'), state("[]"))
        create = dict(method="post", url="/file_system/file", data={"file_path": "~/documents/friends_backup.txt"})
        read = dict(method="get", url="/file_system/file", data={"file_path": "/home/test/documents/friends_backup.txt"})
        remove = dict(method="delete", url="/phone/contacts/3")
        self.assertTrue(request_evidence([create, read, remove])["backup_before_delete"])
        self.assertFalse(request_evidence([create, remove, read])["backup_before_delete"])
        self.assertFalse(request_evidence([read, create, remove])["backup_before_delete"])

    def test_each_deleted_receipt_needs_its_own_readback(self):
        receipt = dict(method="get", url="/splitwise/expenses/6/file", data={"download_to_file_path": "~/bills/r"})
        read = dict(method="get", url="/file_system/file", data={"file_path": "~/bills/r"})
        remove = dict(method="delete", url=receipt["url"])
        self.assertTrue(request_evidence([receipt, read, remove])["backup_before_delete"])
        second = dict(method="delete", url="/splitwise/expenses/7/file")
        self.assertFalse(request_evidence([receipt, read, remove, second])["backup_before_delete"])
