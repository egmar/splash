import contextlib
import io
import unittest
from unittest import mock

from dev.tools import ane_share


def split(routes: int, ane: int, state: str = "split") -> dict:
    return {
        "state": state,
        "routes": routes,
        "ane_routes": ane,
        "experts": 8,
        "capacity": 1024,
    }


class ShareLineTests(unittest.TestCase):
    def test_the_first_reading_is_the_baseline(self):
        text, counters = ane_share.share_line(
            None, split(21_349_632, 1_337_709), "17:42:03"
        )
        self.assertEqual(
            text, "17:42:03 split baseline 6.3% (1337709 of 21349632 routes)"
        )
        self.assertEqual(counters, (21_349_632, 1_337_709))

    def test_a_later_reading_gives_what_the_interval_added_and_its_share(self):
        previous = (21_349_632, 1_337_709)
        text, counters = ane_share.share_line(
            previous, split(21_662_516, 1_396_651), "17:42:33"
        )
        self.assertEqual(
            text,
            "17:42:33 split +312884 routes, +58942 on the ANE, 18.8% of the last interval (total 6.4%)",
        )
        self.assertEqual(counters, (21_662_516, 1_396_651))

    def test_an_idle_interval_has_no_share_to_take(self):
        text, _ = ane_share.share_line((100, 10), split(100, 10), "17:43:03")
        self.assertIn("+0 routes, +0 on the ANE, 0.0% of the last interval", text)

    def test_a_server_that_restarted_starts_the_baseline_again(self):
        text, counters = ane_share.share_line(
            (21_000_000, 1_300_000), split(0, 0), "17:44:00"
        )
        self.assertEqual(text, "17:44:00 split counters reset: the server restarted")
        self.assertIsNone(counters)

    def test_a_split_that_was_not_taken_reports_off(self):
        text, _ = ane_share.share_line(None, split(0, 0, state="off"), "17:45:00")
        self.assertEqual(text, "17:45:00 off baseline 0.0% (0 of 0 routes)")


class MainTests(unittest.TestCase):
    def run_main(self, readings: list[dict], *arguments: str) -> tuple[int, str, str]:
        """`main` over canned readings, its interval instant, its output."""
        output, errors = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(ane_share, "reading", side_effect=readings),
            mock.patch.object(ane_share.time, "sleep"),
            mock.patch.object(ane_share.time, "strftime", return_value="17:42:03"),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(errors),
        ):
            status = ane_share.main(list(arguments))
        return status, output.getvalue(), errors.getvalue()

    def test_it_prints_one_line_a_reading_and_stops_at_the_count(self):
        status, output, _ = self.run_main(
            [split(100, 10), split(200, 60)], "--count", "2", "--interval", "0.5"
        )
        self.assertEqual(status, 0)
        self.assertEqual(len(output.splitlines()), 2)
        self.assertIn("baseline 10.0%", output.splitlines()[0])
        self.assertIn(
            "+100 routes, +50 on the ANE, 50.0% of the last interval",
            output.splitlines()[1],
        )

    def test_a_server_that_is_not_up_is_said_and_the_reading_counted(self):
        status, output, errors = self.run_main(
            [OSError("Connection refused"), split(100, 10)], "--count", "2"
        )
        self.assertEqual(status, 0)
        self.assertEqual(
            output.splitlines(), ["17:42:03 split baseline 10.0% (10 of 100 routes)"]
        )
        self.assertIn("no server: Connection refused", errors)

    def test_an_interval_of_none_is_refused(self):
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as raised,
        ):
            ane_share.main(["--interval", "0"])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
