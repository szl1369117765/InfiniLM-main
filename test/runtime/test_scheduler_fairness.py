"""Progress under sustained arrivals and cancellation, without model loading."""

import unittest

from infinilm.llm.request import RequestStatus
from test_chunked_prefill_sched import make_request, make_scheduler, run_scheduler


def complete(scheduler, output, finish=False):
    for req in output.scheduled_requests:
        if output.is_prefill:
            req.num_computed_tokens = req.get_prompt_length()
        req.append_generated_token_id(42)
        if finish:
            req.status = RequestStatus.FINISHED
    scheduler.complete_requests(output.scheduled_requests)


class SchedulerFairnessTest(unittest.TestCase):
    def test_continuous_arrivals_allow_decode_without_chunking(self):
        s = make_scheduler(max_batch_size=1, num_blocks=1024)
        old = make_request('old', 8, max_tokens=128)
        s.add_request(old)
        complete(s, s.schedule())
        phases = []
        for i in range(40):
            s.add_request(make_request('new-'+str(i), 8))
            out = s.schedule()
            self.assertIsNotNone(out)
            phases.append(out.is_prefill)
            complete(s, out, finish=out.is_prefill)
        self.assertEqual(phases, [False, True] * 20)
        self.assertEqual(old.get_num_generated_tokens(), 21)

    def test_canceled_decode_falls_back_to_waiting_in_same_call(self):
        s = make_scheduler(max_batch_size=1)
        old = make_request('old', 8)
        s.add_request(old)
        complete(s, s.schedule())
        old.status = RequestStatus.CANCELED
        s.add_request(make_request('new', 8))
        out = s.schedule()
        self.assertIsNotNone(out)
        self.assertTrue(out.is_prefill)
        self.assertEqual(out.scheduled_requests[0].request_id, 'new')

    def test_serial_owner_keeps_decode_priority_until_canceled(self):
        scheduler = make_scheduler(max_batch_size=1, serial_requests=True)
        owner = make_request("owner", 8)
        waiting = make_request("waiting", 8)
        scheduler.add_request(owner)
        complete(scheduler, scheduler.schedule())
        scheduler.add_request(waiting)

        for _ in range(2):
            output = scheduler.schedule()
            self.assertIsNotNone(output)
            self.assertFalse(output.is_prefill)
            self.assertEqual(output.scheduled_requests, [owner])
            complete(scheduler, output)

        owner.status = RequestStatus.CANCELED
        output = scheduler.schedule()
        self.assertIsNotNone(output)
        self.assertTrue(output.is_prefill)
        self.assertEqual(output.scheduled_requests, [waiting])

    def test_running_reservation_counts_only_additional_kv_pages(self):
        for prompt_length, waiting_fits in ((8, True), (15, False)):
            with self.subTest(prompt_length=prompt_length):
                scheduler = make_scheduler(max_batch_size=1, num_blocks=2)
                running = make_request("running", prompt_length)
                waiting = make_request("waiting", 8)
                scheduler.add_request(running)
                complete(scheduler, scheduler.schedule())

                self.assertEqual(len(running.block_table), 1)
                self.assertEqual(scheduler.can_accept_request(waiting, 0), waiting_fits)

                scheduler.add_request(waiting)
                self.assertTrue(run_scheduler(scheduler, [running, waiting]))
                self.assertEqual(scheduler.cache_manager.get_total_usable_blocks(), 2)

    def test_running_reservation_scanned_once_per_admission_batch(self):
        s = make_scheduler(max_batch_size=4, num_blocks=1024)
        s.add_request(make_request('old', 8))
        complete(s, s.schedule())
        complete(s, s.schedule())
        calls = []
        original = s._get_running_decode_blocks
        def tracked():
            calls.append(True)
            return original()
        s._get_running_decode_blocks = tracked
        for i in range(4):
            s.add_request(make_request('new-'+str(i), 8))
        out = s.schedule()
        self.assertTrue(out.is_prefill)
        self.assertEqual(len(out.scheduled_requests), 4)
        self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
