import json
import unittest
from serve.api.logprobs import token
from serve.tests.test_raw_api import RawApi

class RawCompletionLogprobs(RawApi):
    def test_logprobs_are_forwarded_and_returned(self):
        original = self.engine.generate
        def with_probabilities(*args, **kwargs):
            for t in original(*args, **kwargs):
                if t is None:
                    yield t
                else:
                    yield token(t, (t, -0.2, [(ord('A'), -2.5), (ord('B'), -0.1)]))
        self.engine.generate = with_probabilities
        status, result = self.completion(max_tokens=1, logprobs=20)
        self.assertEqual(status, 200, result)
        self.assertEqual(self.asked()[1]['_logprobs'], 20)
        choice = result['choices'][0]
        self.assertEqual(choice['text'], 'O')
        self.assertEqual(choice['logprobs']['tokens'], ['O'])
        self.assertEqual(choice['logprobs']['token_logprobs'], [-0.2])
        self.assertEqual(choice['logprobs']['top_logprobs'], [{'A': -2.5, 'B': -0.1}])
        self.assertEqual(choice['logprobs']['text_offset'], [0])

    def test_invalid_and_unsupported_requests_are_rejected(self):
        for extra in ({'logprobs': -1}, {'logprobs': 21}, {'logprobs': True}, {'logprobs': 1.5},
                      {'logprobs': 1, 'stream': True}, {'logprobs': 1, 'echo': True},
                      {'logprobs': 1, 'stop': 'STOP'}, {'logprobs': 1, 'suffix': 'x'}):
            with self.subTest(extra=extra):
                status, _ = self.post('/v1/completions', {'prompt': 'Hi', 'max_tokens': 1, **extra})
                self.assertEqual(status, 400)

if __name__ == '__main__':
    unittest.main()
