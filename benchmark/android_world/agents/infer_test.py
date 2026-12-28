import json
from unittest import mock

from absl.testing import absltest

from android_world.agents import infer


class GeminiGcpWrapperTest(absltest.TestCase):

  def test_gemini_api_key_alias_is_accepted(self):
    with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "key"}, clear=True):
      wrapper = infer.GeminiGcpWrapper()

    self.assertEqual(wrapper.model_name, infer.DEFAULT_GEMINI_MODEL)
    self.assertEqual(wrapper._base_generation_config["max_output_tokens"], 4096)

  def test_empty_gemini_env_values_are_not_credentials(self):
    with mock.patch.dict(
        "os.environ",
        {"GCP_API_KEY": "", "GEMINI_API_KEY": ""},
        clear=True,
    ):
      with self.assertRaisesRegex(RuntimeError, "must be non-empty"):
        infer.GeminiGcpWrapper()


class ClaudeProxyWrapperTest(absltest.TestCase):

  def test_empty_claude_env_values_are_not_credentials(self):
    with mock.patch.dict(
        "os.environ",
        {"CLAUDE_PROXY_API_KEY": "", "ANTHROPIC_API_KEY": ""},
        clear=True,
    ):
      with self.assertRaisesRegex(RuntimeError, "must be non-empty"):
        infer.ClaudeProxyWrapper()

  def test_nonempty_anthropic_key_allows_direct_api_wrapper(self):
    with mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": "key"}, clear=True):
      wrapper = infer.ClaudeProxyWrapper()

    self.assertEqual(wrapper.api_key, "key")
    self.assertEqual(wrapper.base_url, "")
    self.assertEqual(wrapper.model, infer.DEFAULT_CLAUDE_MODEL)



def _sse(*payloads):
  lines = [f"data: {json.dumps(payload)}" for payload in payloads]
  return "\n\n".join([*lines, "data: [DONE]"])


def _delta(content):
  return {"choices": [{"delta": {"content": content}}]}


class ParseSseResponseTest(absltest.TestCase):

  def test_joins_streaming_deltas(self):
    self.assertEqual(
        infer._parse_sse_response(_sse(_delta("he"), _delta("llo"))), "hello"
    )

  def test_ignores_chunks_without_text(self):
    response = _sse(
        _delta(None),
        {"choices": [{"delta": {"role": "assistant"}}]},
        _delta("hello"),
        {"choices": [], "usage": {"total_tokens": 3}},
    )
    self.assertEqual(infer._parse_sse_response(response), "hello")

  def test_ignores_malformed_and_non_data_lines(self):
    response = ": keep-alive\ndata: {oops\n" + _sse(_delta("hello"))
    self.assertEqual(infer._parse_sse_response(response), "hello")

  def test_reads_message_and_text_formats(self):
    response = _sse(
        {"choices": [{"message": {"content": "a"}}]},
        {"choices": [{"text": "b"}]},
    )
    self.assertEqual(infer._parse_sse_response(response), "ab")


class StreamingWrapperTest(absltest.TestCase):

  def test_streaming_wrappers_return_text_without_retrying(self):
    url = "http://proxy.invalid"
    wrappers = (
        infer.Gpt4Wrapper("m", api_key="k", base_url=url, use_stream=True),
        infer.GeminiProxyWrapper("m", api_key="k", base_url=url),
        infer.ClaudeProxyWrapper("m", api_key="k", base_url=url),
    )
    body = _sse(_delta(None), _delta("hello")).encode().split(b"\n")
    for wrapper in wrappers:
      with self.subTest(wrapper=type(wrapper).__name__):
        response = mock.Mock(ok=True)
        response.iter_lines.return_value = body
        with mock.patch.object(
            infer.requests, "post", return_value=response
        ) as post, mock.patch.object(infer.time, "sleep") as sleep:
          text, _, _ = wrapper.predict("hi")
        self.assertEqual(text, "hello")
        post.assert_called_once()
        sleep.assert_not_called()


class RetryWaitTest(absltest.TestCase):
  """The wrappers wait between attempts, but not after the last one."""

  def _wrappers(self):
    url = "http://proxy.invalid"
    kwargs = {"api_key": "k", "max_retry": 3}
    return {
        "gpt": (infer.Gpt4Wrapper("m", base_url=url, **kwargs), [30, 60]),
        "gemini proxy": (
            infer.GeminiProxyWrapper("m", base_url=url, **kwargs),
            [30, 60],
        ),
        "claude proxy": (
            infer.ClaudeProxyWrapper("m", base_url=url, **kwargs),
            [5, 10],
        ),
        "claude direct": (infer.ClaudeProxyWrapper("m", **kwargs), [5, 10]),
    }

  def _assert_waits(self, wrapper, expected_waits, **post_kwargs):
    with mock.patch.object(
        infer.requests, "post", **post_kwargs
    ) as post, mock.patch.object(infer.time, "sleep") as sleep:
      text, _, _ = wrapper.predict("hi")
    self.assertEqual(text, infer.ERROR_CALLING_LLM)
    self.assertEqual(post.call_count, 3)
    self.assertEqual([c.args[0] for c in sleep.call_args_list], expected_waits)

  def test_no_wait_after_last_exception(self):
    for name, (wrapper, waits) in self._wrappers().items():
      with self.subTest(wrapper=name):
        self._assert_waits(wrapper, waits, side_effect=OSError("down"))

  def test_no_wait_after_last_error_response(self):
    response = mock.Mock(ok=False, status_code=500, text="down")
    response.json.return_value = {"error": {"message": "down"}}
    for name, (wrapper, waits) in self._wrappers().items():
      with self.subTest(wrapper=name):
        self._assert_waits(wrapper, waits, return_value=response)

  def test_rate_limit_waits_at_least_a_minute(self):
    wrapper, _ = self._wrappers()["gemini proxy"]
    response = mock.Mock(ok=False, status_code=429, text="slow down")
    self._assert_waits(wrapper, [60, 120], return_value=response)

  def test_gemini_generate_reports_the_real_delay(self):
    with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "key"}, clear=True):
      wrapper = infer.GeminiGcpWrapper(max_retry=2)
    wrapper.client = mock.Mock()
    wrapper.client.models.generate_content.side_effect = OSError("down")
    with mock.patch.object(infer.time, "sleep") as sleep, mock.patch(
        "builtins.print"
    ) as output:
      with self.assertRaisesRegex(RuntimeError, "Error calling LLM"):
        wrapper.generate("hi")
    sleep.assert_called_once_with(1.0)
    messages = [str(call.args[0]) for call in output.call_args_list]
    self.assertEqual(messages.count("Will retry in 1.0 seconds"), 1)


if __name__ == "__main__":
  absltest.main()
