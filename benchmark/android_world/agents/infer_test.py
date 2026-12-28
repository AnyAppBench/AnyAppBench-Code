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


if __name__ == "__main__":
  absltest.main()
