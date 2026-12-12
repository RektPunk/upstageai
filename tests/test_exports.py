import upstageai
import upstageai.generate as generate
from upstageai import ResponsesRequest
from upstageai.generate import ResponsesRequest as GenerateResponsesRequest


def test_top_level_exports_are_complete_and_sorted():
    assert upstageai.__all__ == sorted(upstageai.__all__)
    assert len(upstageai.__all__) == len(set(upstageai.__all__))

    for name in upstageai.__all__:
        assert hasattr(upstageai, name), name


def test_generate_exports_are_complete_and_sorted():
    assert generate.__all__ == sorted(generate.__all__)
    assert len(generate.__all__) == len(set(generate.__all__))

    for name in generate.__all__:
        assert hasattr(generate, name), name


def test_responses_request_is_available_at_the_package_root():
    assert ResponsesRequest is GenerateResponsesRequest
