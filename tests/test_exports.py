import upstageai
import upstageai.classify as classify
import upstageai.embed as embed
import upstageai.extract as extract
import upstageai.file_search as file_search
import upstageai.generate as generate
import upstageai.parse as parse
from upstageai import ResponsesRequest
from upstageai.classify import ClassifyRequest as ClassifyClassifyRequest
from upstageai.embed import EmbeddingRequest as EmbedEmbeddingRequest
from upstageai.extract import ExtractRequest as ExtractExtractRequest
from upstageai.file_search import SearchRequest as FileSearchSearchRequest
from upstageai.generate import ResponsesRequest as GenerateResponsesRequest
from upstageai.parse import ParseRequest as ParseParseRequest


def _assert_exports(module):
    assert module.__all__ == sorted(module.__all__)
    assert len(module.__all__) == len(set(module.__all__))

    for name in module.__all__:
        assert hasattr(module, name), name


def test_top_level_exports_are_complete_and_sorted():
    _assert_exports(upstageai)


def test_subpackage_exports_are_complete_and_sorted():
    _assert_exports(classify)
    _assert_exports(embed)
    _assert_exports(extract)
    _assert_exports(file_search)
    _assert_exports(generate)
    _assert_exports(parse)


def test_request_models_are_available_at_the_package_root():
    assert ResponsesRequest is GenerateResponsesRequest
    assert upstageai.ClassifyRequest is ClassifyClassifyRequest
    assert upstageai.EmbeddingRequest is EmbedEmbeddingRequest
    assert upstageai.ExtractRequest is ExtractExtractRequest
    assert upstageai.ParseRequest is ParseParseRequest
    assert upstageai.SearchRequest is FileSearchSearchRequest
