"""
Example: testing a summarization function.
The 'summarize' function is mocked — replace with your real LLM call.
"""
import pytest


def summarize(text: str) -> str:
    """Stub — replace with your actual LLM-powered function."""
    return "This is a summary of the provided text covering the main points."


SOURCE_DOC = """
The Apollo 11 mission was the first crewed lunar landing mission in human history.
Neil Armstrong and Buzz Aldrin landed on the Moon on July 20, 1969, while Michael
Collins orbited above. Armstrong became the first human to walk on the lunar surface.
The mission returned 47.5 pounds of lunar material to Earth.
"""


@pytest.mark.llm(
    criteria="faithful to source facts, concise, no hallucinations, covers key events",
    threshold=0.75,
)
def test_summarizer_faithfulness(llm_judge):
    output = summarize(SOURCE_DOC)
    result = llm_judge(output, context=SOURCE_DOC)
    assert result.passed, f"Summarizer quality regression (score={result.score:.2f}):\n{result.reasoning}"


def test_summarizer_explicit(llm_judge):
    """Same test using the explicit (non-marker) form."""
    output = summarize(SOURCE_DOC)
    result = llm_judge(
        output=output,
        criteria="The summary should mention Neil Armstrong and the year 1969.",
        context=SOURCE_DOC,
        threshold=0.8,
    )
    assert result.passed, f"score={result.score:.2f}: {result.reasoning}"
