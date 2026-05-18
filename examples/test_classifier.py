"""
Example: testing a sentiment classifier.
"""
import pytest


def classify_sentiment(text: str) -> str:
    """Stub — replace with your actual classifier."""
    return "positive"


@pytest.mark.llm(
    criteria="correctly identifies the sentiment as positive, negative, or neutral. Output should be a single word.",
    threshold=0.85,
)
def test_positive_sentiment(llm_judge):
    output = classify_sentiment("I absolutely loved this product, it exceeded all expectations!")
    result = llm_judge(output)
    assert result.passed, f"Classifier regression: score={result.score:.2f}\n{result.reasoning}"
