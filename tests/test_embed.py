from semantic_cache.embed import cosine, embed_prompt


def test_embed_prompt_and_cosine() -> None:
    a = embed_prompt("vector search index")
    b = embed_prompt("vector search engine")
    c = embed_prompt("chocolate cake recipe")
    assert cosine(a, b) > cosine(a, c)
    assert cosine(embed_prompt(""), a) == 0.0
