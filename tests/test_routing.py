import pytest

from routing import choose_route


@pytest.mark.parametrize(
    ("query", "expected_route"),
    (
        ("Summarize the uploaded document.", "document"),
        ("Explain the relationship between the entities.", "graph"),
        ("What is available on the university portal?", "portal"),
        ("Compare graph and portal information.", "combined"),
        ("What does a named entity imply?", "document"),
    ),
)
def test_keyword_routing_matches_expected_categories(query, expected_route):
    chosen_route, _ = choose_route(query)
    assert chosen_route == expected_route


def test_graph_entity_match_is_injected_without_loading_app_graph():
    chosen_route, requested_sources = choose_route(
        "What does this named entity imply?",
        graph_entity_match=True,
    )
    assert chosen_route == "graph"
    assert requested_sources["graph"] is True
